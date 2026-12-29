"""A detection dataset from the crops people have reviewed.

Every crop on the review page is cut from a frame around a box the detector
proposed. The reviewer judges what is in it AND corrects the rectangle when it
is wrong -- so a reviewed crop is a human-verified box on its source frame,
whether they moved it (`labels.crop_box`, 98 of them on 2026-10-22) or looked at
it and let it stand (the other 16,527). That makes the review queue a detection
dataset already, and a better one than `data/detect/bootstrap_v1`, which was
cut from the screening model's own output with no human in the loop.

What it took to make that true, rather than merely plausible:

FRAMES MUST BE FULLY REVIEWED. A frame can hold several animals, and only the
detections that reached a queue were reviewed. Write such a frame with just its
reviewed boxes and every unreviewed animal on it is trained as BACKGROUND -- the
model is taught, explicitly, not to see it. det_gate_pool.parquet records every
box the detector proposed, and 3,230 of the 14,880 reviewed frames hold one
nobody reviewed. Those frames are left out. (Animals the detector never
proposed at all are unknowable from here; that is true of every dataset built
from its output, bootstrap_v1 included.)

DUPLICATE BOXES ARE MERGED, AND DISAGREEMENTS ARE NOT GUESSED AT. The detector
often proposed several nearly identical boxes on one animal, and each became its
own review task: 1,124 frames carry boxes overlapping at IoU >= 0.5. Where the
reviewers agree, they become one box. Where they disagree -- one frame has the
same rectangle reviewed once as `cat` and five times as `dog` -- there is no
honest box to write, so the frame is left out.

`unsure` MEANS NOBODY KNOWS WHAT IS THERE. A frame holding one is left out
rather than written with that region as background.

THE CLASSES ARE THE CONTRACT'S. contract.YOLO_CLASSES -- cat, dog, other_animal
-- in class-id order, so a cat detector also learns what is not a cat.
`not_animal` writes no box: the region is background, which is exactly what a
reviewer said it was, and that is only safe because the frame is fully
reviewed.

TILES, NOT FRAMES. 43% of the reviewed crops come from 360-degree panoramas,
where a cat is ~70 px across an 11,000 px image and would be a few pixels after
the trainer resized the frame to 1024. Each reviewed box gets a native-
resolution tile around it (1024 px, or larger when the box itself is), and EVERY
merged animal box intersecting that tile is labelled in it, clipped to its edge.
Leaving out a visible animal at a tile's edge would be the same mistake as
leaving out an unreviewed one.

THE SPLIT IS THE EXPORT'S, WITH ONE CORRECTION. `export.seq_split`, so a
sequence lands on the same side here as in the crop-classification export. But a
sequence is not an identity: Mapillary gives every upload a new one, so a photo
uploaded twice has two. dedup_map.parquet knows which crops are copies of each
other, and frames linked that way are kept on one side, decided by the
smallest sequence among them. Three duplicate groups needed it on 2026-10-22.

This module never imports torch and runs under the dashboard's own interpreter.
"""
import json
import math
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from .contract import YOLO_CLASSES
from .export import SPLIT_SALT, seq_split

CLASS_ID = {c: i for i, c in enumerate(YOLO_CLASSES)}
ANIMAL = frozenset(YOLO_CLASSES)
TILE = 1024
TILE_MARGIN = 1.25          # a box bigger than a tile gets a tile this much bigger
DUP_IOU = 0.5
# ...or this much of the smaller box inside the larger. IoU alone missed 28
# duplicate pairs on kept frames: a tight and a loose proposal on one animal
# overlap at IoU 0.3-0.45 because the loose one is twice the area, yet one is
# wholly inside the other. Left unmerged, a tile carries two boxes on one dog
# and the detector is trained to fire twice on it.
DUP_CONTAIN = 0.8
MIN_SLIVER_PX = 4           # a clipped box thinner than this is not an animal any more
JPEG_QUALITY = 95
LABEL_SOURCE = ("human-reviewed crops: every box seen by a reviewer, "
                "corrected where it was wrong")
REPORT_NAME = "build_report.json"

# Why a frame was left out. The first four are decided from the database; the
# last three only when the frame is opened, and are named for what happened --
# the first build called a frame 4 px shorter than recorded "unreadable".
REASONS = ("unreviewed_detections", "unsure", "reviewers_disagree",
           "no_frame_size", "frame_missing", "frame_differs", "frame_unreadable")
# How far the decoded image's aspect ratio may sit from the recorded one before
# it is treated as a different picture rather than the same one re-measured.
ASPECT_TOL = 0.01


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def iomin(a, b):
    """Intersection over the SMALLER box: 1.0 when one sits wholly inside."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    m = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / m if m > 0 else 0.0


def same_object(a, b):
    return iou(a, b) >= DUP_IOU or iomin(a, b) >= DUP_CONTAIN


def _median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


# ── reading ────────────────────────────────────────────────────────────────

def collect(store):
    """Every reviewed crop, grouped by the frame it was cut from.

    Keyed by int(image_id): the database stores it as TEXT and
    det_gate_pool.parquet as uint64, and mixing the two silently matches
    nothing -- which is how an earlier check reported zero unreviewed
    detections on frames that held thousands.
    """
    frames = defaultdict(list)
    for r in store.conn().execute(
            "SELECT t.cand_id, t.image_id, t.det_idx, t.seq, t.frame_path, "
            "       t.width, t.height, t.x1, t.y1, t.x2, t.y2, t.is_pano, "
            "       l.label, l.crop_box "
            "FROM tasks t JOIN labels l ON l.cand_id = t.cand_id "
            "WHERE t.task_type = 'crop_label'"):
        d = dict(r)
        box = (float(d["x1"]), float(d["y1"]), float(d["x2"]), float(d["y2"]))
        corrected = False
        if d["crop_box"]:
            try:
                cb = json.loads(d["crop_box"])
                box = (float(cb["x1"]), float(cb["y1"]), float(cb["x2"]), float(cb["y2"]))
                corrected = True
            except (ValueError, KeyError, TypeError):
                pass
        frames[int(d["image_id"])].append({
            "cand_id": d["cand_id"], "det_idx": int(d["det_idx"]),
            "seq": d["seq"], "frame_path": d["frame_path"],
            "width": d["width"], "height": d["height"],
            "is_pano": bool(d["is_pano"]),
            "label": d["label"], "box": box, "corrected": corrected,
        })
    return frames


def unreviewed_frames(frames, det_pool_path):
    """Frames on which the detector proposed a box nobody reviewed."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    reviewed = {(iid, r["det_idx"]) for iid, rs in frames.items() for r in rs}
    want = pa.array(sorted(frames), type=pa.uint64())
    bad = Counter()
    pf = pq.ParquetFile(str(det_pool_path))
    for i in range(pf.num_row_groups):
        tb = pf.read_row_group(i, columns=["image_id", "det_idx"])
        tb = tb.filter(pc.is_in(tb["image_id"].cast(pa.uint64()), value_set=want))
        for iid, di in zip(tb["image_id"].to_pylist(), tb["det_idx"].to_pylist()):
            if (int(iid), int(di)) not in reviewed:
                bad[int(iid)] += 1
    return bad


def duplicate_links(frames, dedup_path):
    """Groups of frames that hold copies of the same photograph.

    Union-find over frames, joined wherever two reviewed crops share a
    dedup cluster. Each group is then split as one.
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    cand_frame = {r["cand_id"]: iid for iid, rs in frames.items() for r in rs}
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    tb = pq.read_table(str(dedup_path), columns=["cand_id", "cluster"])
    tb = tb.filter(pc.is_in(tb["cand_id"], value_set=pa.array(sorted(cand_frame))))
    by_cluster = defaultdict(set)
    for cid, cl in zip(tb["cand_id"].to_pylist(), tb["cluster"].to_pylist()):
        by_cluster[cl].add(cand_frame[cid])
    for fs in by_cluster.values():
        fs = sorted(fs)
        for f in fs[1:]:
            parent[find(f)] = find(fs[0])
    groups = defaultdict(set)
    for f in frames:
        groups[find(f)].add(f)
    return [g for g in groups.values() if len(g) > 1]


# ── deciding ───────────────────────────────────────────────────────────────

def merge_frame(rows):
    """One frame's reviewed boxes, merged. Returns (boxes, reason).

    `boxes` is a list of (label, x1, y1, x2, y2, corrected); label is a class
    name or 'not_animal'. `reason` is None when the frame can be written.
    """
    if any(r["label"] == "unsure" for r in rows):
        return None, "unsure"
    # cluster overlapping boxes (single-link at DUP_IOU)
    n = len(rows)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if same_object(rows[i]["box"], rows[j]["box"]):
                parent[find(j)] = find(i)
    clusters = defaultdict(list)
    for i in range(n):
        clusters[find(i)].append(rows[i])

    out = []
    for members in clusters.values():
        labels = {m["label"] for m in members}
        if len(labels) > 1:
            return None, "reviewers_disagree"
        label = labels.pop()
        fixed = [m for m in members if m["corrected"]]
        if fixed:
            # a reviewer moved this rectangle; theirs is the box
            bx = fixed[0]["box"]
        else:
            # several near-identical proposals, all accepted: the median of
            # each edge, which no single outlier proposal can drag
            bx = tuple(_median([m["box"][k] for m in members]) for k in range(4))
        out.append((label,) + tuple(bx) + (bool(fixed),))
    return out, None


def tiles_for(W, H, boxes):
    """Tiles covering every reviewed box on one frame, with their labels.

    Greedy: each box not already wholly inside a tile anchors a new one,
    centred on it and clamped to the frame. Every ANIMAL box that intersects
    a tile is labelled in it, clipped, so no visible animal at a tile's edge
    is written as background.
    """
    tiles = []
    covered = [False] * len(boxes)
    for i, b in enumerate(boxes):
        if covered[i]:
            continue
        bw, bh = b[3] - b[1], b[4] - b[2]
        size = max(TILE, int(math.ceil(TILE_MARGIN * max(bw, bh))))
        tw, th = min(size, W), min(size, H)
        cx, cy = 0.5 * (b[1] + b[3]), 0.5 * (b[2] + b[4])
        x0 = int(max(0, min(W - tw, round(cx - tw / 2.0))))
        y0 = int(max(0, min(H - th, round(cy - th / 2.0))))
        for j, o in enumerate(boxes):
            if o[1] >= x0 and o[2] >= y0 and o[3] <= x0 + tw and o[4] <= y0 + th:
                covered[j] = True
        labels = []
        for o in boxes:
            if o[0] not in ANIMAL:
                continue
            cx1, cy1 = max(o[1], x0), max(o[2], y0)
            cx2, cy2 = min(o[3], x0 + tw), min(o[4], y0 + th)
            if cx2 - cx1 < MIN_SLIVER_PX or cy2 - cy1 < MIN_SLIVER_PX:
                continue
            labels.append((CLASS_ID[o[0]],
                           (0.5 * (cx1 + cx2) - x0) / tw, (0.5 * (cy1 + cy2) - y0) / th,
                           (cx2 - cx1) / tw, (cy2 - cy1) / th))
        tiles.append({"x0": x0, "y0": y0, "w": tw, "h": th, "labels": labels})
    return tiles


def plan(store, cfg, val_frac=0.2):
    """Every decision, and no writing. Counts are what a build would produce."""
    frames = collect(store)
    det_pool = Path(cfg.data_dir) / "meta" / "det_gate_pool.parquet"
    dedup = Path(cfg.queue_dir) / "dedup_map.parquet"
    unrev = unreviewed_frames(frames, det_pool) if det_pool.exists() else Counter()

    excluded = Counter()
    kept = {}
    for iid, rows in frames.items():
        if unrev.get(iid):
            excluded["unreviewed_detections"] += 1
            continue
        boxes, why = merge_frame(rows)
        if why:
            excluded[why] += 1
            continue
        if not rows[0]["width"] or not rows[0]["height"]:
            excluded["no_frame_size"] += 1
            continue
        kept[iid] = {"rows": rows, "boxes": boxes}

    # split: seq_split per frame, then duplicate groups forced to one side
    split = {iid: seq_split(k["rows"][0]["seq"], val_frac) for iid, k in kept.items()}
    moved = 0
    if dedup.exists():
        for group in duplicate_links(frames, dedup):
            members = [f for f in group if f in kept]
            if len(members) < 2:
                continue
            anchor = min(kept[f]["rows"][0]["seq"] for f in members)
            side = seq_split(anchor, val_frac)
            for f in members:
                if split[f] != side:
                    split[f] = side
                    moved += 1

    tiles = {}
    for iid, k in kept.items():
        r0 = k["rows"][0]
        tiles[iid] = tiles_for(int(r0["width"]), int(r0["height"]), k["boxes"])

    by_split = Counter()
    boxes_by = defaultdict(Counter)
    neg_tiles = Counter()
    for iid, ts in tiles.items():
        s = split[iid]
        by_split[s] += len(ts)
        for t in ts:
            if not t["labels"]:
                neg_tiles[s] += 1
            for lab in t["labels"]:
                boxes_by[s][YOLO_CLASSES[lab[0]]] += 1

    return {
        "frames": frames, "kept": kept, "split": split, "tiles": tiles,
        "summary": {
            "label_source": LABEL_SOURCE,
            "classes": list(YOLO_CLASSES),
            "val_frac": val_frac, "split_salt": SPLIT_SALT,
            "reviewed_crops": sum(len(v) for v in frames.values()),
            "reviewed_frames": len(frames),
            "kept_frames": len(kept),
            "excluded_frames": dict(excluded),
            "unreviewed_detections_on_excluded_frames": int(sum(unrev.values())),
            "frames_moved_to_keep_duplicates_together": moved,
            "corrected_boxes_used": sum(1 for k in kept.values()
                                        for b in k["boxes"] if b[5]),
            "tiles": dict(by_split),
            "negative_tiles": dict(neg_tiles),
            "boxes": {s: dict(c) for s, c in boxes_by.items()},
            "tile_px": TILE, "dup_iou": DUP_IOU, "dup_contain": DUP_CONTAIN,
        },
    }


# ── writing ────────────────────────────────────────────────────────────────

def _fit_boxes(boxes, W, H, w, h):
    """Boxes recorded against a W x H frame, placed on the w x h one opened.

    The database's frame size is sometimes a few pixels off the decoded image
    -- 4080x3060 recorded against 4080x3056 decoded, the metadata's figure
    versus the JPEG's own -- and occasionally the file is the same picture at
    another resolution. Either way it is one photograph, so the boxes are
    scaled into it and clipped to it. The first build refused all 64 such
    frames outright and counted them as unreadable.
    """
    sx, sy = w / float(W), h / float(H)
    out = []
    for b in boxes:
        x1, y1 = max(0.0, b[1] * sx), max(0.0, b[2] * sy)
        x2, y2 = min(float(w), b[3] * sx), min(float(h), b[4] * sy)
        if x2 - x1 >= 1 and y2 - y1 >= 1:
            out.append((b[0], x1, y1, x2, y2, b[5]))
    return out


def _write_frame(job):
    """One frame: open it once, cut and save all its tiles. Runs in a worker.

    Tiles are computed HERE, from the image actually opened, not taken from
    the plan: the plan only knows the size the database recorded.
    """
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None           # 11000 x 5500 panoramas are expected
    fp = job["frame_path"]
    if not fp or not os.path.exists(fp):
        return {"iid": job["iid"], "reason": "frame_missing", "error": str(fp)}
    out, written = [], []
    try:
        with Image.open(fp) as im:
            w, h = im.size
            W, H = job["W"], job["H"]
            if abs(w / float(W) - h / float(H)) > ASPECT_TOL:
                return {"iid": job["iid"], "reason": "frame_differs",
                        "error": "decoded %dx%d, recorded %dx%d: a different aspect, "
                                 "so a different picture" % (w, h, W, H)}
            boxes = _fit_boxes(job["boxes"], W, H, w, h)
            tiles = tiles_for(w, h, boxes)
            im = im.convert("RGB")
            for k, t in enumerate(tiles):
                stem = "%d_%d" % (job["iid"], k)
                img = Path(job["out"]) / "images" / job["split"] / (stem + ".jpg")
                lab = Path(job["out"]) / "labels" / job["split"] / (stem + ".txt")
                im.crop((t["x0"], t["y0"], t["x0"] + t["w"], t["y0"] + t["h"])).save(
                    str(img), "JPEG", quality=JPEG_QUALITY)
                lab.write_text("".join("%d %.6f %.6f %.6f %.6f\n" % l for l in t["labels"]))
                per = Counter(YOLO_CLASSES[l[0]] for l in t["labels"])
                written.append({"stem": stem, "image_id": str(job["iid"]),
                                "split": job["split"], "tile_x0": t["x0"],
                                "tile_y0": t["y0"], "tile_w": t["w"], "tile_h": t["h"],
                                "n_boxes": len(t["labels"]),
                                **{"n_" + c: per.get(c, 0) for c in YOLO_CLASSES},
                                "frame_resized": (w, h) != (W, H)})
    except OSError as exc:
        return {"iid": job["iid"], "reason": "frame_unreadable", "error": str(exc)[:200]}
    out.extend(written)
    return {"iid": job["iid"], "tiles": out}


def free_name(base_dir, stem):
    name, n = stem, 1
    while (Path(base_dir) / name).exists():
        n += 1
        name = "%s-%d" % (stem, n)
    return name


def build(store, cfg, val_frac=0.2, date=None, workers=None, progress=print):
    """Write the dataset. Returns the report.

    Written into a temporary directory and renamed into place at the end, so
    a build that is stopped or crashes leaves nothing half-written under a name
    a trainer would be pointed at.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    date = date or datetime.now(timezone.utc).strftime("%Y%m%d")
    P = plan(store, cfg, val_frac)
    S = P["summary"]
    base = Path(cfg.detect_dir)
    base.mkdir(parents=True, exist_ok=True)
    name = free_name(base, "human_%s" % date)
    final = base / name
    tmp = base / (".%s.building-%d" % (name, os.getpid()))
    for s in ("train", "val"):
        (tmp / "images" / s).mkdir(parents=True, exist_ok=True)
        (tmp / "labels" / s).mkdir(parents=True, exist_ok=True)

    jobs = [{"iid": iid, "frame_path": k["rows"][0]["frame_path"],
             "W": int(k["rows"][0]["width"]), "H": int(k["rows"][0]["height"]),
             "split": P["split"][iid], "boxes": k["boxes"], "out": str(tmp)}
            for iid, k in P["kept"].items()]
    total = len(jobs)
    progress("PROGRESS 0 %d frames" % total)
    manifest, errors = [], []
    done = 0
    with ProcessPoolExecutor(max_workers=workers or min(12, os.cpu_count() or 4)) as ex:
        futs = [ex.submit(_write_frame, j) for j in jobs]
        for f in as_completed(futs):
            r = f.result()
            done += 1
            if "error" in r:
                errors.append(r)
            else:
                manifest.extend(r["tiles"])
            if done % 100 == 0 or done == total:
                progress("PROGRESS %d %d frames" % (done, total))

    # Every count below is recomputed from what was WRITTEN, not carried over
    # from the plan. The first build recounted tiles but kept the plan's box
    # figures, so its report said 3,031 training cats over 2,999 on disk.
    for reason, n in Counter(e["reason"] for e in errors).items():
        S["excluded_frames"][reason] = n
    S["frames_not_written"] = [{"image_id": str(e["iid"]), "reason": e["reason"],
                                "detail": e["error"]} for e in errors[:50]]
    S["kept_frames"] = total - len(errors)
    S["frames_rescaled"] = len({m["image_id"] for m in manifest if m["frame_resized"]})
    S["tiles"] = dict(Counter(m["split"] for m in manifest))
    S["negative_tiles"] = dict(Counter(m["split"] for m in manifest if m["n_boxes"] == 0))
    S["boxes"] = {sp: {c: sum(m["n_" + c] for m in manifest if m["split"] == sp)
                       for c in YOLO_CLASSES}
                  for sp in sorted({m["split"] for m in manifest})}

    (tmp / "dataset.yaml").write_text(
        "path: %s\ntrain: images/train\nval: images/val\nnc: %d\nnames:\n%s"
        % (final, len(YOLO_CLASSES),
           "".join("  %d: %s\n" % (i, c) for i, c in enumerate(YOLO_CLASSES))))
    if manifest:
        pq.write_table(pa.Table.from_pylist(manifest), str(tmp / "tile_manifest.parquet"))
    S.update(name=name, dir=str(final), date=date,
             generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    (tmp / REPORT_NAME).write_text(json.dumps(S, indent=2))
    os.rename(str(tmp), str(final))
    progress("PROGRESS %d %d frames" % (total, total))
    return S
