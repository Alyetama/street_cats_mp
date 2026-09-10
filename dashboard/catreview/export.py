"""Exports.

Three products, all partitioned train/val on `seq` and never on `image_id`
(consecutive frames from one drive-by are near-identical; an image-level
split leaked 70.8% of a previous validation set in this project):

  1. verified_<YYYYMMDD>.parquet  -- the interface-contract table, HUMAN
     labels only, plus the emitted `split` column and a literal `split_key`
     column naming the partition key.
  2. yolo_<YYYYMMDD>/             -- images/ labels/ dataset.yaml, from the
     frame_boxes labels. Frames labelled "no animals" become empty label
     files, i.e. explicit negatives.
  3. crops_<YYYYMMDD>/            -- train/<class>/, val/<class>/ crop
     classification layout from the crop_label labels, plus manifest.parquet.
     A crop the reviewer re-framed is re-cut from the source frame rather
     than linked, because the pre-cut crop file holds the detector's
     rectangle and not the corrected one. `crop_box` and `crop_adjusted`
     in the manifest say which crops those are.

automated_<YYYYMMDD>.parquet carries the machine evidence (siglip_*, llm_*)
in a SEPARATE file, joinable on cand_id. Human and automated labels are
never merged into one field or one file — the paper reports their agreement.
"""
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .contract import SPLIT_COLUMN, SPLIT_KEY, VERIFIED_COLUMNS, YOLO_CLASSES
from .imaging import CROP_PAD_FRAC

SPLIT_SALT = "street_cats_mp/seq-split/v1"


def seq_split(seq, val_frac=0.2, salt=SPLIT_SALT):
    """Deterministic train/val assignment from the sequence id alone.

    A pure function of `seq`, so a sequence can never straddle the split and
    re-running the export (or a later export with more labels) keeps every
    previously assigned sequence on the same side.
    """
    h = hashlib.blake2b((salt + "|" + str(seq)).encode(), digest_size=8).digest()
    frac = int.from_bytes(h, "big") / float(1 << 64)
    return "val" if frac < val_frac else "train"


def _ts(iso):
    if not iso:
        return None
    try:
        return datetime.fromisoformat(iso.replace("Z", "+00:00"))
    except ValueError:
        return None


def _cut_crop(frame_path, box, dst):
    """Re-cut a crop the reviewer corrected, with the same padding the review
    UI framed it with, so the training image matches what was judged.

    Always cuts. An earlier version returned early when the destination
    existed, which meant a re-export silently kept whatever was already there:
    the reviewer could move the rectangle and the JPEG would not change, and a
    crop left behind by an earlier run stayed a symlink to the detector's cut
    while the manifest recorded crop_adjusted=True. The write is a tmp file
    plus os.replace, so re-cutting is atomic and cheap.
    """
    from PIL import Image
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    x1, y1, x2, y2 = (float(box[k]) for k in ("x1", "y1", "x2", "y2"))
    pad = CROP_PAD_FRAC * max(x2 - x1, y2 - y1)
    with Image.open(frame_path) as im:
        im = im.convert("RGB")
        W, H = im.size
        im = im.crop((max(0, int(x1 - pad)), max(0, int(y1 - pad)),
                      min(W, int(x2 + pad)), min(H, int(y2 + pad))))
        tmp = str(dst) + ".tmp%d" % os.getpid()
        im.save(tmp, "JPEG", quality=92)
    os.replace(tmp, dst)
    return "recut"


def _link_or_copy(src, dst, copy=False):
    dst = Path(dst)
    if dst.exists() or dst.is_symlink():
        # replace rather than keep: a stale entry from an earlier run may point
        # at the wrong file entirely
        dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if copy:
        shutil.copy2(src, dst)
        return "copy"
    try:
        os.symlink(os.path.abspath(src), dst)
        return "symlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def fetch_labels(store, queue=None, task_type=None):
    w, a = [], []
    if queue and queue != "all":
        w.append("t.queue_name=?"); a.append(queue)
    if task_type and task_type != "all":
        w.append("t.task_type=?"); a.append(task_type)
    sql = ("SELECT l.*, t.frame_path, t.crop_path, t.x1, t.y1, t.x2, t.y2, t.box_px, "
           "t.width, t.height, t.is_pano, t.stratum, t.cell, t.iso3, t.cam_grp, "
           "t.camera_type, t.source_pool, t.siglip_cat, t.siglip_top1, t.siglip_top1_p, "
           "t.llm_verdict, t.llm_conf, t.priority "
           "FROM labels l JOIN tasks t ON t.cand_id=l.cand_id")
    if w:
        sql += " WHERE " + " AND ".join(w)
    sql += " ORDER BY l.cand_id"
    return [dict(r) for r in store.conn().execute(sql, a)]


def export_all(store, cfg, date=None, val_frac=0.2, queue=None, copy_images=False,
               out_dir=None):
    date = date or datetime.now(timezone.utc).strftime("%Y%m%d")
    out_dir = Path(out_dir or cfg.export_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.labels_dir.mkdir(parents=True, exist_ok=True)
    rows = fetch_labels(store, queue=queue)
    for r in rows:
        r[SPLIT_COLUMN] = seq_split(r["seq"], val_frac)

    written = {}
    written["verified_parquet"] = str(_write_verified(rows, cfg, date))
    written["automated_parquet"] = str(_write_automated(rows, cfg, date))
    yolo = _write_yolo(rows, out_dir, date, copy_images)
    written["yolo_dir"] = yolo["dir"]
    written["yolo_dataset_yaml"] = yolo["dataset_yaml"]
    crops = _write_crops(rows, out_dir, date, copy_images)
    written["crop_dir"] = crops["dir"]
    written["crop_manifest"] = crops["manifest"]
    written["split_assignment"] = str(_write_split_assignment(rows, out_dir, date, val_frac))

    report = {
        "date": date, "n_labels": len(rows), "val_frac": val_frac,
        SPLIT_COLUMN + "_column": SPLIT_COLUMN, "split_key": SPLIT_KEY,
        "split_salt": SPLIT_SALT,
        "n_sequences": len({r["seq"] for r in rows}),
        "n_sequences_val": len({r["seq"] for r in rows if r[SPLIT_COLUMN] == "val"}),
        "seq_straddles_split": _straddle_check(rows),
        "yolo": {k: v for k, v in yolo.items() if k != "dir"},
        "crops": {k: v for k, v in crops.items() if k != "dir"},
        "paths": written,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    rp = out_dir / ("export_report_%s.json" % date)
    rp.write_text(json.dumps(report, indent=2, default=str))
    written["report"] = str(rp)
    report["paths"] = written
    return report


def _straddle_check(rows):
    """Must be 0: no sequence may appear in both train and val."""
    seen = {}
    bad = 0
    for r in rows:
        s = seen.setdefault(r["seq"], r[SPLIT_COLUMN])
        if s != r[SPLIT_COLUMN]:
            bad += 1
    return bad


def _write_verified(rows, cfg, date):
    # `crop_box` rides alongside the frozen contract columns, the same way
    # split/task_type/queue_name already do: it is a human annotation (the
    # reviewer-corrected crop rectangle, source-frame pixels) and is null
    # wherever the reviewer accepted the detector's box.
    cols = (list(VERIFIED_COLUMNS)
            + [SPLIT_COLUMN, "split_key", "task_type", "queue_name", "crop_box"])
    data = {
        "cand_id": [r["cand_id"] for r in rows],
        "image_id": [r["image_id"] for r in rows],
        "det_idx": pa.array([int(r["det_idx"]) for r in rows], pa.int32()),
        "seq": [r["seq"] for r in rows],
        "label": [r["label"] for r in rows],
        "annotator": [r["annotator"] for r in rows],
        "labeled_at": pa.array([_ts(r["labeled_at"]) for r in rows], pa.timestamp("us", tz="UTC")),
        "label_source": [r["label_source"] for r in rows],
        "boxes": [r["boxes"] for r in rows],
        SPLIT_COLUMN: [r[SPLIT_COLUMN] for r in rows],
        "split_key": [SPLIT_KEY] * len(rows),
        "task_type": [r["task_type"] for r in rows],
        "queue_name": [r["queue_name"] for r in rows],
        "crop_box": [r.get("crop_box") for r in rows],
    }
    tbl = pa.table({c: data[c] for c in cols})
    dest = cfg.labels_dir / ("verified_%s.parquet" % date)
    pq.write_table(tbl, dest, compression="zstd")
    return dest


def _write_automated(rows, cfg, date):
    """Machine evidence, separate file, joinable on cand_id."""
    tbl = pa.table({
        "cand_id": [r["cand_id"] for r in rows],
        "image_id": [r["image_id"] for r in rows],
        "det_idx": pa.array([int(r["det_idx"]) for r in rows], pa.int32()),
        "seq": [r["seq"] for r in rows],
        "siglip_cat": pa.array([r["siglip_cat"] for r in rows], pa.float32()),
        "siglip_top1": [r["siglip_top1"] for r in rows],
        "siglip_top1_p": pa.array([r["siglip_top1_p"] for r in rows], pa.float32()),
        "llm_verdict": [r["llm_verdict"] for r in rows],
        "llm_conf": pa.array([r["llm_conf"] for r in rows], pa.float32()),
        "priority": pa.array([r["priority"] for r in rows], pa.float32()),
        "source_pool": [r["source_pool"] for r in rows],
        "label_source": ["automated"] * len(rows),
    })
    dest = cfg.labels_dir / ("automated_%s.parquet" % date)
    pq.write_table(tbl, dest, compression="zstd")
    return dest


def _write_split_assignment(rows, out_dir, date, val_frac):
    seqs = sorted({r["seq"] for r in rows})
    tbl = pa.table({"seq": seqs,
                    SPLIT_COLUMN: [seq_split(s, val_frac) for s in seqs],
                    "split_key": [SPLIT_KEY] * len(seqs)})
    dest = Path(out_dir) / ("split_assignment_%s.parquet" % date)
    pq.write_table(tbl, dest, compression="zstd")
    return dest


def _fresh_dir(root):
    """Start each export layout from empty.

    The layouts are keyed by date, and both writers only ever ADDED files, so a
    second export on the same day merged itself into the first: a frame whose
    split changed appeared in images/train AND images/val, a relabelled crop
    landed under two class directories, and a withdrawn label stayed on disk.
    The parquet described only the newest run, so nothing showed it. That is
    the image-level train/val leakage this module exists to prevent, arriving
    by the back door. Returns whether anything was replaced, for the report.
    """
    root = Path(root)
    existed = root.exists()
    if existed:
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    return existed


def _write_yolo(rows, out_dir, date, copy_images):
    root = Path(out_dir) / ("yolo_%s" % date)
    replaced = _fresh_dir(root)
    cls_id = {c: i for i, c in enumerate(YOLO_CLASSES)}
    counts = {"train": 0, "val": 0}
    box_counts = {c: 0 for c in YOLO_CLASSES}
    n_neg = n_unsure_boxes = n_skipped = n_unsure_frames = 0
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
    for r in rows:
        if r["task_type"] != "frame_boxes":
            continue
        # A frame the reviewer marked `unsure` is not a frame they confirmed
        # empty. Writing it out at all produces a zero-byte label file, and in
        # this layout a zero-byte label file is a positive assertion that the
        # image contains no animals -- a fabricated negative in the very set
        # the recall calibration is measured against. `unsure` crops are parked
        # outside train/val for the same reason; frames leave entirely.
        if r["label"] == "unsure":
            n_unsure_frames += 1
            continue
        split = r[SPLIT_COLUMN]
        fp = r["frame_path"]
        if not fp or not os.path.exists(fp):
            n_skipped += 1
            continue
        W = float(r["width"] or 0)
        H = float(r["height"] or 0)
        if not (W and H):
            try:
                from PIL import Image
                with Image.open(fp) as im:
                    W, H = im.size
            except Exception:
                n_skipped += 1
                continue
        stem = r["image_id"]
        _link_or_copy(fp, root / "images" / split / (stem + Path(fp).suffix or ".jpg"), copy_images)
        lines = []
        boxes = json.loads(r["boxes"]) if r["boxes"] else []
        for b in boxes:
            if b["label"] == "unsure" or b["label"] not in cls_id:
                n_unsure_boxes += 1
                continue
            x1, y1, x2, y2 = [float(b[k]) for k in ("x1", "y1", "x2", "y2")]
            cx, cy = ((x1 + x2) / 2.0) / W, ((y1 + y2) / 2.0) / H
            bw, bh = (x2 - x1) / W, (y2 - y1) / H
            cx, cy = min(max(cx, 0.0), 1.0), min(max(cy, 0.0), 1.0)
            bw, bh = min(max(bw, 1e-6), 1.0), min(max(bh, 1e-6), 1.0)
            lines.append("%d %.6f %.6f %.6f %.6f" % (cls_id[b["label"]], cx, cy, bw, bh))
            box_counts[b["label"]] += 1
        if not lines:
            n_neg += 1
        (root / "labels" / split / (stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        counts[split] += 1
    yaml_txt = (
        "# street_cats_mp — frame_boxes export %s\n"
        "# train/val partitioned on `%s` (Mapillary sequence), never on image_id.\n"
        "# Split assignment is also emitted as the `%s` column of\n"
        "# verified_%s.parquet and split_assignment_%s.parquet — do NOT re-split.\n"
        "path: %s\ntrain: images/train\nval: images/val\nnc: %d\nnames:\n%s\n"
        % (date, SPLIT_KEY, SPLIT_COLUMN, date, date, str(root.resolve()),
           len(YOLO_CLASSES),
           "\n".join("  %d: %s" % (i, c) for i, c in enumerate(YOLO_CLASSES)))
    )
    (root / "dataset.yaml").write_text(yaml_txt)
    return {"dir": str(root), "dataset_yaml": str(root / "dataset.yaml"),
            "replaced_existing": replaced,
            "n_train_images": counts["train"], "n_val_images": counts["val"],
            "n_negative_frames": n_neg, "boxes_by_class": box_counts,
            "n_unsure_boxes_excluded": n_unsure_boxes,
            "n_unsure_frames_excluded": n_unsure_frames,
            "n_skipped_missing_image": n_skipped}


def _write_crops(rows, out_dir, date, copy_images):
    root = Path(out_dir) / ("crops_%s" % date)
    replaced = _fresh_dir(root)
    counts = {}
    man = []
    n_skipped = n_adjusted = n_recut_failed = 0
    for r in rows:
        if r["task_type"] != "crop_label":
            continue
        lab = r["label"]
        # `unsure` is parked outside train/val so it can never enter training
        # by accident; it stays in the manifest with split='excluded'.
        split = "excluded" if lab == "unsure" else r[SPLIT_COLUMN]
        sub = (Path("unsure") if split == "excluded" else Path(split) / lab)
        src = r["crop_path"] if (r["crop_path"] and os.path.exists(r["crop_path"])) else None
        rel = str(sub / (r["cand_id"] + ".jpg"))
        box = None
        if r.get("crop_box"):
            try:
                box = json.loads(r["crop_box"])
            except (TypeError, ValueError):
                box = None
        # A corrected crop is re-cut, never linked: the crop file on disk holds
        # the detector's rectangle, which is the one the reviewer rejected.
        recut = False
        if box:
            if r["frame_path"] and os.path.exists(r["frame_path"]):
                try:
                    # honour the outcome: claiming a re-cut that did not happen
                    # tells a training run the image is the corrected rectangle
                    # when it is the one the reviewer rejected
                    recut = _cut_crop(r["frame_path"], box, root / rel) == "recut"
                    if recut:
                        n_adjusted += 1
                    else:
                        n_recut_failed += 1
                except Exception:
                    n_recut_failed += 1
            else:
                n_recut_failed += 1
        if not recut:
            if src:
                _link_or_copy(src, root / rel, copy_images)
            else:
                n_skipped += 1
                rel = None
        counts[(split, lab)] = counts.get((split, lab), 0) + 1
        # crop_box records what the reviewer decided; crop_adjusted records
        # whether THIS FILE is that rectangle. They differ when the source
        # frame could not be read, and a training run must not be told an
        # image was re-cut when it was linked from the detector's cut.
        man.append((r["cand_id"], r["image_id"], int(r["det_idx"]), r["seq"], lab, split, rel,
                    r["annotator"], _ts(r["labeled_at"]), r["label_source"], r["stratum"],
                    r["box_px"], r.get("crop_box"), recut))
    if man:
        tbl = pa.table({
            "cand_id": [m[0] for m in man], "image_id": [m[1] for m in man],
            "det_idx": pa.array([m[2] for m in man], pa.int32()),
            "seq": [m[3] for m in man], "label": [m[4] for m in man],
            SPLIT_COLUMN: [m[5] for m in man], "rel_path": [m[6] for m in man],
            "annotator": [m[7] for m in man],
            "labeled_at": pa.array([m[8] for m in man], pa.timestamp("us", tz="UTC")),
            "label_source": [m[9] for m in man], "stratum": [m[10] for m in man],
            "box_px": pa.array([m[11] for m in man], pa.float32()),
            "crop_box": [m[12] for m in man],
            "crop_adjusted": pa.array([m[13] for m in man], pa.bool_()),
            "split_key": [SPLIT_KEY] * len(man),
        })
    else:
        tbl = pa.table({c: pa.array([], t) for c, t in [
            ("cand_id", pa.string()), ("image_id", pa.string()), ("det_idx", pa.int32()),
            ("seq", pa.string()), ("label", pa.string()), (SPLIT_COLUMN, pa.string()),
            ("rel_path", pa.string()), ("annotator", pa.string()),
            ("labeled_at", pa.timestamp("us", tz="UTC")), ("label_source", pa.string()),
            ("stratum", pa.string()), ("box_px", pa.float32()),
            ("crop_box", pa.string()), ("crop_adjusted", pa.bool_()),
            ("split_key", pa.string())]})
    root.mkdir(parents=True, exist_ok=True)
    mp = root / "manifest.parquet"
    pq.write_table(tbl, mp, compression="zstd")
    return {"dir": str(root), "manifest": str(mp), "n_crops": len(man),
            "replaced_existing": replaced, "n_missing_crop_file": n_skipped,
            "n_crop_adjusted_recut": n_adjusted, "n_recut_failed": n_recut_failed,
            "counts": {"%s/%s" % k: v for k, v in sorted(counts.items())}}
