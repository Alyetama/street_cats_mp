"""Shared pieces of the gen-1 cat detector build (tools/catdet).

Everything that two of the catdet tools must agree on lives here, so that the
test reservation, the hidden-cat screen, the build and the checker all mean
the same thing by "an eligible frame", "a cat box" and "the 1280 copy":

  * where things are (repo root from __file__, data dirs from the dashboard's
    COMMITTED catreview.config (data_dir, db_path, queue_dir only; every other
    directory is derived here), machine-specific paths from the gitignored local
    config data/detect/catdet_local.json -- never a literal in code);
  * reading the human labels (labels.sqlite, read-only URI, label_source
    'human' only) and deciding frame eligibility with the review dashboard's
    own rules, COPIED here from dashboard/catreview/detect_build.py (which is
    uncommitted work of another effort, so it is never imported): unreviewed
    proposals, unsure, reviewer disagreement, duplicate merge at IoU >= 0.5 or
    containment >= 0.8; its sha256 is recorded in build_report for provenance;
  * the catdet box rule on top of that merge (box_rule): a redrawn box wins,
    and of several redraws the LATEST (labeled_at); a merged group with no
    redraw whose members do not all overlap at IoU >= 0.5 (a tight box joined
    to wide dog-detector boxes only by containment) takes its SMALLEST box when
    every other member contains it at >= 0.8, else the frame is dropped; any
    other group keeps detect_build's per-edge median;
  * the JPEG SOF header parse (a copy of the dog sweep's engine.sof_dims);
  * the 64-bit dHash and capture-twin rule (copies of the dog crop builder's
    rebuild_crop_dataset.dhash / is_capture_twin / capture_twins);
  * seeded ordering helpers.

This module never imports torch or cv2 (it runs under mp14).
"""
import hashlib
import json
import math
import os
import sqlite3
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True          # never drop .pyc files into dashboard/

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]                  # <repo>/tools/catdet/ -> <repo>
sys.path.insert(0, str(REPO / "dashboard"))

from catreview.config import Config     # noqa: E402  (committed attributes only)

CFG = Config(root=str(REPO))
DATA = Path(CFG.data_dir)
DETECT = DATA / "detect"
LABELS_DB = Path(CFG.db_path)
QUEUE_DIR = Path(CFG.queue_dir)
MODELS_DIR = REPO / "models"
RUNS_DIR = MODELS_DIR / "runs"
TRAIN_CONFIG_DIR = DATA / "train" / "ultralytics"
DETECT_BUILD_SRC = REPO / "dashboard" / "catreview" / "detect_build.py"   # provenance only
DET_POOL = DATA / "meta" / "det_gate_pool.parquet"
GA_META = DATA / "meta" / "ga_meta.parquet"
LOCAL_CFG = DETECT / "catdet_local.json"

def _dataset_version():
    """Which build the scripts address: CAT_DATASET_VERSION, default 1.

    v1 is the build catdet_v1_20261118 was trained on and is never rebuilt by
    a later version. A later version (v2, v3, ...) is a NEW directory built
    from the labels as they are now; it keeps the v1 test reservation (the same
    reserved creators stay test, so test numbers stay comparable) and the v1
    1280 cache (a copy is a pure function of its source frame).
    """
    raw = os.environ.get("CAT_DATASET_VERSION", "1").strip() or "1"
    if not raw.isdigit() or not (1 <= int(raw) <= 999):
        raise SystemExit("CAT_DATASET_VERSION must be a whole number 1-999, not %r" % raw)
    return int(raw)


VERSION = _dataset_version()
NAME = "catdet_v%d" % VERSION
DATASET_DIR = DETECT / NAME
TEST_DIR = DETECT / ("catdet_test_v%d" % VERSION)
RESERVATION = DETECT / "catdet_test_v1.json"   # frozen: every version reuses it
CACHE_DIR = DETECT / "catdet_cache_v1"       # 1280 copies of every candidate (shared)
HIDDEN_DIR = DATA / "hidden_cats"
# v1 keeps its original file names (check_catdet / build_report pin their sha256)
HIDDEN_STORE = HIDDEN_DIR / ("flagged.json" if VERSION == 1 else "flagged_v%d.json" % VERSION)
HIDDEN_RAW = HIDDEN_DIR / ("screen_raw.jsonl" if VERSION == 1
                           else "screen_raw_v%d.jsonl" % VERSION)   # every COCO cat detection


def hidden_raw_files():
    """Every earlier screen's raw-detection file, oldest version first (reuse)."""
    out = [HIDDEN_DIR / "screen_raw.jsonl"]
    out += sorted(HIDDEN_DIR.glob("screen_raw_v*.jsonl"),
                  key=lambda p: int(p.stem.rsplit("_v", 1)[1]) if p.stem.rsplit("_v", 1)[1].isdigit() else 0)
    return [p for p in out if p.exists() and p != HIDDEN_RAW]

# ── fixed decisions ─────────────────────────────────────────────────────────
CLASS_NAME = "cat"
IMGSZ = 1280                     # long side of every training copy
JPEG_QUALITY = 95
SIZE_TOL = 0.01                  # decoded vs recorded size, per axis
ROTATED_DROP = frozenset({585688145745443})   # stored rotated (4624x3472 vs 3472x4624)
TEST_SEED = 20261118
TEST_FRAC = 0.12                 # of usable cats
TEST_CREATOR_MAX_CATS = 20       # "modest" creators only (top creator ~23% of cats)
SPLIT_SEED = 0
VAL_FRAC = 0.15                  # of the cats left after the test creators
BG_SEED = 0
BG_SHARE = 0.20                  # backgrounds / frames, per split
BG_PER_SEQ = 2
TWIN_DHASH = 4                   # dog rebuild_crop_dataset / reserve_test_set
DHASH_CONFIRM = 26               # 256-bit dHash bits a dHash-64 pair must also be within:
                                 # whole street frames chain unrelated scenes at dHash-64 <= 4;
                                 # every true near-duplicate measured was <= 26, every
                                 # unrelated cross-creator pair >= 27 (README)
TWIN_SECONDS = 60                # dog rebuild_crop_dataset.capture_twins
TWIN_METRES = 30.0
TWIN_SECONDS_NOGEO = 10
COCAP_SECONDS = 2                # one capture uploaded under two accounts (any creators)
COCAP_METRES = 30.0
DUP_IOU = 0.5                    # detect_build.DUP_IOU
DUP_CONTAIN = 0.8                # detect_build.DUP_CONTAIN
LOOSE_IOU = 0.5                  # box_rule: a group whose members do not all meet this...
NEST_CONTAIN = 0.8               # ...takes its smallest box if every member contains it this much
PSNR_MIN = 30.0                  # check: on-disk copy vs a fresh sweep decode
COCO_CAT = 15
HIDDEN_CONF = 0.5
HIDDEN_IOU = 0.3
HIDDEN_TILE = 1280
HIDDEN_OVERLAP = 0.125           # dog diagnosis infer.py OVERLAP


def local_config():
    """The gitignored per-machine config: interpreters, weights, env file."""
    try:
        with open(LOCAL_CFG) as fh:
            doc = json.load(fh)
    except FileNotFoundError:
        raise SystemExit(
            "missing %s -- create it with keys cv2_python, gpu_python, "
            "coco_weights, comet_env_file (see tools/catdet/README.md)" % LOCAL_CFG)
    for k in ("cv2_python", "gpu_python", "coco_weights", "comet_env_file"):
        if not doc.get(k):
            raise SystemExit("%s lacks %r" % (LOCAL_CFG, k))
    return doc


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def hkey(seed, key):
    """Stable seeded order key (independent of PYTHONHASHSEED)."""
    return hashlib.sha256(("%s:%s" % (seed, key)).encode()).hexdigest()


def write_json_atomic(path, doc):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp-%d" % os.getpid())
    with open(tmp, "w") as fh:
        json.dump(doc, fh, indent=1, sort_keys=True, default=str)
    os.replace(tmp, path)


# ── labels ──────────────────────────────────────────────────────────────────

def open_labels_ro():
    """labels.sqlite is live (WAL): read-only URI, never a writer."""
    return sqlite3.connect("file:%s?mode=ro" % LABELS_DB, uri=True)


def load_human_rows():
    """{int image_id: [row, ...]} of every HUMAN crop verdict, shaped the way
    catreview.detect_build.merge_frame / unreviewed_frames expect, plus the
    task id (cand_id) every box must trace back to."""
    con = open_labels_ro()
    con.row_factory = sqlite3.Row
    frames = defaultdict(list)
    n = 0
    for r in con.execute(
            "SELECT t.cand_id, t.image_id, t.det_idx, t.seq, t.frame_path, "
            "       t.width, t.height, t.x1, t.y1, t.x2, t.y2, t.is_pano, "
            "       l.label, l.crop_box, l.label_source, l.annotator, l.labeled_at "
            "FROM tasks t JOIN labels l ON l.cand_id = t.cand_id "
            "WHERE t.task_type = 'crop_label' AND l.label_source = 'human'"):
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
            "is_pano": bool(d["is_pano"]), "label": d["label"],
            "box": box, "corrected": corrected, "labeled_at": d["labeled_at"],
        })
        n += 1
    con.close()
    return frames, n


# ── duplicate merge: COPIED from dashboard/catreview/detect_build.py ───────
# (iou, iomin, same_object, _median, unreviewed_frames, merge_frame). That file
# is uncommitted work of another effort; a copy keeps these rules fixed.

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


def cluster_rows(rows):
    """detect_build.merge_frame's single-link clustering (same_object)."""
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
    return list(clusters.values())


def merge_with_members(rows):
    """detect_build.merge_frame (same clustering, same refusals, same median /
    first-redraw box: the reservation's eligibility counts were made with it),
    but each merged box also carries its member rows and task ids."""
    if any(r["label"] == "unsure" for r in rows):
        return None, "unsure"
    out = []
    for members in cluster_rows(rows):
        labels = {m["label"] for m in members}
        if len(labels) > 1:
            return None, "reviewers_disagree"
        label = labels.pop()
        fixed = [m for m in members if m["corrected"]]
        if fixed:
            bx = fixed[0]["box"]
        else:
            bx = tuple(_median([m["box"][k] for m in members]) for k in range(4))
        out.append({"label": label, "box": tuple(float(v) for v in bx),
                    "corrected": bool(fixed), "members": members,
                    "cand_ids": sorted(m["cand_id"] for m in members)})
    return out, None


def box_rule(members):
    """The catdet box of one merged group of human rows: (box, rule) or
    (None, reason) when no single box can be trusted.

      redraw / redraw_latest -- a person redrew it; of several, the latest
                                labeled_at (then the larger cand_id) wins;
      single                 -- one row, its box;
      median                 -- all members overlap pairwise at IoU >= 0.5:
                                detect_build's per-edge median;
      smallest_nested        -- some pair overlaps < 0.5 (a tight box chained
                                to wide boxes by containment): the smallest box,
                                provided every member contains it at >= 0.8;
      (None, 'loose_merge_not_nested') otherwise.
    """
    fixed = [m for m in members if m["corrected"]]
    if fixed:
        best = max(fixed, key=lambda m: (m.get("labeled_at") or "", m["cand_id"]))
        return tuple(float(v) for v in best["box"]), ("redraw" if len(fixed) == 1 else "redraw_latest")
    if len(members) == 1:
        return tuple(float(v) for v in members[0]["box"]), "single"
    bxs = [m["box"] for m in members]
    lo = min(iou(bxs[i], bxs[j]) for i in range(len(bxs)) for j in range(i + 1, len(bxs)))
    if lo >= LOOSE_IOU:
        return tuple(float(_median([b[k] for b in bxs])) for k in range(4)), "median"
    small = min(bxs, key=lambda b: ((b[2] - b[0]) * (b[3] - b[1]), b))
    if all(iomin(small, b) >= NEST_CONTAIN for b in bxs):
        return tuple(float(v) for v in small), "smallest_nested"
    return None, "loose_merge_not_nested"


def merge_frame_ref(rows):
    """detect_build.merge_frame, verbatim logic (the drift reference)."""
    if any(r["label"] == "unsure" for r in rows):
        return None, "unsure"
    out = []
    for members in cluster_rows(rows):
        labels = {m["label"] for m in members}
        if len(labels) > 1:
            return None, "reviewers_disagree"
        label = labels.pop()
        fixed = [m for m in members if m["corrected"]]
        if fixed:
            bx = fixed[0]["box"]
        else:
            bx = tuple(_median([m["box"][k] for m in members]) for k in range(4))
        out.append((label,) + tuple(bx) + (bool(fixed),))
    return out, None


# ── JPEG header (copy of the dog sweep's engine.sof_dims) ──────────────────

def sof_dims(buf):
    if len(buf) < 4 or buf[0] != 0xFF or buf[1] != 0xD8:
        return None
    i, n = 2, len(buf)
    while i + 9 < n:
        if buf[i] != 0xFF:
            i += 1
            continue
        marker = buf[i + 1]
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA,
                      0xCB, 0xCD, 0xCE, 0xCF):
            h = (buf[i + 5] << 8) | buf[i + 6]
            w = (buf[i + 7] << 8) | buf[i + 8]
            return (w, h)
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        seg = (buf[i + 2] << 8) | buf[i + 3]
        i += 2 + seg
    return None


def header_dims(path):
    """(w, h) from the SOF marker, reading only as much of the file as needed."""
    try:
        with open(path, "rb") as fh:
            buf = fh.read(1 << 17)
            d = sof_dims(buf)
            if d is None:
                buf += fh.read()
                d = sof_dims(buf)
        return d
    except OSError:
        return None


# ── eligibility ─────────────────────────────────────────────────────────────

def ga_meta(ids):
    """{int image_id: {seq, creator, ts (epoch s), lon, lat}} from ga_meta."""
    import duckdb
    import pyarrow as pa
    con = duckdb.connect()
    con.register("want", pa.table({"image_id": [str(i) for i in sorted(ids)]}))
    out = {}
    q = ("SELECT g.image_id, any_value(g.seq), any_value(g.creator_id), "
         "       any_value(epoch(g.ts)), any_value(g.lon), any_value(g.lat) "
         "FROM read_parquet('%s') g JOIN want w ON w.image_id = g.image_id "
         "GROUP BY g.image_id" % str(GA_META).replace("'", "''"))
    for iid, seq, cr, ts, lon, lat in con.execute(q).fetchall():
        out[int(iid)] = {"seq": seq, "creator": cr,
                         "ts": None if nan_to_none(ts) is None else float(ts),
                         "lon": nan_to_none(lon), "lat": nan_to_none(lat)}
    return out


def eligible_frames(progress=print):
    """Every frame safe to train on, with its merged human boxes.

    Returns (frames, report). frames: {iid: record}; record keys
    iid, seq, creator, ts, lon, lat, is_pano, frame_path, W, H (recorded),
    w0, h0 (SOF), cats [ {box, corrected, cand_ids} ], others Counter,
    n_cats, cand_ids (every human task on the frame).
    """
    rows_by_frame, n_rows = load_human_rows()
    progress("human crop verdicts: %d rows on %d frames" % (n_rows, len(rows_by_frame)))
    unrev = unreviewed_frames(rows_by_frame, DET_POOL)
    excluded = Counter()
    kept = {}
    for iid, rows in rows_by_frame.items():
        if unrev.get(iid):
            excluded["unreviewed_detections"] += 1
            continue
        boxes, why = merge_with_members(rows)
        ref, why_ref = merge_frame_ref(rows)
        if why != why_ref or (boxes is not None and sorted(
                (b["label"],) + b["box"] for b in boxes) != sorted(
                (r[0],) + tuple(float(v) for v in r[1:5]) for r in ref)):
            raise RuntimeError("merge drifted from detect_build.merge_frame on %s" % iid)
        if why:
            excluded[why] += 1
            continue
        if iid in ROTATED_DROP:
            excluded["rotated_frame"] += 1
            continue
        r0 = rows[0]
        if not r0["width"] or not r0["height"]:
            excluded["no_frame_size"] += 1
            continue
        kept[iid] = {"rows": rows, "boxes": boxes}
    progress("after review rules: %d frames kept" % len(kept))

    # decoded size: the SOF header, exactly what the sweep reads
    def probe(iid):
        return iid, header_dims(kept[iid]["rows"][0]["frame_path"])
    with ThreadPoolExecutor(32) as ex:
        dims = dict(ex.map(probe, sorted(kept)))
    meta = ga_meta(kept)
    frames = {}
    n_clipped = 0
    loose_frames = set()            # box_rule could not pick a box: dropped AFTER the counts
    rule_changed = Counter()        # boxes box_rule moved off detect_build's choice
    for iid in sorted(kept):
        k = kept[iid]
        r0 = k["rows"][0]
        W, H = int(r0["width"]), int(r0["height"])
        d = dims.get(iid)
        if d is None:
            excluded["frame_unreadable"] += 1
            continue
        w0, h0 = d
        if abs(w0 - W) > SIZE_TOL * W or abs(h0 - H) > SIZE_TOL * H:
            excluded["size_mismatch"] += 1
            continue
        if max(w0, h0) < IMGSZ:
            excluded["below_1280"] += 1
            continue
        bad = False
        cats, others = [], Counter()
        for b in k["boxes"]:
            x1, y1, x2, y2 = b["box"]
            if b["label"] == CLASS_NAME:
                rb, rule = box_rule(b["members"])
                if rb is None:
                    loose_frames.add(iid)
                else:
                    if rb != b["box"]:
                        rule_changed[rule] += 1
                    x1, y1, x2, y2 = rb
                    b = dict(b, rule=rule)
            # a box may only leave the decoded frame by the frame's own
            # shortfall against the recorded size (+1 px rounding)
            if (x1 < -1 or y1 < -1 or x2 > max(W, w0) + 1 or y2 > max(H, h0) + 1):
                bad = True
                break
            c = (max(0.0, x1), max(0.0, y1), min(float(w0), x2), min(float(h0), y2))
            if c[2] - c[0] < 1 or c[3] - c[1] < 1:
                bad = True
                break
            if c != (x1, y1, x2, y2):
                n_clipped += 1
            if b["label"] == CLASS_NAME:
                cats.append({"box": c, "corrected": b["corrected"],
                             "cand_ids": b["cand_ids"], "rule": b.get("rule", "median")})
            else:
                others[b["label"]] += 1
        if bad:
            excluded["box_outside"] += 1
            continue
        m = meta.get(iid)
        if not m or not m.get("creator"):
            excluded["no_creator"] += 1
            continue
        if m["seq"] != r0["seq"]:
            excluded["seq_mismatch"] += 1
            continue
        frames[iid] = {
            "iid": iid, "seq": r0["seq"], "creator": m["creator"], "ts": m["ts"],
            "lon": m["lon"], "lat": m["lat"], "is_pano": bool(r0["is_pano"]),
            "frame_path": r0["frame_path"], "W": W, "H": H, "w0": w0, "h0": h0,
            "cats": cats, "n_cats": len(cats), "others": dict(others),
            "cand_ids": sorted(r["cand_id"] for r in k["rows"]),
        }
    # The eligibility counts above are the reservation's (made before box_rule
    # existed) and stay comparable; box_rule's drops come after them.
    rep_counts = {
        "eligible_frames": len(frames),
        "eligible_cat_frames": sum(1 for f in frames.values() if f["n_cats"]),
        "eligible_cats": sum(f["n_cats"] for f in frames.values()),
        "eligible_nocat_frames": sum(1 for f in frames.values() if not f["n_cats"]),
    }
    dropped_loose = sorted(i for i in loose_frames if i in frames)
    for i in dropped_loose:
        del frames[i]
    rules = Counter(c["rule"] for f in frames.values() for c in f["cats"])
    rep = {
        "human_rows": n_rows, "human_frames": len(rows_by_frame),
        "excluded": dict(excluded), **rep_counts,
        "box_rule": {"boxes_by_rule": dict(rules),
                     "boxes_moved_off_detect_build_box": dict(rule_changed),
                     "frames_dropped_loose_merge_not_nested": len(dropped_loose),
                     "frames_after_box_rule": len(frames),
                     "cats_after_box_rule": sum(f["n_cats"] for f in frames.values())},
        "boxes_clipped_to_decoded_frame": n_clipped,
        "unreviewed_detections_on_excluded": int(sum(unrev.values())),
    }
    progress("eligible: %s" % json.dumps({k: v for k, v in rep.items() if k != "excluded"}))
    return frames, rep


def bg_pool(frames, seed=BG_SEED, per_seq=BG_PER_SEQ):
    """Background CANDIDATES: zero-cat eligible frames, at most `per_seq` per
    sequence, picked in seeded order. Screened for hidden cats before any is
    used; the build then draws the backgrounds it needs from what survives."""
    by_seq = defaultdict(list)
    for f in frames.values():
        if f["n_cats"] == 0:
            by_seq[f["seq"]].append(f["iid"])
    out = []
    for s, ids in by_seq.items():
        ids.sort(key=lambda i: hkey(seed, i))
        out += ids[:per_seq]
    return sorted(out)


# ── dHash and capture twins (copies of the dog crop builder's) ─────────────

def dhash(path, size=8):
    """64-bit difference hash (dog rebuild_crop_dataset.dhash)."""
    from PIL import Image
    try:
        im = Image.open(path).convert("L").resize((size + 1, size), Image.BILINEAR)
    except Exception:
        return None
    px = list(im.getdata())
    bits = 0
    for r in range(size):
        row = px[r * (size + 1):(r + 1) * (size + 1)]
        for c in range(size):
            bits = (bits << 1) | (1 if row[c] < row[c + 1] else 0)
    return bits


def dhash_pairs(items, max_dist=TWIN_DHASH):
    """[(a, b)] every pair of keys whose hashes are within max_dist bits.
    items: [(key, int hash)]. All pairs, vectorised per row."""
    import numpy as np
    keys = [k for k, h in items if h is not None]
    hs = np.array([h for k, h in items if h is not None], dtype=np.uint64)
    out = []
    for i in range(len(keys) - 1):
        d = np.bitwise_count(hs[i + 1:] ^ hs[i])
        for j in np.flatnonzero(d <= max_dist):
            out.append((keys[i], keys[i + 1 + int(j)]))
    return out


def dhash256(path):
    """256-bit difference hash (16x16): confirms a dHash-64 pair."""
    return dhash(path, 16)


def confirmed_dhash_pairs(items, max_dist=TWIN_DHASH, confirm=DHASH_CONFIRM):
    """dhash_pairs on the 64-bit hashes, keeping a pair only when the 256-bit
    hashes are within `confirm` bits too. items: [(key, h64, h256)]."""
    h256 = {k: b for k, a, b in items}
    return [(x, y) for x, y in dhash_pairs([(k, a) for k, a, b in items], max_dist)
            if h256[x] is not None and h256[y] is not None
            and bin(h256[x] ^ h256[y]).count("1") <= confirm]


def _metres(a, b):
    la1, la2 = math.radians(a["lat"]), math.radians(b["lat"])
    dla = la2 - la1
    dlo = math.radians(b["lon"] - a["lon"])
    h = (math.sin(dla / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin(dlo / 2) ** 2)
    return 2 * 6371000.0 * math.asin(min(1.0, math.sqrt(h)))


def is_capture_twin(a, b, seconds=TWIN_SECONDS, metres=TWIN_METRES,
                    nogeo_seconds=TWIN_SECONDS_NOGEO):
    if not a or not b or a.get("creator") != b.get("creator") \
            or a.get("ts") is None or b.get("ts") is None:
        return False
    dt = abs(float(a["ts"]) - float(b["ts"]))
    if None in (a.get("lon"), a.get("lat"), b.get("lon"), b.get("lat")):
        return dt <= nogeo_seconds
    return dt <= seconds and _metres(a, b) <= metres


def capture_twins(items, seconds=TWIN_SECONDS, metres=TWIN_METRES,
                  nogeo_seconds=TWIN_SECONDS_NOGEO):
    """[(a, b)] a < b: every pair of keys holding twin captures.
    items: [(key, {creator, ts, lon, lat})]. Bucketed by (creator, ts//60)."""
    nogeo_seconds = min(nogeo_seconds, seconds)
    buckets = defaultdict(list)
    for node, cap in items:
        if not cap or not cap.get("creator") or cap.get("ts") is None:
            continue
        buckets[(cap["creator"], int(float(cap["ts"]) // seconds))].append((node, cap))
    out = set()
    for (cr, b), lst in buckets.items():
        cand = lst + buckets.get((cr, b + 1), [])
        for i in range(len(lst)):
            ni, ci = lst[i]
            for nj, cj in cand[i + 1:]:
                if ni != nj and is_capture_twin(ci, cj, seconds, metres, nogeo_seconds):
                    out.add((ni, nj) if ni < nj else (nj, ni))
    return sorted(out)


def co_captures(items, seconds=COCAP_SECONDS, metres=COCAP_METRES):
    """[(a, b)] a < b: frames of ANY two creators taken within `seconds` and
    `metres` of each other -- one capture (one rig) uploaded under two
    accounts. items: [(key, {creator, ts, lon, lat})]; frames without time or
    geo never pair. Returns only pairs of DIFFERENT creators (same-creator
    pairs are capture twins)."""
    buckets = defaultdict(list)
    for node, cap in items:
        if not cap or cap.get("ts") is None or cap.get("lon") is None or cap.get("lat") is None:
            continue
        buckets[int(float(cap["ts"]) // seconds)].append((node, cap))
    out = set()
    for b, lst in buckets.items():
        cand = lst + buckets.get(b + 1, [])
        for i in range(len(lst)):
            ni, ci = lst[i]
            for nj, cj in cand[i + 1:]:
                if ni == nj or ci.get("creator") == cj.get("creator"):
                    continue
                if abs(float(ci["ts"]) - float(cj["ts"])) <= seconds and _metres(ci, cj) <= metres:
                    out.add((ni, nj) if ni < nj else (nj, ni))
    return sorted(out)


def linked_creators(pairs, creator_of):
    """Union-find over creators joined by co-capture pairs: {creator: root}."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in pairs:
        ra, rb = find(creator_of[a]), find(creator_of[b])
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return {c: find(c) for c in list(parent)}


def nan_to_none(v):
    if v is None:
        return None
    try:
        if isinstance(v, float) and math.isnan(v):
            return None
    except TypeError:
        pass
    return v
