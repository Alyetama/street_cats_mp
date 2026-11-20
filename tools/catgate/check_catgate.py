#!/usr/bin/env python3
"""Pre-training checks for the cat gate dataset (catbin_v1 + catbin_test_v1).
Exit 1 on any FAIL.

    python tools/catgate/check_catgate.py [--quick] [--recut-sample N]
        [--dataset DIR] [--test DIR] [--reservation FILE] [--labels-db FILE]
        [--catdet-manifest FILE] [--dog-gate-store FILE] [--recut-include ID,...]

Each check prints one `ok   <name>: ...`, `SKIP <name>: ...` or
`FAIL <name>: ...` line (and `WARN` lines that do not fail); the summary
counts ok, skipped and failed checks apart. The facts are re-derived from the
sources, not taken from the build's plan:
  * labels and boxes from labels.sqlite (read-only URI; --labels-db for a copy);
  * source-frame size, format and EXIF orientation from each frame's header
    (PIL lazy open, every labelled frame);
  * sequences / creators / capture times from ga_meta;
  * crop sha256 and dHash from the files on disk, frame dHash from the 1280
    copies, frame sha256 from the source JPEGs (full mode);
  * every crop-level drop reason (unsure, box, frame, MIN_SIDE, ga_meta,
    same box, same bytes) re-derived from those, never read from the manifest;
  * the split groups recomputed by an independent union-find over every
    labelled frame, including its own implementation of the gate-local
    time-zone co-capture and revisit edges;
  * catdet's splits from the catdet manifest (--catdet-manifest for a copy);
  * (full mode) EVERY included crop RE-CUT from its source frame with the box
    re-read from the database (recut_check.py, in the cv2/PIL env) and
    compared byte for byte;
  * the dog repo's gate_store.py (read as text) and the cv2 env's
    Pillow/libjpeg against what the build recorded.

--quick trusts the manifest's frame sha256, skips the re-cut (unless
--recut-include names crops to re-cut) and the source re-hash; those checks
print SKIP. train_catgate.py gates on the full mode. selftest_check.py uses
--quick and the path options to break each invariant in a temporary copy.
"""
import argparse
import json
import math
import os
import sqlite3
import stat
import struct
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import catgate_common as G  # noqa: E402

C = G.C
RESULTS = []        # (name, status ok|FAIL|SKIP, detail)
_MEMO = {}          # things outside the dataset copy (DB rows, ga_meta, file hashes by inode)


def report(name, ok, detail):
    RESULTS.append((name, "ok" if ok else "FAIL", detail))
    print("%s %s: %s" % ("ok  " if ok else "FAIL", name, detail), flush=True)


def skip(name, detail):
    RESULTS.append((name, "SKIP", detail))
    print("SKIP %s: %s" % (name, detail), flush=True)


def warn(name, detail):
    print("WARN %s: %s" % (name, detail), flush=True)


def failing():
    return [n for n, s, _ in RESULTS if s == "FAIL"]


def memo(key, fn):
    if key not in _MEMO:
        _MEMO[key] = fn()
    return _MEMO[key]


def file_hashes(p):
    """(sha256, dHash-64, dHash-256) of a file, memoised by inode/mtime/size."""
    k = ("fh",) + G.stat_key(p)
    if k not in _MEMO:
        _MEMO[k] = (C.sha256_file(p), C.dhash(str(p)), C.dhash256(str(p)))
    return _MEMO[k]


def frame_dhash(p):
    k = ("fd",) + G.stat_key(p)
    if k not in _MEMO:
        _MEMO[k] = (C.dhash(str(p)), C.dhash256(str(p)))
    return _MEMO[k]


def rect_of(w, h, box):
    """gate_store.cut_crops' rectangle, written again here (float32, int, pad
    int(0.12*long)+4, clip, MIN_SIDE 8)."""
    f = [struct.unpack("f", struct.pack("f", float(v)))[0] for v in box]
    x1, y1, x2, y2 = int(f[0]), int(f[1]), int(f[2]), int(f[3])
    pad = int(0.12 * max(x2 - x1, y2 - y1)) + 4
    a, b, c, d = max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)
    if c - a < 8 or d - b < 8:
        return None
    return (a, b, c, d)


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    un = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / un if un > 0 else 0.0


def metres(a, b):
    la1, la2 = math.radians(a["lat"]), math.radians(b["lat"])
    h = (math.sin((la2 - la1) / 2) ** 2
         + math.cos(la1) * math.cos(la2) * math.sin(math.radians(b["lon"] - a["lon"]) / 2) ** 2)
    return 2 * 6371000.0 * math.asin(min(1.0, math.sqrt(h)))


def tz_pairs(capi):
    """The check's own time-zone co-capture rule (spatial grid, not the
    build's time buckets): different creators, both geotagged, <= TZ_METRES,
    |dt| <= TZ_MAX_SECONDS, dt within TZ_TOL_SECONDS of a multiple of
    TZ_STEP_SECONDS."""
    cell = defaultdict(list)
    for i, m in capi:
        if m.get("ts") is None or m.get("lat") is None or m.get("lon") is None or not m.get("creator"):
            continue
        cell[(math.floor(m["lat"] * 1000), math.floor(m["lon"] * 1000))].append((i, m))
    out = set()
    for (a, b), lst in cell.items():
        near = [x for da in (-1, 0, 1) for db in (-2, -1, 0, 1, 2) for x in cell.get((a + da, b + db), [])]
        for i, mi in lst:
            for j, mj in near:
                if j <= i or mi["creator"] == mj["creator"]:
                    continue
                dt = abs(float(mi["ts"]) - float(mj["ts"]))
                if dt > G.TZ_MAX_SECONDS:
                    continue
                if abs(dt - G.TZ_STEP_SECONDS * round(dt / G.TZ_STEP_SECONDS)) > G.TZ_TOL_SECONDS:
                    continue
                if metres(mi, mj) <= G.TZ_METRES:
                    out.add((i, j))
    return sorted(out)


def revisit_pairs(capi):
    """The check's own same-creator revisit rule (time buckets per creator)."""
    bk = defaultdict(list)
    for i, m in capi:
        if m.get("ts") is None or m.get("lat") is None or m.get("lon") is None or not m.get("creator"):
            continue
        bk[(m["creator"], int(float(m["ts"]) // G.REVISIT_SECONDS))].append((i, m))
    out = set()
    for (cr, b), lst in bk.items():
        cand = lst + bk.get((cr, b + 1), [])
        for k, (i, mi) in enumerate(lst):
            for j, mj in cand[k + 1:]:
                if i != j and abs(float(mi["ts"]) - float(mj["ts"])) <= G.REVISIT_SECONDS \
                        and metres(mi, mj) <= G.REVISIT_METRES:
                    out.add((min(i, j), max(i, j)))
    return sorted(out)


def db_rows(path):
    con = sqlite3.connect("file:%s?mode=ro" % path, uri=True)
    q = ("SELECT l.cand_id, l.label, l.label_source, l.task_type, t.task_type, t.image_id, t.seq, "
         "t.frame_path, t.x1, t.y1, t.x2, t.y2, l.crop_box, t.width, t.height, l.labeled_at FROM labels l "
         "LEFT JOIN tasks t ON t.cand_id = l.cand_id")
    out = {}
    for (cid, lab, src, ltt, ttt, iid, seq, fp, x1, y1, x2, y2, cb, W, H, at) in con.execute(q):
        out[cid] = {"label": lab, "source": src, "ltt": ltt, "ttt": ttt,
                    "image_id": None if iid is None else int(iid), "seq": seq, "frame_path": fp,
                    "box": (x1, y1, x2, y2), "crop_box": cb, "W": W, "H": H, "labeled_at": at}
    con.close()
    return out


def frame_header(path):
    """(w, h, format, exif orientation) from a lazy PIL open (header only), or None."""
    from PIL import Image
    try:
        with Image.open(path) as im:
            return (im.size[0], im.size[1], im.format, im.getexif().get(0x0112))
    except Exception:  # noqa: BLE001
        return None


def parse_db_box(d):
    """(box, source) from a DB row, or raises ValueError on a bad crop_box."""
    if d["crop_box"]:
        j = json.loads(d["crop_box"])
        return (float(j["x1"]), float(j["y1"]), float(j["x2"]), float(j["y2"])), "crop_box"
    return tuple(float(v) for v in d["box"]), "tasks"


def expected_crop_drops(human, FI, meta, crop_sha):
    """{cand_id: crop-level reason or None}, re-derived in the build's order
    from the DB rows, the frame headers, ga_meta and the crop bytes."""
    E = {}
    box = {}
    for c, d in human.items():
        if d["label"] in G.DROP_LABELS:
            E[c] = "unsure"
        try:
            box[c] = parse_db_box(d)
        except (ValueError, KeyError, TypeError):
            E.setdefault(c, "bad_crop_box")
            continue
        b = box[c][0]
        if not (b[2] > b[0] and b[3] > b[1]):
            E.setdefault(c, "degenerate_box")
    by_frame = defaultdict(list)
    for c, d in human.items():
        by_frame[d["image_id"]].append(c)
    for iid, cs in by_frame.items():
        fi = FI.get(iid)
        if fi is None:
            for c in cs:
                E.setdefault(c, "frame_unreadable")
            continue
        W, H = human[cs[0]]["W"], human[cs[0]]["H"]
        if not W or not H or abs(fi[0] - W) > C.SIZE_TOL * W or abs(fi[1] - H) > C.SIZE_TOL * H:
            for c in cs:
                E.setdefault(c, "frame_size_mismatch")
    for c, d in human.items():
        if c in E:
            continue
        fi = FI[d["image_id"]]
        if rect_of(fi[0], fi[1], box[c][0]) is None:
            E[c] = "below_min_side"
            continue
        m = meta.get(d["image_id"])
        if not m or not m.get("creator"):
            E[c] = "no_creator"
        elif m["seq"] != d["seq"]:
            E[c] = "seq_mismatch"
    for iid, cs in by_frame.items():
        pool = [c for c in sorted(cs) if (c not in E or E[c] == "unsure") and c in box]
        parent = {c: c for c in pool}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for i in range(len(pool)):
            for j in range(i + 1, len(pool)):
                if iou(box[pool[i]][0], box[pool[j]][0]) >= G.SAME_BOX_IOU:
                    ra, rb = find(pool[i]), find(pool[j])
                    if ra != rb:
                        parent[rb] = ra
        cl = defaultdict(list)
        for c in pool:
            cl[find(c)].append(c)
        for mem in cl.values():
            if len(mem) < 2:
                continue
            if any(human[c]["label"] in G.DROP_LABELS for c in mem):
                for c in mem:
                    E.setdefault(c, "same_box_unsure")
                continue
            if len({G.LABEL_CLASS.get(human[c]["label"]) for c in mem}) > 1:
                for c in mem:
                    E.setdefault(c, "same_box_label_conflict")
                continue
            keep = min(mem, key=lambda c: (box[c][1] != "crop_box", C.hkey(G.DEDUP_SEED, c), c))
            for c in mem:
                if c != keep:
                    E.setdefault(c, "same_box_duplicate")
    by_bytes = defaultdict(list)
    for c in sorted(human):
        if c not in E and crop_sha.get(c):
            by_bytes[crop_sha[c]].append(c)
    for mem in by_bytes.values():
        if len(mem) < 2:
            continue
        if len({G.LABEL_CLASS.get(human[c]["label"]) for c in mem}) > 1:
            for c in mem:
                E.setdefault(c, "same_bytes_label_conflict")
            continue
        keep = min(mem, key=lambda c: (C.hkey(G.DEDUP_SEED, c), c))
        for c in mem:
            if c != keep:
                E.setdefault(c, "same_bytes_duplicate")
    return {c: E.get(c) for c in human}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", default=str(G.DATASET_DIR))
    ap.add_argument("--test", default=str(G.TEST_DIR))
    ap.add_argument("--reservation", default=str(G.RESERVATION))
    ap.add_argument("--labels-db", default=str(C.LABELS_DB), help="opened read-only (?mode=ro)")
    ap.add_argument("--catdet-manifest", default=str(G.CATDET_MANIFEST))
    ap.add_argument("--dog-gate-store", default=None,
                    help="default: dog_gate_store in data/gate/catgate_local.json")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--recut-sample", type=int, default=0,
                    help="full mode: re-cut only N seeded train/val crops (0 = every crop, the default)")
    ap.add_argument("--recut-include", default="", help="comma-separated cand_ids to re-cut too")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args(argv)
    RESULTS.clear()
    DS, TE = Path(a.dataset), Path(a.test)
    import pyarrow.parquet as pq

    rep = json.load(open(DS / "build_report.json"))
    man = pq.read_table(str(DS / "manifest.parquet")).to_pylist()
    tman = pq.read_table(str(TE / "manifest.parquet")).to_pylist()
    resv = json.load(open(a.reservation))
    cres = json.load(open(C.RESERVATION))
    reserved = set(cres["creators"])
    cman = pq.read_table(str(a.catdet_manifest), columns=["split", "image_id"]).to_pylist()
    catdet = {int(r["image_id"]): r["split"] for r in cman}
    catdet_dropped = {int(i) for i in json.load(open(G.CATDET_REPORT))["groups"].get("dropped_frames", {})}
    dbp = Path(a.labels_db)
    DB = memo(("db",) + G.stat_key(dbp), lambda: db_rows(dbp))
    human = {c: d for c, d in DB.items()
             if d["source"] == "human" and d["ltt"] == "crop_label" and d["ttt"] == "crop_label"}
    man_by = {}
    dup_rows = []
    for r in man:
        if r["cand_id"] in man_by:
            dup_rows.append(r["cand_id"])
        man_by[r["cand_id"]] = r
    cutoff = rep.get("labels_max_labeled_at") or ""

    # ── what is on disk (followlinks, like torchvision's ImageFolder) ──────
    disk = {}                   # cand_id -> (split, class, path)
    stray, twice = [], []
    for base, is_test in ((DS, False), (TE, True)):
        for root, dirs, files in os.walk(base, followlinks=True):
            rel = Path(root).relative_to(base).parts
            depth_ok = 1 if is_test else 2          # class dirs sit at this depth
            for dn in dirs:
                dp = Path(root) / dn
                if os.path.islink(dp):
                    stray.append("symlinked dir %s" % dp)
                elif len(rel) >= depth_ok:
                    stray.append("dir below a class dir %s" % dp)
            for fn in files:
                p = Path(root) / fn
                if os.path.islink(p) or not stat.S_ISREG(os.lstat(p).st_mode):
                    stray.append("not a regular file %s" % p)
                    continue
                if not rel:
                    ok_root = {"manifest.parquet"} | (set() if is_test else
                                                      {"build_report.json"} | G.ULTRALYTICS_CACHE_FILES)
                    if fn not in ok_root:
                        stray.append(str(p))
                    continue
                if is_test:
                    good = len(rel) == 1 and rel[0] in G.CLASSES
                    sp, cls = "test", rel[0]
                else:
                    good = len(rel) == 2 and rel[0] in ("train", "val") and rel[1] in G.CLASSES
                    sp, cls = (rel[0], rel[1]) if len(rel) == 2 else (None, None)
                if not good or not fn.endswith(".jpg"):
                    stray.append(str(p))
                    continue
                cid = fn[:-4]
                if cid in disk:
                    twice.append(cid)
                disk[cid] = (sp, cls, p)

    # ── 1. layout ───────────────────────────────────────────────────────────
    bad = []
    top = sorted(x.name for x in DS.iterdir() if x.is_dir())
    if top != ["train", "val"]:
        bad.append("catbin_v1 dirs %s (want train, val only)" % top)
    for sp in ("train", "val"):
        if (DS / sp).is_dir():
            sub = sorted(x.name for x in (DS / sp).iterdir())
            if sub != list(G.CLASSES):
                bad.append("%s/ holds %s" % (sp, sub))
    tsub = sorted(x.name for x in TE.iterdir() if x.is_dir())
    if tsub != list(G.CLASSES):
        bad.append("test dir holds %s" % tsub)
    if DS.resolve() in TE.resolve().parents or TE.resolve() == DS.resolve():
        bad.append("the test dir sits inside the dataset dir")
    bad += ["stray: %s" % s for s in stray[:5]]
    report("split_layout", not bad and not stray,
           "catbin_v1 = train/ + val/ (each cat/, not_cat/), test dir = cat/, not_cat/ outside it, "
           "no stray file, no symlink, no dir below a class dir (walked with followlinks, as ImageFolder "
           "does)" if not bad and not stray else "%d problems: %s" % (len(bad) + len(stray), bad[:5]))

    # ── 2. files == manifest, both ways ─────────────────────────────────────
    bad = ["manifest lists %s twice" % c for c in dup_rows[:3]] + ["%s on disk twice" % c for c in twice[:3]]
    inc = {c: r for c, r in man_by.items() if r["split"] in G.SPLITS}
    for c, r in inc.items():
        d = disk.get(c)
        if d is None:
            bad.append("%s (%s) has no file" % (c, r["split"]))
        elif (d[0], d[1]) != (r["split"], r["class"]):
            bad.append("%s on disk %s/%s, manifest %s/%s" % (c, d[0], d[1], r["split"], r["class"]))
    for c, d in disk.items():
        if c not in inc:
            bad.append("%s on disk (%s/%s) but manifest says %s" % (
                c, d[0], d[1], man_by[c]["split"] if c in man_by else "nothing"))
    tset = {r["cand_id"]: r for r in tman}
    if set(tset) != {c for c, r in inc.items() if r["split"] == "test"}:
        bad.append("test manifest rows != dataset manifest's test rows")
    for c, r in tset.items():
        if c in man_by and r != man_by[c]:
            bad.append("test manifest row %s differs from the dataset manifest" % c)
            break
    bad_unknown = [r["split"] for r in man if r["split"] not in G.SPLITS + ("dropped",)]
    if bad_unknown:
        bad.append("unknown split values %s" % sorted(set(bad_unknown)))
    nodrop = [c for c, r in man_by.items() if r["split"] == "dropped" and not r["drop_reason"]]
    if nodrop:
        bad.append("%d dropped rows without a reason" % len(nodrop))
    report("files_match_manifest", not bad,
           "%d files on disk == %d included manifest rows (split, class); dropped rows have no file"
           % (len(disk), len(inc)) if not bad else "%d problems, e.g. %s" % (len(bad), bad[:4]))

    # ── 3. manifest covers every human row the build saw ───────────────────
    seen = {c: d for c, d in human.items() if (d["labeled_at"] or "") <= cutoff}
    newer = {c: d for c, d in human.items() if c not in seen}
    dig = G.labels_digest([{"cand_id": c, "label": d["label"], "label_source": d["source"],
                            "task_type": d["ltt"], "crop_box": d["crop_box"], "x1": d["box"][0],
                            "y1": d["box"][1], "x2": d["box"][2], "y2": d["box"][3]}
                           for c, d in seen.items()])
    bad = []
    if not cutoff:
        bad.append("build_report has no labels_max_labeled_at")
    extra = sorted(set(man_by) - set(human))
    if extra:
        bad.append("%d manifest rows are not human crop_label rows (e.g. %s)" % (len(extra), extra[:3]))
    missing = sorted(set(seen) - set(man_by))
    if missing:
        bad.append("%d human rows labelled by the build's cutoff %s are missing (e.g. %s)"
                   % (len(missing), cutoff, missing[:3]))
    relab = sorted(c for c in newer if c in man_by)
    if relab:
        bad.append("%d manifest rows relabelled after the build (e.g. %s at %s): rebuild with --replace"
                   % (len(relab), relab[0], newer[relab[0]]["labeled_at"]))
    if dig != rep.get("inputs", {}).get("labels_rows_digest_sha256"):
        bad.append("digest of the %d human rows labelled by %s != build_report's (rows changed since the "
                   "build: rebuild with --replace)" % (len(seen), cutoff))
    report("manifest_covers_human_rows", not bad,
           "%d manifest rows == the %d human crop_label rows labelled by the build's cutoff %s; their "
           "digest == build_report's" % (len(man_by), len(seen), cutoff) if not bad else "; ".join(bad))
    new = sorted(c for c in newer if c not in man_by)
    if new:
        warn("new_human_rows", "%d human rows labelled since the build (not in the dataset), e.g. %s"
             % (len(new), new[:3]))

    # ── 4. provenance: human only ───────────────────────────────────────────
    bad = []
    for c in inc:
        d = DB.get(c)
        if d is None:
            bad.append((c, "no labels row"))
        elif d["source"] != "human" or d["ltt"] != "crop_label" or d["ttt"] != "crop_label":
            bad.append((c, "%s/%s/%s" % (d["source"], d["ltt"], d["ttt"])))
    for c in disk:
        if c not in DB:
            bad.append((c, "file of a cand_id labels.sqlite does not know"))
    srcs = Counter(d["source"] for d in DB.values())
    report("provenance_human_only", not bad,
           "%d included crops, every one a labels row with label_source='human' and task_type "
           "'crop_label' in labels and tasks (labels table sources: %s)" % (len(inc), dict(srcs))
           if not bad else "%d problems, e.g. %s" % (len(bad), bad[:4]))

    # ── 5. labels agree with the DB; class folder == label ─────────────────
    bad = []
    for c, r in man_by.items():
        d = human.get(c)
        if d is None:
            continue
        why = (" (relabelled after the build at %s: rebuild with --replace)" % d["labeled_at"]
               if (d["labeled_at"] or "") > cutoff else "")
        if r["label"] != d["label"]:
            bad.append((c, "manifest %s, db %s%s" % (r["label"], d["label"], why)))
        elif r["split"] != "dropped" and r["class"] != G.LABEL_CLASS.get(d["label"]):
            bad.append((c, "class %s for db label %s" % (r["class"], d["label"])))
    report("label_agrees_with_db", not bad,
           "%d manifest labels == labels.sqlite; class = cat for cat, not_cat for dog/not_animal/"
           "other_animal" % len(man_by) if not bad else "%d problems, e.g. %s" % (len(bad), bad[:4]))
    bad = [(c, d[1], human[c]["label"]) for c, d in disk.items()
           if c in human and d[1] != G.LABEL_CLASS.get(human[c]["label"])]
    report("class_folder_equals_label", not bad,
           "%d files, folder == class of the labels.sqlite label" % len(disk)
           if not bad else "%d files in the wrong folder, e.g. %s" % (len(bad), bad[:4]))
    bad = [c for c in set(inc) | set(disk) if c in DB and DB[c]["label"] in G.DROP_LABELS]
    report("no_unsure", not bad, "0 unsure crops included (%d unsure rows in the manifest, all dropped)"
           % sum(1 for r in man if r["label"] == "unsure") if not bad
           else "%d unsure crops included, e.g. %s" % (len(bad), bad[:4]))

    # ── 6. files: bytes, hashes, decode ─────────────────────────────────────
    from PIL import Image
    items = sorted(disk.items())

    def probe(item):
        c, (sp, cls, p) = item
        sha, d64, d256 = file_hashes(p)
        try:
            with Image.open(p) as im:
                fmt, mode = im.format, im.mode
                ori = im.getexif().get(0x0112)
                im.load()
                size = im.size
            err = None
        except Exception as exc:  # noqa: BLE001
            fmt = mode = ori = size = None
            err = str(exc)[:60]
        return c, sha, d64, d256, fmt, mode, ori, size, err
    with ThreadPoolExecutor(16) as ex:
        P = {x[0]: x[1:] for x in ex.map(probe, items)}
    bad = []
    for c, (sha, d64, d256, fmt, mode, ori, size, err) in P.items():
        r = man_by.get(c)
        if not r:
            continue
        if sha != r["crop_sha256"]:
            bad.append((c, "sha256 != manifest"))
        if d64 is None or "%016x" % d64 != r["crop_dhash"] or d256 is None or "%064x" % d256 != r["crop_dhash256"]:
            bad.append((c, "dHash != manifest"))
    report("crop_bytes_match_manifest", not bad,
           "%d files: sha256, dHash-64 and dHash-256 == manifest" % len(P)
           if not bad else "%d problems, e.g. %s" % (len(bad), bad[:4]))
    bad = []
    for c, (sha, d64, d256, fmt, mode, ori, size, err) in P.items():
        r = man_by.get(c) or {}
        if err:
            bad.append((c, err))
        elif fmt != "JPEG" or mode != "RGB":
            bad.append((c, "%s %s" % (fmt, mode)))
        elif ori is not None:
            bad.append((c, "EXIF orientation %s" % ori))
        elif size != (r.get("crop_w"), r.get("crop_h")):
            bad.append((c, "size %s != manifest %s" % (size, (r.get("crop_w"), r.get("crop_h")))))
    report("images_open_clean", not bad,
           "%d files decode as RGB JPEG, no EXIF orientation tag, size == manifest" % len(P)
           if not bad else "%d problems, e.g. %s" % (len(bad), bad[:4]))

    # ── source frames: header facts of every labelled frame ────────────────
    frames = defaultdict(list)                   # image_id -> [cand_id] (all human rows)
    for c, d in human.items():
        frames[d["image_id"]].append(c)
    ids = sorted(frames)
    fp_of = {i: DB[frames[i][0]]["frame_path"] for i in ids}

    def hdr(i):
        k = ("hdr", fp_of[i])
        if k not in _MEMO:
            _MEMO[k] = frame_header(fp_of[i])
        return i, _MEMO[k]
    with ThreadPoolExecutor(16) as ex:
        FI = {i: h for i, h in ex.map(hdr, ids) if h is not None}
    rot = sorted(i for i, h in FI.items() if h[3] not in (None, 1))
    unread = sorted(set(ids) - set(FI))
    report("source_frames_unrotated", not rot,
           "%d labelled source frames: EXIF orientation none/1 on all (%s), so gate_store's un-rotated "
           "decode and the boxes share coordinates; formats %s; %d unreadable headers"
           % (len(FI), dict(Counter(str(h[3]) for h in FI.values())), dict(Counter(h[2] for h in FI.values())),
              len(unread)) if not rot else "%d frames carry orientation %s, e.g. %s"
           % (len(rot), sorted({FI[i][3] for i in rot}), rot[:3]))

    # ── 7. framing: box from the DB, rectangle recomputed ──────────────────
    def box_of(c):
        return parse_db_box(DB[c])[0]
    bad = []
    for c, r in inc.items():
        if c not in DB:
            continue
        fi = FI.get(DB[c]["image_id"])
        if fi is None:
            bad.append((c, "source frame header unreadable"))
            continue
        try:
            rect = rect_of(fi[0], fi[1], box_of(c))
        except (ValueError, KeyError, TypeError):
            bad.append((c, "bad crop_box in labels.sqlite"))
            continue
        got = (r["rect_x1"], r["rect_y1"], r["rect_x2"], r["rect_y2"])
        size = P.get(c, (None,) * 8)[6]
        if (r["frame_w"], r["frame_h"]) != (fi[0], fi[1]):
            bad.append((c, "manifest frame %sx%s != source header %sx%s" % (r["frame_w"], r["frame_h"],
                                                                           fi[0], fi[1])))
        elif rect is None:
            bad.append((c, "box under MIN_SIDE"))
        elif rect != got:
            bad.append((c, "rect %s != recomputed %s" % (got, rect)))
        elif size is not None and size != (rect[2] - rect[0], rect[3] - rect[1]):
            bad.append((c, "file %s != rect size" % (size,)))
        elif size is not None and min(size) < G.MIN_SIDE:
            bad.append((c, "under MIN_SIDE"))
        W, H = DB[c]["W"], DB[c]["H"]
        if not W or abs(fi[0] - W) > C.SIZE_TOL * W or abs(fi[1] - H) > C.SIZE_TOL * H:
            bad.append((c, "frame size %sx%s vs tasks %sx%s" % (fi[0], fi[1], W, H)))
        if r["frame_path"] != DB[c]["frame_path"]:
            bad.append((c, "frame_path is not the task's frame"))
    report("min_side_and_rect", not bad,
           "%d crops: rectangle == gate_store rule on the labels.sqlite box (crop_box else tasks box) and "
           "the source header's size, file size == rectangle, >= %d px, frame size within 1%% of tasks"
           % (len(inc), G.MIN_SIDE) if not bad else "%d problems, e.g. %s" % (len(bad), bad[:4]))

    # ── 8. re-cut from the source frames ───────────────────────────────────
    include = {x for x in a.recut_include.split(",") if x}
    if a.quick and not include:
        skip("framing_recut", "--quick mode (no re-cut)")
    else:
        want = set(include)
        if not a.quick:
            want |= {c for c, r in inc.items() if r["split"] == "test"}
            tv = sorted((c for c, r in inc.items() if r["split"] in ("train", "val")),
                        key=lambda c: G.hkey(G.RECUT_SEED, "recut:" + c))
            want |= set(tv[:a.recut_sample] if a.recut_sample > 0 else tv)
        want = {c for c in want if c in disk and c in DB}
        fr = defaultdict(list)
        for c in sorted(want):
            fr[DB[c]["frame_path"]].append([c] + list(box_of(c)) + [str(disk[c][2])])
        rc, out = G.run_env_script("recut_check.py", {"frames": [[str(DB[v[0][0]]["image_id"]), fp, v]
                                                                for fp, v in sorted(fr.items())]},
                                   a.workers, "catgate_recut")
        got = {r["cand_id"]: r for r in out}
        bad = []
        if rc:
            bad.append("recut_check rc %d" % rc)
        for c in sorted(want):
            r = got.get(c)
            if r is None:
                bad.append((c, "no result"))
            elif "error" in r:
                bad.append((c, r["error"]))
            elif not r.get("equal"):
                bad.append((c, "re-cut differs (rect %s, psnr %s)" % (r.get("rect"), r.get("psnr"))))
        nt = sum(1 for c in want if inc[c]["split"] == "test")
        ntv = sum(1 for c in inc if inc[c]["split"] in ("train", "val"))
        report("framing_recut", not bad,
               "%d crops re-cut from their source frames (%d test = all, %d of %d train/val) with the "
               "labels.sqlite box: JPEG bytes identical" % (len(want), nt, len(want) - nt, ntv)
               if not bad else "%d of %d differ, e.g. %s" % (len(bad), len(want), bad[:4]))

    # ── independent metadata ────────────────────────────────────────────────
    meta = memo(("meta", len(ids)), lambda: C.ga_meta(ids))
    split_of = {c: r["split"] for c, r in inc.items()}
    for c, d in disk.items():                    # a file the manifest disowns still counts
        split_of.setdefault(c, d[0])
    img = {c: human[c]["image_id"] if c in human else (DB[c]["image_id"] if c in DB else None)
           for c in split_of}
    seq_t = {c: DB[c]["seq"] if c in DB else None for c in split_of}
    seq_m = {c: (meta.get(img[c]) or {}).get("seq") for c in split_of}
    cr_of = {c: (meta.get(img[c]) or {}).get("creator") for c in split_of}
    creator_of = {i: meta[i]["creator"] for i in ids if i in meta and meta[i].get("creator")}

    # every cut crop: included ones from the dataset files, the rest from the crop cache
    cpath = {}
    for c, r in man_by.items():
        if c in disk:
            cpath[c] = disk[c][2]
        elif r["crop_sha256"] and c in human:
            p = G.CROP_CACHE / ("%s.jpg" % c)
            if p.exists():
                cpath[c] = p
    with ThreadPoolExecutor(16) as ex:
        CHs = dict(zip(sorted(cpath), ex.map(lambda c: file_hashes(cpath[c]), sorted(cpath))))

    # ── 9. crop-level drop reasons re-derived ───────────────────────────────
    E = expected_crop_drops(human, FI, meta, {c: v[0] for c, v in CHs.items()})
    crop_level = set(G.CROP_LEVEL_REASONS)
    bad = []
    for c in human:
        r = man_by.get(c)
        if r is None:
            continue
        got_r = r["drop_reason"] if r["split"] == "dropped" and r["drop_reason"] in crop_level else None
        if got_r != E[c]:
            bad.append((c, "manifest %s/%s, re-derived %s" % (r["split"], r["drop_reason"], E[c])))
    report("drop_reasons_rederived", not bad,
           "every crop-level drop reason re-derived from labels.sqlite, the frame headers, ga_meta and the "
           "crop bytes == the manifest's (%s)" % dict(Counter(v for v in E.values() if v))
           if not bad else "%d rows disagree, e.g. %s" % (len(bad), bad[:4]))

    # ── 10. nothing straddles ───────────────────────────────────────────────
    bad = []
    for name, key in (("image_id", img), ("tasks seq", seq_t), ("ga_meta seq", seq_m)):
        side = defaultdict(set)
        for c, sp in split_of.items():
            if key[c] is not None:
                side[key[c]].add(sp)
        both = [k for k, v in side.items() if len(v) > 1]
        if both:
            bad.append("%d %s in two splits, e.g. %s" % (len(both), name, both[:3]))
    side = defaultdict(set)
    for c, sp in split_of.items():
        if c in man_by:
            side[man_by[c]["group"]].add(sp)
    both = [k for k, v in side.items() if len(v) > 1]
    if both:
        bad.append("%d manifest groups in two splits, e.g. %s" % (len(both), both[:3]))
    nos = [c for c in split_of if not seq_m[c] or not cr_of[c]]
    if nos:
        bad.append("%d included crops without a ga_meta sequence/creator" % len(nos))
    report("no_straddle", not bad,
           "%d crops: no image_id, sequence (tasks and ga_meta) or manifest group in two splits"
           % len(split_of) if not bad else "; ".join(bad))

    # ── 11. groups recomputed over every labelled frame ─────────────────────
    uf = G.UF()
    for i in ids:
        uf.find("f:%d" % i)
        uf.union("f:%d" % i, "s:%s" % DB[frames[i][0]]["seq"])
        m = meta.get(i)
        if m and m.get("seq"):
            uf.union("f:%d" % i, "s:%s" % m["seq"])
    mism = []
    if a.quick:
        fsha = {}
        for r in man:
            if r["frame_sha256"]:
                fsha[int(r["image_id"])] = r["frame_sha256"]
        sha_note = "manifest frame sha256"
    else:
        def sh(i):
            try:
                return i, C.sha256_file(fp_of[i])
            except OSError:
                return i, None
        with ThreadPoolExecutor(16) as ex:
            fsha = {i: s for i, s in ex.map(sh, ids) if s}
        mism = [i for i in ids if any(man_by.get(c, {}).get("frame_sha256") not in (None, fsha.get(i))
                                      for c in frames[i])]
        sha_note = "frame sha256 recomputed from %d source JPEGs" % len(fsha)
    by = defaultdict(list)
    for i, s in fsha.items():
        by[s].append(i)
    for lst in by.values():
        for j in lst[1:]:
            uf.union("f:%d" % lst[0], "f:%d" % j)
    cdec = memo("catdet_decoded", G.catdet_decoded)
    fdh = {}
    nocopy = []
    for i in ids:
        p = G.frame_copy_path(i, cdec)
        if p.exists():
            fdh[i] = frame_dhash(p)
        else:
            nocopy.append(i)
    fpairs = C.confirmed_dhash_pairs([(i, x, y) for i, (x, y) in fdh.items()])
    for x, y in fpairs:
        uf.union("f:%d" % x, "f:%d" % y)
    capi = [(i, {"creator": meta[i]["creator"], "ts": meta[i]["ts"], "lon": meta[i]["lon"],
                 "lat": meta[i]["lat"]}) for i in ids if i in meta]
    tw = memo(("tw", len(capi)), lambda: C.capture_twins(capi))
    co = memo(("co", len(capi)), lambda: C.co_captures(capi))
    tz = memo(("tz", len(capi)), lambda: tz_pairs(capi))
    rv = memo(("rv", len(capi)), lambda: revisit_pairs(capi))
    for x, y in tw + co + tz + rv:
        uf.union("f:%d" % x, "f:%d" % y)

    def dm_load():
        t = pq.read_table(str(G.DEDUP_MAP), columns=["cand_id", "cluster"])
        return list(zip(t["cand_id"].to_pylist(), t["cluster"].to_pylist()))
    by_cl = defaultdict(set)
    for cid, cl in memo("dedup_map", dm_load):
        if cid in human:
            by_cl[cl].add(human[cid]["image_id"])
    for fs in by_cl.values():
        fs = sorted(fs)
        for j in fs[1:]:
            uf.union("f:%d" % fs[0], "f:%d" % j)
    cframe = {c: (human[c]["image_id"] if c in human else img.get(c)) for c in CHs}
    by = defaultdict(list)
    for c, (s, d1, d2) in CHs.items():
        by[s].append(c)
    for lst in by.values():
        for c in lst[1:]:
            if cframe[lst[0]] is not None and cframe[c] is not None:
                uf.union("f:%d" % cframe[lst[0]], "f:%d" % cframe[c])
    citems = sorted((c, v[1], v[2]) for c, v in CHs.items())
    ckey = hash(tuple(citems))
    cpairs = memo(("cpairs", ckey), lambda: C.confirmed_dhash_pairs(citems))
    c64 = memo(("c64", ckey), lambda: C.dhash_pairs([(c, x) for c, x, y in citems], G.CROP_SAME_CREATOR_DHASH))
    for x, y in cpairs:
        if cframe[x] is not None and cframe[y] is not None:
            uf.union("f:%d" % cframe[x], "f:%d" % cframe[y])
    csc = [(x, y) for x, y in c64 if cframe[x] is not None and cframe[y] is not None
           and creator_of.get(cframe[x]) is not None and creator_of.get(cframe[x]) == creator_of.get(cframe[y])]
    for x, y in csc:
        uf.union("f:%d" % cframe[x], "f:%d" % cframe[y])
    root = {}
    for c in split_of:
        if img[c] is not None:
            root[c] = uf.find("f:%d" % img[c])
    gsplits = defaultdict(set)
    for c, rt in root.items():
        gsplits[rt].add(split_of[c])
    cross = [g for g, s in gsplits.items() if len(s) > 1]
    report("groups_recomputed_disjoint", not cross,
           "union-find over %d labelled frames (sequence, %s, frame dHash %d confirmed pairs on the "
           "1280 copies, %d capture twins, %d co-captures, %d time-zone co-captures, %d revisits, "
           "dedup_map, crop sha256 + %d confirmed crop dHash pairs + %d same-creator crop dHash-64 pairs "
           "over %d cut crops): no group spans two splits%s"
           % (len(ids), sha_note, len(fpairs), len(tw), len(co), len(tz), len(rv), len(cpairs), len(csc),
              len(CHs), "" if not nocopy else " (%d frames without a 1280 copy)" % len(nocopy))
           if not cross else "%d recomputed groups span two splits, e.g. %s"
           % (len(cross), [sorted(gsplits[g]) for g in cross[:3]]))
    if a.quick:
        skip("frame_sources_unchanged", "--quick mode (manifest frame sha256 trusted)")
    else:
        report("frame_sources_unchanged", not mism,
               "%d source frames re-hashed: sha256 == manifest frame_sha256 on every one" % len(fsha)
               if not mism else "%d source frames differ from the manifest's sha256 (changed on disk since "
               "the build), e.g. %s" % (len(mism), mism[:3]))

    # ── 12. test = reserved creators only ──────────────────────────────────
    bad = []
    te = [c for c, sp in split_of.items() if sp == "test"]
    tv = [c for c, sp in split_of.items() if sp != "test"]
    nr = sorted({cr_of[c] for c in te} - reserved, key=str)
    if nr:
        bad.append("%d test creators not reserved, e.g. %s" % (len(nr), nr[:3]))
    rin = sorted({cr_of[c] for c in tv} & reserved)
    if rin:
        bad.append("%d reserved creators in train/val" % len(rin))
    croot = C.linked_creators([(x, y) for x, y in co + tz if x in creator_of and y in creator_of], creator_of)
    rroots = {croot[c] for c in reserved if c in croot}
    linked = {c for c, rt in croot.items() if rt in rroots and c not in reserved}
    li = [c for c in split_of if cr_of[c] in linked]
    if li:
        bad.append("%d crops of co-capture-linked creators included" % len(li))
    rgroups = {uf.find("f:%d" % i) for i in ids if creator_of.get(i) in reserved}
    tvr = [c for c in tv if root.get(c) in rgroups]
    if tvr:
        bad.append("%d train/val crops in a group touching a reserved creator" % len(tvr))
    lost = [c for c, d in human.items() if creator_of.get(d["image_id"]) in reserved
            and split_of.get(c) != "test" and E.get(c) is None]
    if lost:
        bad.append("%d reserved-creator crops neither in test nor dropped for a re-derived crop-level "
                   "reason, e.g. %s" % (len(lost), lost[:3]))
    report("test_creators_reserved", not bad,
           "%d test crops from %d creators, all reserved; no reserved creator in train/val; no train/val "
           "crop in a group touching a reserved creator; %d co-capture-linked creator(s) in no split; "
           "every reserved-creator crop with no re-derived crop-level drop is in test"
           % (len(te), len({cr_of[c] for c in te}), len(linked)) if not bad else "; ".join(bad))

    # ── 13. catdet consistency ──────────────────────────────────────────────
    bad = []
    gcat = defaultdict(set)
    for i in ids:
        if i in catdet:
            gcat[uf.find("f:%d" % i)].add(catdet[i])
    for c, sp in split_of.items():
        i = img[c]
        g = gcat.get(root.get(c), set())
        if i in catdet_dropped:
            bad.append((c, "frame catdet dropped"))
        if sp == "train" and ({"val", "test"} & g):
            bad.append((c, "train crop in a group with catdet %s" % sorted(g)))
        if sp == "val" and ({"train", "test"} & g):
            bad.append((c, "val crop in a group with catdet %s" % sorted(g)))
        if sp == "test" and ({"train", "val"} & g):
            bad.append((c, "test crop in a group with catdet %s" % sorted(g)))
        if sp != "test" and catdet.get(i) == "test":
            bad.append((c, "catdet test frame crop in %s" % sp))
        if sp == "test" and catdet.get(i) in ("train", "val"):
            bad.append((c, "test crop on a catdet %s frame" % catdet[i]))
    lost = [c for c, d in human.items() if catdet.get(d["image_id"]) == "test" and split_of.get(c) != "test"
            and E.get(c) is None]
    bad += [(c, "crop of a catdet test frame not in test (no re-derived crop-level drop)") for c in lost]
    ntf = len({img[c] for c in te if catdet.get(img[c]) == "test"})
    report("catdet_consistency", not bad,
           "no train crop shares a group with a catdet val/test frame, no val crop with a catdet "
           "train/test frame, no test crop with a catdet train/val frame; every catdet test frame crop "
           "without a re-derived crop-level drop is gate test (%d of %d catdet test frames); no crop from "
           "a frame catdet dropped" % (ntf, sum(1 for i in catdet if catdet[i] == "test"))
           if not bad else "%d problems, e.g. %s" % (len(bad), bad[:4]))

    # ── 14. crop / frame hashes, twins, dedup_map across splits ────────────
    inc_h = {c: CHs[c] for c in split_of if c in CHs}
    by = defaultdict(list)
    for c, (s, d1, d2) in inc_h.items():
        by[s].append(c)
    dupb = [v for v in by.values() if len(v) > 1]
    sx = [v for v in dupb if len({split_of[c] for c in v}) > 1]
    dx = [(x, y) for x, y in C.confirmed_dhash_pairs([(c, v[1], v[2]) for c, v in inc_h.items()])
          if split_of[x] != split_of[y]]
    ux = [(x, y) for x, y in c64 if x in inc_h and y in inc_h and split_of[x] != split_of[y]]
    usc = [(x, y) for x, y in ux if cr_of.get(x) is not None and cr_of.get(x) == cr_of.get(y)]
    ok = not dupb and not dx and not usc
    report("crop_hash_disjoint", ok,
           "%d included crops: every sha256 unique, 0 dHash-64<=%d & dHash-256<=%d pairs across splits, 0 "
           "same-creator dHash-64<=%d pairs across splits" % (len(inc_h), C.TWIN_DHASH, C.DHASH_CONFIRM,
                                                              G.CROP_SAME_CREATOR_DHASH) if ok
           else "%d duplicate-bytes sets (%d across splits), %d confirmed dHash pairs across splits, %d "
           "same-creator dHash-64<=%d pairs across splits, e.g. %s"
           % (len(dupb), len(sx), len(dx), len(usc), G.CROP_SAME_CREATOR_DHASH, (dupb + dx + usc)[:3]))
    if len(ux) > len(usc):
        warn("crop_dhash64_unconfirmed_cross_creator", "%d cross-split dHash-64<=%d crop pairs of different "
             "creators failed the 256-bit confirmation (left unlinked), e.g. %s"
             % (len(ux) - len(usc), G.CROP_SAME_CREATOR_DHASH, [p for p in ux if p not in usc][:3]))
    fsp = defaultdict(set)
    for c, sp in split_of.items():
        if img[c] is not None:
            fsp[img[c]].add(sp)
    by = defaultdict(set)
    for i, sps in fsp.items():
        if i in fsha:
            by[fsha[i]] |= sps
    sx = [s for s, v in by.items() if len(v) > 1]
    dx = [(x, y) for x, y in fpairs if x in fsp and y in fsp and len(fsp[x] | fsp[y]) > 1]
    report("frame_hash_disjoint", not sx and not dx,
           "%d frames with crops: 0 byte-identical sources and 0 confirmed frame dHash pairs across splits"
           % len(fsp) if not sx and not dx else "%d sha256 and %d dHash pairs across splits, e.g. %s"
           % (len(sx), len(dx), dx[:3]))

    def across(pairs):
        return [(x, y) for x, y in pairs if x in fsp and y in fsp and len(fsp[x] | fsp[y]) > 1]
    twx = across(tw)
    report("no_capture_twin_across_splits", not twx,
           "%d capture-twin pairs (same creator, <=%ds and <=%dm), none across splits"
           % (len(tw), C.TWIN_SECONDS, C.TWIN_METRES) if not twx
           else "%d twin pairs across splits, e.g. %s" % (len(twx), twx[:3]))
    cox = across(co)
    report("no_co_capture_across_splits", not cox,
           "%d co-capture pairs (different creators, <=%ds and <=%dm), none across splits"
           % (len(co), C.COCAP_SECONDS, C.COCAP_METRES) if not cox
           else "%d co-capture pairs across splits, e.g. %s" % (len(cox), cox[:3]))
    tzx = across(tz)
    report("no_tz_co_capture_across_splits", not tzx,
           "%d time-zone co-capture pairs (different creators, <=%dm, dt within %ds of a multiple of %d s, "
           "<=%d h), none across splits" % (len(tz), G.TZ_METRES, G.TZ_TOL_SECONDS, G.TZ_STEP_SECONDS,
                                             G.TZ_MAX_SECONDS // 3600) if not tzx
           else "%d time-zone co-capture pairs across splits, e.g. %s" % (len(tzx), tzx[:3]))
    rvx = across(rv)
    report("no_revisit_across_splits", not rvx,
           "%d revisit pairs (same creator, <=%dm and <=%ds), none across splits"
           % (len(rv), G.REVISIT_METRES, G.REVISIT_SECONDS) if not rvx
           else "%d revisit pairs across splits, e.g. %s" % (len(rvx), rvx[:3]))
    dmx = [cl for cl, fs in by_cl.items() if len(set().union(*[fsp.get(i, set()) for i in fs])) > 1]
    report("dedup_map_disjoint", not dmx,
           "%d dedup_map clusters touch the labelled frames, none across splits" % len(by_cl)
           if not dmx else "%d dedup_map clusters across splits, e.g. %s" % (len(dmx), dmx[:3]))

    # ── 15. cap ─────────────────────────────────────────────────────────────
    cap = G.CAP_PER_SEQ_CLASS
    per = Counter((seq_m[c], G.LABEL_CLASS.get(DB[c]["label"]) if c in DB else None)
                  for c, sp in split_of.items() if sp in ("train", "val"))
    over = [k for k, n in per.items() if n > cap]
    tper = Counter((seq_m[c], DB[c]["label"] if c in DB else None) for c in te)
    report("cap_per_sequence_class", not over and rep.get("cap_per_sequence_class") == cap,
           "train/val: max %d crops per (ga_meta sequence, class), cap %d (%s); test not capped "
           "(max %d per sequence/label)" % (max(per.values() or [0]), cap, G.CAP_SOURCE,
                                            max(tper.values() or [0]))
           if not over and rep.get("cap_per_sequence_class") == cap
           else "%d (sequence, class) over %d; report cap %s" % (len(over), cap, rep.get("cap_per_sequence_class")))

    # ── 16. counts: disk == manifest == report ─────────────────────────────
    bad = []
    for sp in G.SPLITS:
        for k in G.CLASSES:
            nd = sum(1 for d in disk.values() if d[0] == sp and d[1] == k)
            nm = sum(1 for r in man if r["split"] == sp and r["class"] == k)
            nr_ = rep["splits"][sp][k]
            if not nd == nm == nr_:
                bad.append("%s/%s disk %d manifest %d report %d" % (sp, k, nd, nm, nr_))
        if rep["splits"][sp]["crops"] != sum(1 for r in man if r["split"] == sp):
            bad.append("%s crops report %s" % (sp, rep["splits"][sp]["crops"]))
    dr = Counter(r["drop_reason"] for r in man if r["split"] == "dropped")
    if dict(dr) != rep["drops"]["by_reason"]:
        bad.append("drop reasons manifest %s report %s" % (dict(dr), rep["drops"]["by_reason"]))
    if rep.get("manifest_sha256") != C.sha256_file(DS / "manifest.parquet"):
        bad.append("manifest.parquet sha256 differs from build_report")
    if rep.get("test_manifest_sha256") != C.sha256_file(TE / "manifest.parquet"):
        bad.append("test manifest sha256 differs from build_report")
    if rep.get("manifest_rows") != len(man):
        bad.append("manifest rows %d, report %s" % (len(man), rep.get("manifest_rows")))
    report("counts_equal", not bad,
           "per split and class disk == manifest == build_report; drop reasons and manifest sha256 match"
           if not bad else "; ".join(bad[:6]))

    # ── 17. the reservation ─────────────────────────────────────────────────
    bad = []
    tfiles = {c: d for c, d in disk.items() if d[0] == "test"}
    want_doc = {
        "kind": "catbin_test_reservation", "version": 1, "name": G.TEST_NAME, "rule": G.RESERVATION_RULE,
        "catdet_reservation_sha256": C.sha256_file(C.RESERVATION),
        "cand_ids": sorted(tfiles), "image_ids": sorted({str(img[c]) for c in tfiles}),
        "seqs": sorted({seq_t[c] for c in tfiles}), "creators": sorted({cr_of[c] for c in tfiles}, key=str),
        "crop_sha256": {c: P.get(c, (None,))[0] for c in sorted(tfiles)},
        "classes": {k: sum(1 for d in tfiles.values() if d[1] == k) for k in G.CLASSES}}
    for k, v in want_doc.items():
        if resv.get(k) != v:
            bad.append("reservation %s differs from what the test files say" % k)
    extra_keys = set(resv) - set(want_doc) - {"created_at", "dataset_build_id"}
    if extra_keys:
        bad.append("reservation has unknown keys %s" % sorted(extra_keys))
    if set(resv.get("creators", [])) - reserved:
        bad.append("reservation creators outside the catdet reservation")
    rsha = C.sha256_file(a.reservation)
    if rsha != (rep.get("reservation") or {}).get("sha256"):
        bad.append("reservation sha256 %s != build_report's %s" % (rsha[:12], str((rep.get("reservation") or
                                                                               {}).get("sha256"))[:12]))
    report("reservation_matches", not bad,
           "%s (sha256 %s == build_report): kind, rule, cand_ids, image_ids, sequences, creators (all "
           "catdet-reserved), crop sha256 (exact key set), class counts == the %d test files"
           % (Path(a.reservation).name, rsha[:12], len(tfiles)) if not bad else "; ".join(bad[:5]))
    if (os.stat(a.reservation).st_mode & 0o777) != 0o444:
        warn("reservation_mode", "%s is mode %o, not 444" % (a.reservation, os.stat(a.reservation).st_mode & 0o777))

    # ── 18. production framing source and env unchanged ────────────────────
    bad = []
    gsp = a.dog_gate_store
    try:
        gsp = gsp or G.gate_local()["dog_gate_store"]
        fp = memo(("gs",) + G.stat_key(gsp), lambda: G.gate_store_fingerprint(gsp))
    except (OSError, ValueError, SystemExit) as exc:
        fp = None
        bad.append("cannot read the dog gate_store.py: %s" % exc)
    recd = rep.get("gate_store")
    if fp is not None:
        if not recd:
            bad.append("build_report records no gate_store fingerprint")
        else:
            for k in ("func_sha256", "consts"):
                if fp[k] != recd.get(k):
                    diff = sorted(x for x in set(fp[k]) | set(recd.get(k) or {})
                                  if fp[k].get(x) != (recd.get(k) or {}).get(x))
                    bad.append("gate_store %s changed since the build: %s" % (k, diff))
        if fp["rect_rule_disagreements_of_2000"]:
            bad.append("gate_store.cut_crops_rects disagrees with cut_rect on %d of 2000 boxes"
                       % fp["rect_rule_disagreements_of_2000"])
        if fp["consts"] != {"PAD_FRAC": G.PAD_FRAC, "PAD_PX": G.PAD_PX, "MIN_SIDE": G.MIN_SIDE}:
            bad.append("gate_store constants %s != catgate_common's" % fp["consts"])
    env = memo("env", G.env_fingerprint)
    if not env or env != rep.get("env"):
        bad.append("cv2 env %s != build's %s" % (env, rep.get("env")))
    report("gate_store_unchanged", not bad,
           "the dog repo's gate_store.py (read as text) still has the recorded %s source and constants %s, "
           "its cut_crops_rects == cut_rect on 2000 boxes; cv2 env %s == build's"
           % ("/".join(G.GATE_STORE_FUNCS), fp and fp["consts"], env) if not bad else "; ".join(bad[:4]))

    n_fail = sum(1 for _, s, _ in RESULTS if s == "FAIL")
    n_skip = sum(1 for _, s, _ in RESULTS if s == "SKIP")
    print("%d checks: %d ok, %d skipped, %d FAIL (%s mode)"
          % (len(RESULTS), len(RESULTS) - n_fail - n_skip, n_skip, n_fail, "quick" if a.quick else "full"))
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
