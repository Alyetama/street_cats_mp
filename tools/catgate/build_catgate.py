#!/usr/bin/env python3
"""Build the gen-1 cat GATE dataset (catbin_v1) and its held-out test set.

    python tools/catgate/build_catgate.py [--replace] [--replace-test]
        [--cut-workers 12] [--decode-workers 8]

The cat gate is a crop classifier, cat vs not_cat, run on detector boxes --
the cat project's copy of the dog repo's dog-bin gate (dog vs not_dog). It
exists because the cat detector (catdet_v1) fires on 39% of human-labelled
dog frames at high confidence.

Inputs (all read-only): labels.sqlite (human crop verdicts only), ga_meta
(sequence, creator, time, place), dedup_map (crop re-upload clusters), the
catdet test reservation data/detect/catdet_test_v1.json, the catdet manifest
and build_report (its splits, so detector + gate can be scored end to end on
catdet val/test without leakage), catdet_cache_v1 (catdet's 1280 copies, for
frame dHash), and the source frames named by tasks.frame_path.

Outputs:
  data/gate/catbin_crops_v1/     every cut crop (<cand_id>.jpg) + cut.jsonl (resumable cache)
  data/gate/catbin_frames_v1/    1280 copies of the labelled frames catdet never decoded
                                 (catdet's decode_frames.py, for frame dHash only)
  data/gate/catbin_v1/           train/{cat,not_cat}, val/{cat,not_cat} (hard links to the
                                 crop cache), manifest.parquet (EVERY human row, incl. test
                                 and dropped rows with their reason), build_report.json
  data/gate/catbin_test_v1/      cat/, not_cat/, manifest.parquet -- never inside catbin_v1
  data/gate/catbin_test_v1.json  the test reservation, written once (see --replace-test)

Recipe (README.md has the reasoning and the numbers):
  1. rows: labels JOIN tasks, label_source = 'human', task_type = 'crop_label'
     (both tables). Classes: cat -> cat; dog, not_animal, other_animal ->
     not_cat; unsure is dropped. Nothing else (llm_verdict, siglip_*, priority,
     triage, model output) is read as a label.
  2. box = labels.crop_box when a person redrew it, else tasks.x1..y2;
  3. crops cut by cut_crops.py in the cv2/PIL env, gate_store's way: PIL full
     decode (no EXIF transpose), box padded int(0.12*max(w,h))+4, clipped,
     full resolution, MIN_SIDE 8, JPEG q95 (crop_sources.JPEG_Q);
  4. a frame whose decoded size is > 1% off tasks.width/height is dropped;
     a source frame with an EXIF orientation other than none/1 fails the
     build (gate_store never applies it, so boxes and crops would disagree);
     rows without a ga_meta creator, or whose ga_meta sequence differs from
     tasks.seq, are dropped;
  5. one box, one crop: on a frame, boxes overlapping at IoU >= 0.5 are one
     box (crop_sources.LS_IOU), clustered over the live rows AND the unsure
     rows -- a cluster holding an unsure verdict drops its other members
     (same_box_unsure: a recorded human doubt about that object); otherwise
     agreeing labels keep one (a redraw first, then sha256(0:cand_id)),
     disagreeing labels drop all; then byte-identical crops the same way;
  6. union-find groups over ALL labelled frames with catdet's recipe and
     constants (sequence, byte-identical source, dHash-64 <= 4 confirmed by
     256-bit dHash <= 26 on the 1280 copy, capture twins, co-captures,
     dedup_map) PLUS gate-local edges (catgate_common: time-zone-offset
     co-captures, same-creator revisits <= 10 m / 10 min) PLUS crop edges
     (byte-identical crops, crop dHash-64 <= 4 confirmed by crop dHash-256
     <= 26, and crop dHash-64 <= 4 unconfirmed when both frames share a
     creator), all cut crops included;
  7. test = crops of reserved creators (catdet_test_v1.json). Every other crop
     of a group that touches a reserved creator is dropped, and every crop of
     a creator co-capture-linked (incl. time-zone co-captures) to a reserved
     one; a catdet train/val frame in a group touching a reserved creator
     fails the build;
     a group holding a catdet val frame -> val, a catdet train frame -> train,
     both -> the whole group is dropped (reported); frames catdet's own test
     closure dropped are dropped here too;
  8. cap: at most 3 crops per (sequence, class) in train/val, kept in
     sha256(0:cand_id) order (dog rebuild_crop_dataset default); test is not
     capped (evaluation uses a creator-clustered bootstrap);
  9. the unconstrained groups go to val in sha256(0:group) order until val
     holds 15% of their cats AND 15% of their not_cats, the rest to train;
 10. every invariant asserted on the plan, files written to temp dirs as hard
     links, re-verified on disk, then swapped in. Any failure removes the
     temp output.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import catgate_common as G  # noqa: E402

C = G.C


class BuildError(Exception):
    pass


def log(m):
    print(m, flush=True)


def quart(xs):
    import numpy as np
    if not xs:
        return None
    return [round(float(v), 1) for v in np.percentile(np.asarray(xs, dtype=float), [0, 25, 50, 75, 100])]


# ── 1. human rows ───────────────────────────────────────────────────────────

def load_rows():
    con = C.open_labels_ro()
    tot = con.execute("SELECT count(*), sum(label_source = 'human'), "
                      "sum(label_source = 'human' AND task_type = 'crop_label') FROM labels").fetchone()
    cur = con.execute(
        "SELECT t.cand_id, t.image_id, t.det_idx, t.seq, t.frame_path, t.width, t.height, "
        "       t.x1, t.y1, t.x2, t.y2, t.is_pano, t.iso3, t.queue_name, "
        "       l.label, l.crop_box, l.label_source, l.task_type, l.annotator, l.labeled_at "
        "FROM labels l JOIN tasks t ON t.cand_id = l.cand_id "
        "WHERE l.label_source = 'human' AND l.task_type = 'crop_label' "
        "  AND t.task_type = 'crop_label' ORDER BY t.cand_id")
    cols = [d[0] for d in cur.description]
    rows = [dict(zip(cols, r)) for r in cur.fetchall()]
    con.close()
    for r in rows:
        r["image_id"] = int(r["image_id"])
    return rows, {"labels_rows": tot[0], "labels_human_rows": tot[1],
                  "labels_human_crop_label_rows": tot[2], "rows_joined_to_tasks": len(rows)}


def interleave_by_drive(jobs, path_of):
    by = defaultdict(list)
    for j in jobs:
        parts = Path(path_of(j)).parts
        by[parts[3] if len(parts) > 3 else ""].append(j)
    lanes = [sorted(v, key=path_of) for k, v in sorted(by.items())]
    out = []
    i = 0
    while any(lanes):
        for ln in lanes:
            if i < len(ln):
                out.append(ln[i])
        i += 1
        if all(i >= len(ln) for ln in lanes):
            break
    return out


def run_cut(frames_jobs, workers):
    G.CROP_CACHE.mkdir(parents=True, exist_ok=True)
    jobs = G.CROP_CACHE / "cut_jobs.json"
    out = G.CROP_CACHE / "cut.jsonl"
    C.write_json_atomic(jobs, {"mode": "write", "frames": frames_jobs})
    rc = subprocess.call([G.cv2_python(), "-I", str(HERE / "cut_crops.py"), str(jobs), str(out),
                          "--workers", str(workers)])
    if rc:
        raise BuildError("cut_crops.py failed (%d)" % rc)
    want = {f[0]: f[2] for f in frames_jobs}
    got = {}
    with open(out) as fh:
        for ln in fh:
            r = json.loads(ln)
            if r["image_id"] in want and (r.get("boxes") == want[r["image_id"]] or "error" in r):
                got[r["image_id"]] = r                  # last line wins
    return got


def run_frame_decode(ids, frames_path, workers):
    """1280 copies (catdet's decode_frames.py, the dog sweep's decode) of the
    frames catdet never decoded, into FRAME_CACHE -- for frame dHash only."""
    G.FRAME_CACHE.mkdir(parents=True, exist_ok=True)
    jobs = G.FRAME_CACHE / "decode_jobs.json"
    out = G.FRAME_CACHE / "decode.jsonl"
    C.write_json_atomic(jobs, {"frames": [[str(i), frames_path[i], str(G.FRAME_CACHE / ("%d.jpg" % i))]
                                          for i in sorted(ids)]})
    rc = subprocess.call([G.cv2_python(), "-I", str(C.HERE / "decode_frames.py"), str(jobs), str(out),
                          "--workers", str(workers)])
    if rc:
        raise BuildError("decode_frames.py failed (%d)" % rc)
    ok = {}
    with open(out) as fh:
        for ln in fh:
            r = json.loads(ln)
            ok[int(r["image_id"])] = "error" not in r
    return {i for i in ids if ok.get(i) and (G.FRAME_CACHE / ("%d.jpg" % i)).exists()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--replace", action="store_true",
                    help="rebuild over an existing catbin_vN / catbin_test_vN of this version (atomic swap)")
    ap.add_argument("--replace-test", action="store_true",
                    help="allow rewriting data/gate/catbin_test_vN.json when the test set changed")
    ap.add_argument("--cut-workers", type=int, default=12)
    ap.add_argument("--decode-workers", type=int, default=8)
    a = ap.parse_args(argv)
    for d in (G.DATASET_DIR, G.TEST_DIR):
        if d.exists() and not a.replace:
            log("REFUSED: %s exists (pass --replace to rebuild)" % d)
            return 2
    G.GATE.mkdir(parents=True, exist_ok=True)
    tmp_ds = G.GATE / (".%s.building-%d" % (G.NAME, os.getpid()))
    tmp_te = G.GATE / (".%s.building-%d" % (G.TEST_NAME, os.getpid()))
    try:
        return build(a, tmp_ds, tmp_te)
    except BaseException as exc:
        for d in (tmp_ds, tmp_te):
            shutil.rmtree(d, ignore_errors=True)
        if isinstance(exc, BuildError):
            log("BUILD FAILED (temp output removed): %s" % exc)
            return 1
        raise


def build(a, tmp_ds, tmp_te):
    t0 = time.time()
    T = {}
    loc = C.local_config()
    if not C.RESERVATION.exists():
        raise BuildError("no catdet test reservation %s" % C.RESERVATION)
    res = json.load(open(C.RESERVATION))
    res_sha = C.sha256_file(C.RESERVATION)
    try:
        gs_fp = G.gate_store_fingerprint(G.gate_local()["dog_gate_store"])
    except (OSError, ValueError) as exc:
        raise BuildError("cannot read the dog repo's gate_store.py (%s): the framing this build "
                         "copies could not be recorded" % exc)
    if gs_fp["consts"] != {"PAD_FRAC": G.PAD_FRAC, "PAD_PX": G.PAD_PX, "MIN_SIDE": G.MIN_SIDE} \
            or gs_fp["rect_rule_disagreements_of_2000"]:
        raise BuildError("the dog repo's gate_store framing no longer matches catgate_common: %s" % gs_fp)
    env_fp = G.env_fingerprint()
    if not env_fp:
        raise BuildError("cannot read Pillow/libjpeg of the cv2_python env")
    test_creators = set(res["creators"])
    import pyarrow as pa
    import pyarrow.parquet as pq
    cman = pq.read_table(str(G.CATDET_MANIFEST), columns=["split", "image_id"]).to_pylist()
    catdet_split = {int(r["image_id"]): r["split"] for r in cman}
    crep = json.load(open(G.CATDET_REPORT))
    catdet_dropped = {int(i): w for i, w in crep["groups"].get("dropped_frames", {}).items()}

    # ── 1. rows ─────────────────────────────────────────────────────────────
    rows, src_counts = load_rows()
    labels_sha = G.labels_digest(rows)
    raw_labels = Counter(r["label"] for r in rows)
    unknown = sorted(set(raw_labels) - set(G.LABEL_CLASS) - set(G.DROP_LABELS))
    if unknown:
        raise BuildError("labels with no class mapping: %s" % unknown)
    log("human crop rows: %d %s" % (len(rows), dict(raw_labels)))
    drop = {}                                  # cand_id -> first reason

    def dropr(r, why):
        drop.setdefault(r["cand_id"], why)
    for r in rows:
        r["cls"] = G.LABEL_CLASS.get(r["label"])
        r["box"], r["box_source"] = None, None
        if r["label"] in G.DROP_LABELS:
            dropr(r, "unsure")
        try:
            r["box"], r["box_source"] = G.parse_box(r["x1"], r["y1"], r["x2"], r["y2"], r["crop_box"])
        except (ValueError, KeyError, TypeError):
            dropr(r, "bad_crop_box")
            continue
        b = r["box"]
        if not (b[2] > b[0] and b[3] > b[1]):
            dropr(r, "degenerate_box")
    by_frame = defaultdict(list)
    for r in rows:
        by_frame[r["image_id"]].append(r)
    frames_path = {}
    for iid, rs in by_frame.items():
        fps = {r["frame_path"] for r in rs}
        if len(fps) != 1:
            raise BuildError("frame %d has %d frame paths" % (iid, len(fps)))
        frames_path[iid] = fps.pop()

    # ── 2. cut crops (cv2/PIL env, gate_store's way) ───────────────────────
    t1 = time.time()
    jobs = []
    for iid in sorted(by_frame):
        boxes = [[r["cand_id"]] + list(r["box"]) for r in by_frame[iid]
                 if r["cand_id"] not in drop]
        jobs.append([str(iid), frames_path[iid], boxes, str(G.CROP_CACHE)])
    jobs = interleave_by_drive(jobs, lambda j: j[1])
    cut = run_cut(jobs, a.cut_workers)
    T["cut_s"] = round(time.time() - t1, 1)
    frame_info = {}
    crop_info = {}
    frame_bad = Counter()
    for iid in by_frame:
        r = cut.get(str(iid))
        if r is None or "error" in r:
            frame_bad["frame_unreadable"] += 1
            for x in by_frame[iid]:
                dropr(x, "frame_unreadable")
            if r is not None and r.get("frame_sha256"):
                frame_info[iid] = {"sha256": r["frame_sha256"]}
            continue
        frame_info[iid] = {"sha256": r["frame_sha256"], "w": r["w"], "h": r["h"], "mode": r["mode"],
                           "format": r.get("format"), "exif_orientation": r.get("exif_orientation")}
        for c in r["crops"]:
            crop_info[c["cand_id"]] = c
    log("cut: %d frames, %d crops written, frame problems %s"
        % (len(frame_info), sum(1 for c in crop_info.values() if "skip" not in c), dict(frame_bad)))
    rotated = sorted(i for i, fi in frame_info.items() if fi.get("exif_orientation") not in (None, 1))
    if rotated:
        raise BuildError("%d source frames carry an EXIF orientation other than none/1 (e.g. %s): "
                         "gate_store never applies it, so a detector that does would cut the wrong "
                         "region; decide how to handle them before building" % (len(rotated), rotated[:5]))

    # ── 3. 1280 copies for frame dHash ─────────────────────────────────────
    t1 = time.time()
    catdet_ok = G.catdet_decoded()
    need = {i for i in by_frame if i not in catdet_ok}
    own_ok = run_frame_decode(need, frames_path, a.decode_workers) if need else set()
    T["frame_decode_s"] = round(time.time() - t1, 1)
    log("frame copies: %d from catdet_cache_v1, %d decoded here, %d failed"
        % (len(set(by_frame) & catdet_ok), len(own_ok), len(need - own_ok)))

    # ── 4. hashes (mp14, the same PIL dHash catdet uses) ───────────────────
    t1 = time.time()

    def fhash(iid):
        if iid not in catdet_ok and iid not in own_ok:
            return iid, None, None, None
        p = G.frame_copy_path(iid, catdet_ok)
        return iid, str(p.relative_to(C.REPO)), C.dhash(str(p)), C.dhash256(str(p))

    def chash(cid):
        p = str(G.CROP_CACHE / ("%s.jpg" % cid))
        return cid, C.sha256_file(p), C.dhash(p), C.dhash256(p)
    with ThreadPoolExecutor(16) as ex:
        FH = {i: (rel, d, d2) for i, rel, d, d2 in ex.map(fhash, sorted(by_frame))}
        cut_ids = sorted(c for c, v in crop_info.items() if "skip" not in v)
        CH = {c: (s, d, d2) for c, s, d, d2 in ex.map(chash, cut_ids)}
    for c in cut_ids:
        if CH[c][0] != crop_info[c]["sha256"]:
            raise BuildError("crop %s on disk differs from what cut_crops.py reported" % c)
        if CH[c][1] is None or CH[c][2] is None:
            raise BuildError("dHash failed on crop %s" % c)
    T["hash_s"] = round(time.time() - t1, 1)

    # ── 5. frame / row validity ─────────────────────────────────────────────
    meta = C.ga_meta(set(by_frame))
    for iid, rs in by_frame.items():
        fi = frame_info.get(iid)
        if not fi or "w" not in fi:
            continue
        W, H = rs[0]["width"], rs[0]["height"]
        if not W or not H or abs(fi["w"] - W) > C.SIZE_TOL * W or abs(fi["h"] - H) > C.SIZE_TOL * H:
            frame_bad["frame_size_mismatch"] += 1
            for x in rs:
                dropr(x, "frame_size_mismatch")
    for r in rows:
        if r["cand_id"] in drop:
            continue
        ci = crop_info.get(r["cand_id"])
        if ci is None:
            raise BuildError("no cut result for %s" % r["cand_id"])
        if "skip" in ci:
            dropr(r, "below_min_side")
            continue
        fi = frame_info[r["image_id"]]
        if tuple(ci["rect"]) != G.cut_rect(fi["w"], fi["h"], r["box"]):
            raise BuildError("cut_crops.py rect %s != catgate_common.cut_rect %s for %s"
                             % (ci["rect"], G.cut_rect(fi["w"], fi["h"], r["box"]), r["cand_id"]))
        m = meta.get(r["image_id"])
        if not m or not m.get("creator"):
            dropr(r, "no_creator")
        elif m["seq"] != r["seq"]:
            dropr(r, "seq_mismatch")

    # ── 6. one box, one crop ────────────────────────────────────────────────
    nconf = Counter()
    for iid, rs in by_frame.items():
        # the live rows plus the unsure ones: an unsure verdict on the same
        # physical box is a human doubt about that object
        live = [r for r in rs if r["cand_id"] not in drop
                or (drop[r["cand_id"]] == "unsure" and r["box"] is not None)]
        n = len(live)
        uf = G.UF()
        for i in range(n):
            uf.find(i)
            for j in range(i + 1, n):
                if G.iou(live[i]["box"], live[j]["box"]) >= G.SAME_BOX_IOU:
                    uf.union(i, j)
        cl = defaultdict(list)
        for i in range(n):
            cl[uf.find(i)].append(live[i])
        for mem in cl.values():
            if len(mem) < 2:
                continue
            if any(m["label"] in G.DROP_LABELS for m in mem):
                if any(m["label"] not in G.DROP_LABELS for m in mem):
                    nconf["same_box_unsure_clusters"] += 1
                for m in mem:
                    dropr(m, "same_box_unsure")       # unsure members keep "unsure"
                continue
            if len({m["cls"] for m in mem}) > 1:
                nconf["same_box_conflict_clusters"] += 1
                for m in mem:
                    dropr(m, "same_box_label_conflict")
                continue
            best = min(mem, key=lambda m: (m["box_source"] != "crop_box",
                                           G.hkey(G.DEDUP_SEED, m["cand_id"]), m["cand_id"]))
            for m in mem:
                if m is not best:
                    dropr(m, "same_box_duplicate")
    by_bytes = defaultdict(list)
    for r in rows:
        if r["cand_id"] not in drop:
            by_bytes[CH[r["cand_id"]][0]].append(r)
    for mem in by_bytes.values():
        if len(mem) < 2:
            continue
        if len({m["cls"] for m in mem}) > 1:
            nconf["same_bytes_conflict_clusters"] += 1
            for m in mem:
                dropr(m, "same_bytes_label_conflict")
            continue
        best = min(mem, key=lambda m: (G.hkey(G.DEDUP_SEED, m["cand_id"]), m["cand_id"]))
        for m in mem:
            if m is not best:
                dropr(m, "same_bytes_duplicate")

    # ── 7. groups over ALL labelled frames ─────────────────────────────────
    t1 = time.time()
    uf = G.UF()
    unions = Counter()
    pairs = {}
    ids = sorted(by_frame)
    for iid in ids:
        uf.find("f:%d" % iid)
        uf.union("f:%d" % iid, "s:" + by_frame[iid][0]["seq"])
        m = meta.get(iid)
        if m and m.get("seq"):
            unions["ga_meta_seq_differs"] += uf.union("f:%d" % iid, "s:" + m["seq"])
    by_fsha = defaultdict(list)
    for iid in ids:
        if frame_info.get(iid, {}).get("sha256"):
            by_fsha[frame_info[iid]["sha256"]].append(iid)
    pairs["frame_sha256"] = sum(len(v) - 1 for v in by_fsha.values())
    for lst in by_fsha.values():
        for j in lst[1:]:
            unions["frame_sha256"] += uf.union("f:%d" % lst[0], "f:%d" % j)
    fitems = [(i, FH[i][1], FH[i][2]) for i in ids if FH[i][1] is not None]
    pairs["frame_dhash64_unconfirmed"] = len(C.dhash_pairs([(k, x) for k, x, y in fitems]))
    fdh = C.confirmed_dhash_pairs(fitems)
    pairs["frame_dhash_confirmed"] = len(fdh)
    for x, y in fdh:
        unions["frame_dhash"] += uf.union("f:%d" % x, "f:%d" % y)
    cap_items = [(i, {"creator": meta[i]["creator"], "ts": meta[i]["ts"], "lon": meta[i]["lon"],
                      "lat": meta[i]["lat"]}) for i in ids if i in meta]
    tw = C.capture_twins(cap_items)
    pairs["capture_twin"] = len(tw)
    for x, y in tw:
        unions["capture_twin"] += uf.union("f:%d" % x, "f:%d" % y)
    cocap = C.co_captures(cap_items)
    pairs["co_capture"] = len(cocap)
    for x, y in cocap:
        unions["co_capture"] += uf.union("f:%d" % x, "f:%d" % y)
    tzc = G.tz_co_captures(cap_items)
    pairs["tz_co_capture"] = len(tzc)
    pairs["tz_co_capture_nonzero_offset"] = sum(
        1 for x, y in tzc if abs(float(meta[x]["ts"]) - float(meta[y]["ts"])) > G.TZ_TOL_SECONDS)
    for x, y in tzc:
        unions["tz_co_capture"] += uf.union("f:%d" % x, "f:%d" % y)
    rvs = G.revisits(cap_items)
    pairs["revisit"] = len(rvs)
    for x, y in rvs:
        unions["revisit"] += uf.union("f:%d" % x, "f:%d" % y)
    dm = pq.read_table(str(G.DEDUP_MAP), columns=["cand_id", "cluster"])
    frame_of = {r["cand_id"]: r["image_id"] for r in rows}
    by_cl = defaultdict(set)
    for cid, cl in zip(dm["cand_id"].to_pylist(), dm["cluster"].to_pylist()):
        if cid in frame_of:
            by_cl[cl].add(frame_of[cid])
    pairs["dedup_map_multi_frame_clusters"] = sum(1 for v in by_cl.values() if len(v) > 1)
    for fs in by_cl.values():
        fs = sorted(fs)
        for j in fs[1:]:
            unions["dedup_map"] += uf.union("f:%d" % fs[0], "f:%d" % j)
    by_csha = defaultdict(list)
    for c in cut_ids:
        by_csha[CH[c][0]].append(c)
    pairs["crop_sha256"] = sum(len(v) - 1 for v in by_csha.values())
    for lst in by_csha.values():
        for c in lst[1:]:
            unions["crop_sha256"] += uf.union("f:%d" % frame_of[lst[0]], "f:%d" % frame_of[c])
    citems = [(c, CH[c][1], CH[c][2]) for c in cut_ids]
    pairs["crop_dhash64_unconfirmed"] = len(C.dhash_pairs([(k, x) for k, x, y in citems]))
    cdh = C.confirmed_dhash_pairs(citems)
    pairs["crop_dhash_confirmed"] = len(cdh)
    pairs["crop_dhash_confirmed_cross_frame"] = sum(1 for x, y in cdh if frame_of[x] != frame_of[y])
    for x, y in cdh:
        unions["crop_dhash"] += uf.union("f:%d" % frame_of[x], "f:%d" % frame_of[y])
    cr_of_frame = {i: meta[i]["creator"] for i in ids if i in meta and meta[i].get("creator")}
    csc = [(x, y) for x, y in C.dhash_pairs([(k, x) for k, x, y in citems], G.CROP_SAME_CREATOR_DHASH)
           if cr_of_frame.get(frame_of[x]) is not None
           and cr_of_frame.get(frame_of[x]) == cr_of_frame.get(frame_of[y])]
    pairs["crop_dhash64_same_creator"] = len(csc)
    pairs["crop_dhash64_same_creator_cross_frame"] = sum(1 for x, y in csc if frame_of[x] != frame_of[y])
    for x, y in csc:
        unions["crop_dhash64_same_creator"] += uf.union("f:%d" % frame_of[x], "f:%d" % frame_of[y])
    gseqs = defaultdict(set)
    for iid in ids:
        gseqs[uf.find("f:%d" % iid)].add(by_frame[iid][0]["seq"])
    gid = {iid: "g:" + min(gseqs[uf.find("f:%d" % iid)]) for iid in ids}
    gframes = defaultdict(list)
    for iid in ids:
        gframes[gid[iid]].append(iid)
    T["group_s"] = round(time.time() - t1, 1)
    log("groups: %d over %d frames, unions %s" % (len(gframes), len(ids), dict(unions)))

    # ── 8. split ────────────────────────────────────────────────────────────
    creator_of = {i: meta[i]["creator"] for i in ids if i in meta and meta[i].get("creator")}
    croot = C.linked_creators([(x, y) for x, y in cocap + tzc if x in creator_of and y in creator_of],
                              creator_of)
    reserved_roots = {croot[c] for c in test_creators if c in croot}
    linked_out = sorted(c for c, rt in croot.items() if rt in reserved_roots and c not in test_creators)
    touches_reserved = {g for g, fs in gframes.items()
                        if any(creator_of.get(i) in test_creators for i in fs)}
    g_catdet = {g: {catdet_split[i] for i in fs if i in catdet_split} for g, fs in gframes.items()}
    bad_test = [g for g, s in g_catdet.items() if "test" in s and g not in touches_reserved]
    if bad_test:
        raise BuildError("catdet test frames in groups touching no reserved creator: %s" % bad_test[:3])
    conflict_groups = sorted(g for g, s in g_catdet.items()
                             if g not in touches_reserved and {"train", "val"} <= s)
    catdet_train_in_test_groups = sorted(
        i for g in touches_reserved for i in gframes[g] if catdet_split.get(i) in ("train", "val"))
    if catdet_train_in_test_groups:
        raise BuildError("%d catdet train/val frames sit in groups touching a reserved creator (e.g. %s): "
                         "end-to-end scoring on gate test would include frames the detector trained on"
                         % (len(catdet_train_in_test_groups), catdet_train_in_test_groups[:5]))
    split = {}
    for r in rows:
        c = r["cand_id"]
        if c in drop:
            continue
        iid = r["image_id"]
        g = gid[iid]
        cr = creator_of[iid]
        if cr in linked_out:
            dropr(r, "co_capture_linked_creator")
        elif g in touches_reserved:
            if cr in test_creators:
                split[c] = "test"
            else:
                dropr(r, "test_group_other_creator")
        elif iid in catdet_dropped:
            dropr(r, "catdet_dropped_frame")
        elif g in conflict_groups:
            dropr(r, "catdet_split_conflict")
        elif "val" in g_catdet[g]:
            split[c] = "val"
        elif "train" in g_catdet[g]:
            split[c] = "train"
        else:
            split[c] = "free"
    forced = Counter(split.values())
    # cap (train/val/free; test is never capped)
    per = defaultdict(list)
    for r in rows:
        if split.get(r["cand_id"]) in ("train", "val", "free"):
            per[(r["seq"], r["cls"])].append(r)
    capped = Counter()
    for k in sorted(per):
        lst = sorted(per[k], key=lambda r: (G.hkey(G.CAP_SEED, r["cand_id"]), r["cand_id"]))
        for r in lst[G.CAP_PER_SEQ_CLASS:]:
            capped[r["cls"]] += 1
            del split[r["cand_id"]]
            dropr(r, "cap_per_sequence_class")
    # unconstrained groups -> val until 15% of their cats AND not_cats
    free_rows = defaultdict(list)
    for r in rows:
        if split.get(r["cand_id"]) == "free":
            free_rows[gid[r["image_id"]]].append(r)
    rest = sorted(free_rows, key=lambda g: (G.hkey(G.SPLIT_SEED, g), g))
    tot = Counter(r["cls"] for g in rest for r in free_rows[g])
    want = {k: G.VAL_FRAC * tot[k] for k in G.CLASSES}
    got = Counter()
    for g in rest:
        cnt = Counter(r["cls"] for r in free_rows[g])
        side = "val" if any(cnt[k] and got[k] < want[k] for k in cnt) else "train"
        if side == "val":
            got.update(cnt)
        for r in free_rows[g]:
            split[r["cand_id"]] = side
    for r in rows:
        if r["cand_id"] in drop:
            split.pop(r["cand_id"], None)
    inc = [r for r in rows if r["cand_id"] in split]
    log("split: %s; forced %s; capped %s; val target %s got %s"
        % (dict(Counter(split.values())), dict(forced), dict(capped),
           {k: round(v, 1) for k, v in want.items()}, dict(got)))

    # ── 9. assert on the plan ───────────────────────────────────────────────
    fails = plan_checks(rows, split, drop, gid, creator_of, test_creators, linked_out,
                        catdet_split, touches_reserved, crop_info, frame_info, CH)
    if fails:
        raise BuildError("plan checks failed:\n  " + "\n  ".join(fails))
    log("plan checks: ok")

    # ── 10. write ───────────────────────────────────────────────────────────
    t1 = time.time()
    for sp in ("train", "val"):
        for k in G.CLASSES:
            (tmp_ds / sp / k).mkdir(parents=True)
    for k in G.CLASSES:
        (tmp_te / k).mkdir(parents=True)
    mrows = []
    for r in rows:
        c = r["cand_id"]
        iid = r["image_id"]
        sp = split.get(c, "dropped")
        ci = crop_info.get(c) or {}
        cut_ok = c in CH
        fi = frame_info.get(iid, {})
        m = meta.get(iid) or {}
        f = None
        if sp in ("train", "val"):
            f = "%s/%s/%s.jpg" % (sp, r["cls"], c)
            os.link(G.CROP_CACHE / ("%s.jpg" % c), tmp_ds / f)
        elif sp == "test":
            f = "%s/%s.jpg" % (r["cls"], c)
            os.link(G.CROP_CACHE / ("%s.jpg" % c), tmp_te / f)
        rect = ci.get("rect") if cut_ok else None
        mrows.append({
            "cand_id": c, "split": sp, "drop_reason": drop.get(c),
            "class": r["cls"], "label": r["label"], "label_source": r["label_source"],
            "task_type": r["task_type"], "annotator": r["annotator"], "labeled_at": r["labeled_at"],
            "image_id": str(iid), "det_idx": int(r["det_idx"]), "seq": r["seq"],
            "meta_seq": m.get("seq"), "creator": m.get("creator"), "group": gid[iid],
            "box_source": r["box_source"],
            "x1": r["box"][0] if r["box"] else None, "y1": r["box"][1] if r["box"] else None,
            "x2": r["box"][2] if r["box"] else None, "y2": r["box"][3] if r["box"] else None,
            "rect_x1": rect[0] if rect else None, "rect_y1": rect[1] if rect else None,
            "rect_x2": rect[2] if rect else None, "rect_y2": rect[3] if rect else None,
            "crop_w": ci.get("w") if cut_ok else None, "crop_h": ci.get("h") if cut_ok else None,
            "short_side": min(ci["w"], ci["h"]) if cut_ok else None,
            "size_band": G.size_band(min(ci["w"], ci["h"])) if cut_ok else None,
            "crop_sha256": CH[c][0] if cut_ok else None,
            "crop_dhash": "%016x" % CH[c][1] if cut_ok else None,
            "crop_dhash256": "%064x" % CH[c][2] if cut_ok else None,
            "frame_sha256": fi.get("sha256"), "frame_w": fi.get("w"), "frame_h": fi.get("h"),
            "frame_mode": fi.get("mode"), "rec_w": r["width"], "rec_h": r["height"],
            "frame_path": r["frame_path"], "frame_copy": FH[iid][0],
            "frame_dhash": "%016x" % FH[iid][1] if FH[iid][1] is not None else None,
            "frame_dhash256": "%064x" % FH[iid][2] if FH[iid][2] is not None else None,
            "is_pano": bool(r["is_pano"]), "iso3": r["iso3"], "queue_name": r["queue_name"],
            "ts": m.get("ts"), "lon": m.get("lon"), "lat": m.get("lat"),
            "catdet_split": catdet_split.get(iid) or ("dropped" if iid in catdet_dropped else None),
            "test_creator": m.get("creator") in test_creators,
            "file": f,
        })
    schema = manifest_schema()
    pq.write_table(pa.Table.from_pylist(mrows, schema=schema), str(tmp_ds / "manifest.parquet"))
    pq.write_table(pa.Table.from_pylist([x for x in mrows if x["split"] == "test"], schema=schema),
                   str(tmp_te / "manifest.parquet"))
    T["write_s"] = round(time.time() - t1, 1)
    fails = verify_disk(tmp_ds, tmp_te, mrows)
    if fails:
        raise BuildError("on-disk verify failed:\n  " + "\n  ".join(fails))
    log("on-disk verify: ok")

    # ── 11. reservation (written once) ──────────────────────────────────────
    tests = sorted((x for x in mrows if x["split"] == "test"), key=lambda x: x["cand_id"])
    resv = {
        "kind": "catbin_test_reservation", "version": 1, "name": G.TEST_NAME,
        "rule": G.RESERVATION_RULE,
        "catdet_reservation_sha256": res_sha,
        "cand_ids": [x["cand_id"] for x in tests],
        "image_ids": sorted({x["image_id"] for x in tests}),
        "seqs": sorted({x["seq"] for x in tests}),
        "creators": sorted({x["creator"] for x in tests}),
        "crop_sha256": {x["cand_id"]: x["crop_sha256"] for x in tests},
        "classes": {k: sum(1 for x in tests if x["class"] == k) for k in G.CLASSES},
    }
    resv_state = "new"
    if G.RESERVATION.exists():
        old = json.load(open(G.RESERVATION))
        same = {k: v for k, v in old.items() if k not in ("created_at", "dataset_build_id")} == resv
        if same:
            resv_state = "unchanged"
        elif not a.replace_test:
            diff = sorted(set(old.get("cand_ids", [])) ^ set(resv["cand_ids"]))
            raise BuildError("the test set differs from %s (%d cand_ids differ, e.g. %s); "
                             "pass --replace-test to rewrite it" % (G.RESERVATION, len(diff), diff[:5]))
        else:
            resv_state = "replaced"

    # ── 12. report ──────────────────────────────────────────────────────────
    man_sha = C.sha256_file(tmp_ds / "manifest.parquet")
    build_id = "%s_%s" % (G.NAME, man_sha[:12])
    resv_bytes = None
    if resv_state in ("new", "replaced"):
        doc = dict(resv, created_at=C.now_iso(), dataset_build_id=build_id)
        resv_bytes = json.dumps(doc, indent=1, sort_keys=True).encode()
        resv_sha = hashlib.sha256(resv_bytes).hexdigest()
    else:
        resv_sha = C.sha256_file(G.RESERVATION)
    report = make_report(a, rows, mrows, drop, split, src_counts, raw_labels, labels_sha, frame_bad,
                         frame_info, unions, pairs, gframes, gid, conflict_groups, touches_reserved,
                         catdet_train_in_test_groups, linked_out, forced, capped, want, got, tot,
                         catdet_ok, own_ok, need, res_sha, crep, nconf, man_sha, T, t0, resv_state,
                         resv)
    report["test_manifest_sha256"] = C.sha256_file(tmp_te / "manifest.parquet")
    report["reservation"]["sha256"] = resv_sha
    report["gate_store"] = gs_fp
    report["env"] = env_fp
    C.write_json_atomic(tmp_ds / "build_report.json", report)

    # ── 13. swap ────────────────────────────────────────────────────────────
    old_ds = G.GATE / (".%s.old-%d" % (G.NAME, os.getpid()))
    old_te = G.GATE / (".%s.old-%d" % (G.TEST_NAME, os.getpid()))
    if G.DATASET_DIR.exists():
        os.rename(G.DATASET_DIR, old_ds)
    if G.TEST_DIR.exists():
        os.rename(G.TEST_DIR, old_te)
    os.rename(tmp_te, G.TEST_DIR)
    os.rename(tmp_ds, G.DATASET_DIR)
    shutil.rmtree(old_ds, ignore_errors=True)
    shutil.rmtree(old_te, ignore_errors=True)
    if resv_bytes is not None:
        if G.RESERVATION.exists():
            os.chmod(G.RESERVATION, 0o644)
        tmp = G.RESERVATION.with_name(G.RESERVATION.name + ".tmp-%d" % os.getpid())
        with open(tmp, "wb") as fh:
            fh.write(resv_bytes)
        os.replace(tmp, G.RESERVATION)
        os.chmod(G.RESERVATION, 0o444)
    log(json.dumps({"build_id": report["build_id"], "splits": report["splits_summary"],
                    "drops": report["drops"]["by_reason"], "reservation": resv_state,
                    "timings": report["timings_s"]}, indent=1))
    return 0


def manifest_schema():
    import pyarrow as pa
    s, i, f, b = pa.string(), pa.int64(), pa.float64(), pa.bool_()
    return pa.schema([
        ("cand_id", s), ("split", s), ("drop_reason", s), ("class", s), ("label", s),
        ("label_source", s), ("task_type", s), ("annotator", s), ("labeled_at", s),
        ("image_id", s), ("det_idx", i), ("seq", s), ("meta_seq", s), ("creator", s), ("group", s),
        ("box_source", s), ("x1", f), ("y1", f), ("x2", f), ("y2", f),
        ("rect_x1", i), ("rect_y1", i), ("rect_x2", i), ("rect_y2", i),
        ("crop_w", i), ("crop_h", i), ("short_side", i), ("size_band", s),
        ("crop_sha256", s), ("crop_dhash", s), ("crop_dhash256", s),
        ("frame_sha256", s), ("frame_w", i), ("frame_h", i), ("frame_mode", s),
        ("rec_w", i), ("rec_h", i), ("frame_path", s), ("frame_copy", s),
        ("frame_dhash", s), ("frame_dhash256", s), ("is_pano", b), ("iso3", s), ("queue_name", s),
        ("ts", f), ("lon", f), ("lat", f), ("catdet_split", s), ("test_creator", b), ("file", s)])


def plan_checks(rows, split, drop, gid, creator_of, test_creators, linked_out, catdet_split,
                touches_reserved, crop_info, frame_info, CH):
    bad = []
    inc = [r for r in rows if r["cand_id"] in split]
    if set(split) & set(drop):
        bad.append("rows both included and dropped")
    if set(split.values()) - set(G.SPLITS):
        bad.append("unknown split values %s" % (set(split.values()) - set(G.SPLITS)))
    for field, key in (("cand_id", lambda r: r["cand_id"]), ("image_id", lambda r: r["image_id"]),
                       ("sequence", lambda r: r["seq"]), ("group", lambda r: gid[r["image_id"]])):
        side = defaultdict(set)
        for r in inc:
            side[key(r)].add(split[r["cand_id"]])
        both = [k for k, v in side.items() if len(v) > 1]
        if both:
            bad.append("%d %s(s) in more than one split, e.g. %s" % (len(both), field, both[:3]))
    tv_cr = {creator_of[r["image_id"]] for r in inc if split[r["cand_id"]] != "test"}
    te_cr = {creator_of[r["image_id"]] for r in inc if split[r["cand_id"]] == "test"}
    if te_cr - test_creators:
        bad.append("test creators not reserved: %s" % sorted(te_cr - test_creators)[:3])
    if tv_cr & test_creators:
        bad.append("reserved creators in train/val: %s" % sorted(tv_cr & test_creators)[:3])
    if (tv_cr | te_cr) & set(linked_out):
        bad.append("co-capture-linked creators included")
    for r in inc:
        sp = split[r["cand_id"]]
        cs = catdet_split.get(r["image_id"])
        if r["label"] in G.DROP_LABELS or r["cls"] not in G.CLASSES:
            bad.append("%s has label %s" % (r["cand_id"], r["label"]))
        if r["label_source"] != "human" or r["task_type"] != "crop_label":
            bad.append("%s is not a human crop_label row" % r["cand_id"])
        if sp == "train" and cs in ("val", "test"):
            bad.append("catdet %s frame %d gives a train crop" % (cs, r["image_id"]))
        if sp == "val" and cs in ("train", "test"):
            bad.append("catdet %s frame %d gives a val crop" % (cs, r["image_id"]))
        if cs == "test" and sp != "test":
            bad.append("catdet test frame %d crop in %s" % (r["image_id"], sp))
        ci = crop_info[r["cand_id"]]
        if min(ci["w"], ci["h"]) < G.MIN_SIDE:
            bad.append("%s under MIN_SIDE" % r["cand_id"])
    # every crop of a catdet test frame that survived the crop-level rules is in test
    crop_level = set(G.CROP_LEVEL_REASONS)
    lost = [r["cand_id"] for r in rows if catdet_split.get(r["image_id"]) == "test"
            and r["cand_id"] in drop and drop[r["cand_id"]] not in crop_level]
    if lost:
        bad.append("%d crops of catdet test frames dropped for a split reason, e.g. %s"
                   % (len(lost), lost[:3]))
    per = Counter((r["seq"], r["cls"]) for r in inc if split[r["cand_id"]] in ("train", "val"))
    over = [k for k, n in per.items() if n > G.CAP_PER_SEQ_CLASS]
    if over:
        bad.append("%d (sequence, class) over the cap" % len(over))
    sh = Counter(CH[r["cand_id"]][0] for r in inc)
    if any(n > 1 for n in sh.values()):
        bad.append("duplicate crop bytes among included crops")
    return bad


def verify_disk(ds, te, mrows):
    """What is ON DISK equals the manifest: every file is a row of its split
    and class, every included row has its file, sha256 matches."""
    bad = []
    want = {}
    for x in mrows:
        if x["split"] in ("train", "val"):
            want[str(ds / x["file"])] = x
        elif x["split"] == "test":
            want[str(te / x["file"])] = x
    seen = set()
    for base in (ds, te):
        for root, dirs, files in os.walk(base):
            for fn in files:
                p = os.path.join(root, fn)
                if fn == "manifest.parquet" and root in (str(ds), str(te)):
                    continue
                if fn == "build_report.json" and root == str(ds):
                    continue
                x = want.get(p)
                if x is None:
                    bad.append("file outside the manifest: %s" % p)
                    continue
                seen.add(p)
                if C.sha256_file(p) != x["crop_sha256"]:
                    bad.append("%s bytes differ from manifest" % p)
                if Path(p).parent.name != x["class"]:
                    bad.append("%s filed under %s, class %s" % (p, Path(p).parent.name, x["class"]))
    miss = sorted(set(want) - seen)
    if miss:
        bad.append("%d included rows have no file, e.g. %s" % (len(miss), miss[:3]))
    if (ds / "test").exists():
        bad.append("a test/ dir inside %s" % ds)
    return bad


def make_report(a, rows, mrows, drop, split, src_counts, raw_labels, labels_sha, frame_bad,
                frame_info, unions, pairs, gframes, gid, conflict_groups, touches_reserved,
                catdet_train_in_test_groups, linked_out, forced, capped, want, got, tot, catdet_ok,
                own_ok, need, res_sha, crep, nconf, man_sha, T, t0, resv_state, resv):
    by_reason = Counter(x["drop_reason"] for x in mrows if x["split"] == "dropped")
    by_reason_cls = defaultdict(Counter)
    by_reason_label = defaultdict(Counter)
    for x in mrows:
        if x["split"] == "dropped":
            by_reason_cls[x["drop_reason"]][x["class"] or "none(unsure)"] += 1
            by_reason_label[x["drop_reason"]][x["label"]] += 1

    def stats(sp):
        rs = [x for x in mrows if x["split"] == sp]
        out = {"crops": len(rs)}
        for k in G.CLASSES:
            out[k] = sum(1 for x in rs if x["class"] == k)
        out["labels"] = dict(Counter(x["label"] for x in rs))
        out["frames"] = len({x["image_id"] for x in rs})
        out["sequences"] = len({x["seq"] for x in rs})
        out["creators"] = len({x["creator"] for x in rs})
        out["groups"] = len({x["group"] for x in rs})
        out["box_source"] = dict(Counter(x["box_source"] for x in rs))
        out["pano_share"] = round(sum(x["is_pano"] for x in rs) / max(1, len(rs)), 4)
        out["queue_name"] = dict(Counter(x["queue_name"] for x in rs))
        out["catdet_split_of_frame"] = dict(Counter(str(x["catdet_split"]) for x in rs))
        for k in G.CLASSES:
            ss = [x["short_side"] for x in rs if x["class"] == k]
            out["short_side_px_%s_min_q1_med_q3_max" % k] = quart(ss)
            out["size_bands_%s" % k] = {b: sum(1 for x in rs if x["class"] == k and x["size_band"] == b)
                                        for _, _, b in G.SIZE_BANDS}
        cr = Counter(x["creator"] for x in rs)
        out["largest_creator_share"] = round(max(cr.values()) / len(rs), 4) if rs else None
        out["max_per_seq_class"] = max(Counter((x["seq"], x["class"]) for x in rs).values() or [0])
        return out
    S = {sp: stats(sp) for sp in G.SPLITS}
    tv = {k: S["train"][k] + S["val"][k] for k in G.CLASSES}
    gsz = Counter(gid[i] for fs in gframes.values() for i in fs)
    largest = max(gsz, key=lambda g: gsz[g])
    tr_cr = {x["creator"] for x in mrows if x["split"] == "train"}
    va = [x for x in mrows if x["split"] == "val"]
    code = {p.name: C.sha256_file(p) for p in sorted(HERE.glob("*.py"))}
    report = {
        "name": G.NAME, "test_name": G.TEST_NAME, "version": G.VERSION, "created_at": C.now_iso(),
        "label_source": "human labels only (labels.sqlite label_source='human', crop_label)",
        "build_id": "%s_%s" % (G.NAME, man_sha[:12]), "manifest_sha256": man_sha,
        "labels_max_labeled_at": max((r["labeled_at"] or "") for r in rows),
        "test_manifest_sha256": None,
        "classes": list(G.CLASSES),
        "label_rule": "human labels only: labels JOIN tasks, labels.label_source='human', "
                      "labels.task_type='crop_label' AND tasks.task_type='crop_label'; "
                      "cat -> cat; dog, not_animal, other_animal -> not_cat; unsure dropped. "
                      "box = labels.crop_box when redrawn, else tasks.x1..y2",
        "framing": "dog gate_store.cut_crops: int(box) (float32 first), pad = int(0.12*max(w,h))+4 "
                   "per side, clipped to the frame, full resolution, never resized, MIN_SIDE 8",
        "decode": "dog gate_store._cut: PIL Image.open(BytesIO(raw)); load(); convert('RGB') if not "
                  "RGB; no EXIF transpose, no reduced decode; run under the cv2_python (dogdet) "
                  "interpreter, Pillow %s" % G.env_pillow_version(),
        "jpeg_quality": G.JPEG_QUALITY, "jpeg_quality_source": G.JPEG_SOURCE,
        "cap_per_sequence_class": G.CAP_PER_SEQ_CLASS, "cap_source": G.CAP_SOURCE,
        "cap_applies_to": ["train", "val"], "test_capped": False,
        "inputs": {
            "labels_db": str(C.LABELS_DB.relative_to(C.REPO)),
            "labels_rows_digest_sha256": labels_sha, **src_counts,
            "human_rows_by_label": dict(raw_labels),
            "catdet_reservation": {"path": str(C.RESERVATION.relative_to(C.REPO)), "sha256": res_sha},
            "catdet_manifest_sha256": C.sha256_file(G.CATDET_MANIFEST),
            "catdet_build_id": crep.get("build_id"),
            "catdet_build_report_sha256": C.sha256_file(G.CATDET_REPORT),
            "ga_meta_sha256": C.sha256_file(C.GA_META),
            "dedup_map_sha256": C.sha256_file(G.DEDUP_MAP),
        },
        "provenance": {"code_sha256": code,
                       "catdet_common_sha256": C.sha256_file(C.HERE / "catdet_common.py"),
                       "catdet_decode_frames_sha256": C.sha256_file(C.HERE / "decode_frames.py")},
        "frames": {"labelled_frames": sum(len(fs) for fs in gframes.values()),
                   "problems": dict(frame_bad),
                   "copies_from_catdet_cache": len({i for fs in gframes.values() for i in fs} & catdet_ok),
                   "copies_decoded_here": len(own_ok), "copies_failed": len(need - own_ok),
                   "format": dict(Counter(str(fi.get("format")) for fi in frame_info.values())),
                   "exif_orientation": dict(Counter(str(fi.get("exif_orientation"))
                                                    for fi in frame_info.values()))},
        "dedup": dict(nconf),
        "groups": {"n": len(gframes), "unions": dict(unions), "pairs": pairs,
                   "largest_group_frames": gsz[largest], "largest_group": largest,
                   "groups_touching_reserved_creators": len(touches_reserved),
                   "creators_linked_to_reserved": linked_out,
                   "catdet_split_conflict_groups": len(conflict_groups),
                   "catdet_split_conflict_group_ids": conflict_groups,
                   "catdet_split_conflict_crops_dropped": by_reason.get("catdet_split_conflict", 0),
                   "catdet_trainval_frames_in_reserved_groups": [str(i) for i in catdet_train_in_test_groups]},
        "split_rule": {"forced_before_cap": dict(forced), "capped": dict(capped),
                       "val_target_on_unconstrained_groups": {k: round(v, 1) for k, v in want.items()},
                       "unconstrained_totals": dict(tot), "val_got_from_unconstrained": dict(got),
                       "val_share_overall_trainval": {k: round(S["val"][k] / max(1, tv[k]), 4)
                                                      for k in G.CLASSES},
                       "val_creators_also_in_train": len({x["creator"] for x in va} & tr_cr)},
        "drops": {"by_reason": dict(by_reason), "by_reason_class": {k: dict(v) for k, v in by_reason_cls.items()},
                  "by_reason_label": {k: dict(v) for k, v in by_reason_label.items()},
                  "total": sum(by_reason.values())},
        "splits": S,
        "splits_summary": {sp: {k: S[sp][k] for k in ("crops",) + G.CLASSES} for sp in G.SPLITS},
        "manifest_rows": len(mrows),
        "reservation": {"path": str(G.RESERVATION.relative_to(C.REPO)), "state": resv_state,
                        "cand_ids": len(resv["cand_ids"])},
        "params": {"pad_frac": G.PAD_FRAC, "pad_px": G.PAD_PX, "min_side": G.MIN_SIDE,
                   "same_box_iou": G.SAME_BOX_IOU, "split_seed": G.SPLIT_SEED, "cap_seed": G.CAP_SEED,
                   "dedup_seed": G.DEDUP_SEED, "val_frac": G.VAL_FRAC, "size_tol": C.SIZE_TOL,
                   "twin_dhash": C.TWIN_DHASH, "dhash_confirm_256": C.DHASH_CONFIRM,
                   "twin_seconds": C.TWIN_SECONDS, "twin_metres": C.TWIN_METRES,
                   "twin_seconds_nogeo": C.TWIN_SECONDS_NOGEO, "cocap_seconds": C.COCAP_SECONDS,
                   "cocap_metres": C.COCAP_METRES, "tz_step_seconds": G.TZ_STEP_SECONDS,
                   "tz_tol_seconds": G.TZ_TOL_SECONDS, "tz_max_seconds": G.TZ_MAX_SECONDS,
                   "tz_metres": G.TZ_METRES, "revisit_seconds": G.REVISIT_SECONDS,
                   "revisit_metres": G.REVISIT_METRES,
                   "crop_same_creator_dhash64": G.CROP_SAME_CREATOR_DHASH},
        "timings_s": dict(T, total=round(time.time() - t0, 1)),
    }
    return report


if __name__ == "__main__":
    sys.exit(main())
