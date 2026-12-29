#!/usr/bin/env python3
"""Build the gen-1 cat detector dataset (catdet_v1) and its held-out test set.

    python tools/catdet/build_catdet.py [--replace] [--decode-workers 8]

Inputs (all read-only): labels.sqlite (human verdicts only), det_gate_pool
(every gen-1 proposal, to know which frames were fully reviewed), ga_meta
(sequence, creator, time, place), dedup_map (crop re-upload clusters), the
test reservation data/detect/catdet_test_v1.json (written first by
reserve_test.py, never rewritten here) and the hidden-cat store
data/hidden_cats/flagged.json (hidden_cats.py).

Outputs:
  data/detect/catdet_cache_v1/      1280 copies of every screened candidate + decode.jsonl
  data/detect/catdet_v1/            images/{train,val}, labels/{train,val}, dataset.yaml,
                                    manifest.parquet (train+val+test rows), boxes.parquet,
                                    build_report.json
  data/detect/catdet_test_v1/       images/, labels/, manifest.parquet -- never in dataset.yaml

Recipe (README.md has the reasoning and the numbers):
  1. eligible frames (catdet_common.eligible_frames) -- human labels only;
  2. only frames the hidden-cat screen covered, minus the frames it flagged,
     and minus frames the screen's raw detections (screen_raw.jsonl) flag
     against the FINAL boxes (box_rule can shrink a box, so re-apply the
     IoU < 0.3 rule; no GPU needed);
  3. decode each with the dog sweep's path to a 1280 copy (decode_frames.py);
  4. union-find groups: sequence, byte-identical source (sha256), dHash-64 <= 4
     confirmed by 256-bit dHash <= 26 on the 1280 copies, capture twins (same
     creator, <= 60 s and <= 30 m; <= 10 s without geo), co-captures (ANY two creators, <= 2 s and <= 30 m:
     one rig uploading under two accounts), and dedup_map crop clusters;
  5. every group touching a reserved test creator: its reserved-creator frames
     -> test, every other frame of it is DROPPED from all splits (a group can
     hold other uploaders' frames through a shared capture or a confirmed
     near-duplicate; in test they would break uploader-disjointness, in
     train they would leak). Creators linked to a reserved
     creator by a co-capture count as that uploader: all their frames are
     dropped too. Test therefore holds reserved creators only;
  6. val: remaining groups in sha256(seed 0:group) order until val holds 15% of
     the remaining cats (and 15% of the remaining background candidates);
  7. backgrounds per split: zero-cat frames, seeded, <= 2 per sequence, until
     backgrounds are 20% of the split's frames;
  8. write images (hard links to the cache copies) and labels, recount from disk.
"""
import argparse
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
import catdet_common as C  # noqa: E402

SPLITS = ("train", "val", "test")


class UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if rb < ra:
                ra, rb = rb, ra
            self.p[rb] = ra
            return True
        return False


def quart(xs):
    import numpy as np
    if not xs:
        return None
    a = np.asarray(xs, dtype=float)
    return [round(float(v), 2) for v in np.percentile(a, [0, 25, 50, 75, 100])]


def decode_all(ids, frames, loc, workers, log):
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    jobs = C.CACHE_DIR / "decode_jobs.json"
    out = C.CACHE_DIR / "decode.jsonl"
    C.write_json_atomic(jobs, {"frames": [[str(i), frames[i]["frame_path"],
                                           str(C.CACHE_DIR / ("%d.jpg" % i))] for i in ids]})
    rc = subprocess.call([loc["cv2_python"], "-I", str(HERE / "decode_frames.py"),
                          str(jobs), str(out), "--workers", str(workers)])
    if rc:
        raise SystemExit("decode failed (%d)" % rc)
    info = {}
    with open(out) as fh:
        for line in fh:
            r = json.loads(line)
            info[int(r["image_id"])] = r          # last line wins
    return {i: info.get(i, {"error": "not decoded"}) for i in ids}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--replace", action="store_true",
                    help="remove an earlier build of this version (catdet_vN / catdet_test_vN) first")
    ap.add_argument("--decode-workers", type=int, default=8)
    a = ap.parse_args(argv)
    T = {}
    t0 = time.time()
    log = lambda m: print(m, flush=True)  # noqa: E731

    for d in (C.DATASET_DIR, C.TEST_DIR):
        if d.exists():
            if not a.replace:
                log("REFUSED: %s exists (pass --replace to rebuild)" % d)
                return 2
            shutil.rmtree(d)
    loc = C.local_config()

    # ── inputs ──────────────────────────────────────────────────────────────
    if not C.RESERVATION.exists():
        raise SystemExit("no test reservation; run reserve_test.py first")
    res_sha = C.sha256_file(C.RESERVATION)
    res = json.load(open(C.RESERVATION))
    test_creators = set(res["creators"])
    hid = json.load(open(C.HIDDEN_STORE))
    if hid.get("tier") != "unverified" or hid.get("kind") != "hidden_cats":
        raise SystemExit("%s is not a hidden-cat store" % C.HIDDEN_STORE)
    if hid["reservation_sha256"] != res_sha:
        raise SystemExit("hidden-cat store was made against another reservation")
    hid_sha = C.sha256_file(C.HIDDEN_STORE)
    raw_sha = C.sha256_file(C.HIDDEN_RAW)
    raw_dets = {}
    with open(C.HIDDEN_RAW) as fh:
        for line in fh:
            r = json.loads(line)
            raw_dets[int(r["image_id"])] = r.get("dets", [])
    screened = {int(i) for i in hid["screened"]}
    flagged = {int(i) for i in hid["frames"]}
    unreadable = {int(i) for i in hid.get("unreadable", [])}

    frames, elig = C.eligible_frames(log)
    # v1 is pinned to the labels the reservation was drawn from. A later version
    # is built from the labels as they are now: the reserved creators are still
    # the test set (their new frames join it), everyone else is train/val.
    if C.VERSION == 1 and (elig["eligible_cats"], elig["eligible_frames"]) != (
            res["eligibility"]["eligible_cats"], res["eligibility"]["eligible_frames"]):
        raise SystemExit("labels changed since the reservation (%s vs %s); build a new "
                         "version instead (CAT_DATASET_VERSION=2 ...)" % (elig, res["eligibility"]))
    T["eligibility_s"] = round(time.time() - t0, 1)

    cand = sorted(i for i in frames if i in screened)
    not_screened_cat = sum(1 for i in frames if frames[i]["n_cats"] and i not in screened)
    if not_screened_cat:
        raise SystemExit("%d eligible cat frames were never screened" % not_screened_cat)
    dropped_hidden = Counter()
    keep = []
    reflagged = []
    for i in cand:
        kind = "cat_frame" if frames[i]["n_cats"] else "background_candidate"
        cboxes = [c["box"] for c in frames[i]["cats"]]
        hid_now = any(all(C.iou(d[:4], c) < C.HIDDEN_IOU for c in cboxes)
                      for d in raw_dets.get(i, []) if d[4] >= C.HIDDEN_CONF)
        if i not in flagged and hid_now:
            reflagged.append(i)
        if i in flagged:
            dropped_hidden[kind] += 1
        elif hid_now:
            dropped_hidden["final_box_" + kind] += 1
        elif i in unreadable:
            dropped_hidden["unreadable_" + kind] += 1
        else:
            keep.append(i)
    log("candidates: %d screened eligible, hidden-cat drops %s, %d kept"
        % (len(cand), dict(dropped_hidden), len(keep)))

    # ── decode (dog sweep path) ─────────────────────────────────────────────
    t1 = time.time()
    dec = decode_all(keep, frames, loc, a.decode_workers, log)
    T["decode_s"] = round(time.time() - t1, 1)
    dec_bad = Counter()
    ok = []
    for i in keep:
        d = dec[i]
        f = frames[i]
        if "error" in d:
            dec_bad["decode_error"] += 1
        elif (d["w0"], d["h0"]) != (f["w0"], f["h0"]):
            dec_bad["sof_changed"] += 1
        elif max(d["nw"], d["nh"]) != C.IMGSZ:
            dec_bad["not_1280"] += 1
        else:
            ok.append(i)
    keep = ok
    log("decoded ok: %d, failures %s" % (len(keep), dict(dec_bad)))

    # ── hashes ──────────────────────────────────────────────────────────────
    t1 = time.time()

    def hashes(i):
        cp = str(C.CACHE_DIR / ("%d.jpg" % i))
        return (i, C.sha256_file(frames[i]["frame_path"]), C.dhash(cp), C.sha256_file(cp),
                C.dhash256(cp))
    with ThreadPoolExecutor(16) as ex:
        H = {i: (s, d, w, d2) for i, s, d, w, d2 in ex.map(hashes, keep)}
    if any(d is None or d2 is None for s, d, w, d2 in H.values()):
        raise SystemExit("dHash failed on a cache copy")
    T["hash_s"] = round(time.time() - t1, 1)

    # ── groups ──────────────────────────────────────────────────────────────
    uf = UF()
    unions = Counter()
    for i in keep:
        uf.find("f:%d" % i)
        if uf.union("f:%d" % i, "s:" + frames[i]["seq"]):
            pass
    by_sha = defaultdict(list)
    for i in keep:
        by_sha[H[i][0]].append(i)
    sha_pairs = 0
    for lst in by_sha.values():
        for j in lst[1:]:
            sha_pairs += 1
            unions["sha256"] += uf.union("f:%d" % lst[0], "f:%d" % j)
    dh_raw = len(C.dhash_pairs([(i, H[i][1]) for i in keep]))
    dh_pairs = C.confirmed_dhash_pairs([(i, H[i][1], H[i][3]) for i in keep])
    for x, y in dh_pairs:
        unions["dhash"] += uf.union("f:%d" % x, "f:%d" % y)
    tw_pairs = C.capture_twins([(i, {"creator": frames[i]["creator"], "ts": frames[i]["ts"],
                                     "lon": frames[i]["lon"], "lat": frames[i]["lat"]})
                                for i in keep])
    for x, y in tw_pairs:
        unions["capture_twin"] += uf.union("f:%d" % x, "f:%d" % y)
    cocap = C.co_captures([(i, {"creator": frames[i]["creator"], "ts": frames[i]["ts"],
                                "lon": frames[i]["lon"], "lat": frames[i]["lat"]})
                           for i in keep])
    for x, y in cocap:
        unions["co_capture"] += uf.union("f:%d" % x, "f:%d" % y)
    croot = C.linked_creators(cocap, {i: frames[i]["creator"] for i in keep})
    reserved_roots = {croot[c] for c in test_creators if c in croot}
    linked_out = sorted(c for c, r in croot.items()
                        if r in reserved_roots and c not in test_creators)
    # dedup_map: crops of one photograph re-uploaded under another sequence
    import pyarrow.parquet as pq
    dm = pq.read_table(str(C.QUEUE_DIR / "dedup_map.parquet"), columns=["cand_id", "cluster"])
    cand_frame = {c: i for i in keep for c in frames[i]["cand_ids"]}
    by_cl = defaultdict(set)
    for cid, cl in zip(dm["cand_id"].to_pylist(), dm["cluster"].to_pylist()):
        if cid in cand_frame:
            by_cl[cl].add(cand_frame[cid])
    for fs in by_cl.values():
        fs = sorted(fs)
        for j in fs[1:]:
            unions["dedup_map"] += uf.union("f:%d" % fs[0], "f:%d" % j)
    gid = {}
    root_name = {}
    for i in keep:
        r = uf.find("f:%d" % i)
        root_name.setdefault(r, set()).add(frames[i]["seq"])
    for i in keep:
        r = uf.find("f:%d" % i)
        gid[i] = "g:" + min(root_name[r])
    members = defaultdict(list)
    for i in keep:
        members[gid[i]].append(i)

    # ── split ───────────────────────────────────────────────────────────────
    split = {}
    test_groups = {g for g, lst in members.items()
                   if any(frames[i]["creator"] in test_creators for i in lst)}
    pulled = Counter()
    dropped = {}
    for g in test_groups:
        for i in members[g]:
            if frames[i]["creator"] in test_creators:
                split[i] = "test"
            else:
                dropped[i] = "test_group_other_creator"
    for i in keep:
        if frames[i]["creator"] in linked_out and i not in dropped:
            dropped[i] = "co_capture_linked_creator"
    for i, why in dropped.items():
        pulled["dropped_frames_" + why] += 1
        pulled["dropped_cats_" + why] += frames[i]["n_cats"]
    pulled["dropped_cat_frames"] = sum(1 for i in dropped if frames[i]["n_cats"])
    pulled["dropped_cats"] = sum(frames[i]["n_cats"] for i in dropped)
    pulled["dropped_bg_candidates"] = sum(1 for i in dropped if not frames[i]["n_cats"])
    pulled["dropped_creators"] = len({frames[i]["creator"] for i in dropped})
    pulled["dropped_creators_also_in_other_groups"] = len(
        {frames[i]["creator"] for i in dropped} &
        {frames[i]["creator"] for i in keep if i not in dropped and i not in split})
    # what the closure would pull without the dHash edges (for the report:
    # whole-frame 64-bit dHash is far less specific than on crops)
    uf2 = UF()
    for i in keep:
        uf2.union("f:%d" % i, "s:" + frames[i]["seq"])
    for lst in by_sha.values():
        for j in lst[1:]:
            uf2.union("f:%d" % lst[0], "f:%d" % j)
    for x, y in tw_pairs:
        uf2.union("f:%d" % x, "f:%d" % y)
    for x, y in cocap:
        uf2.union("f:%d" % x, "f:%d" % y)
    for fs in by_cl.values():
        fs = sorted(fs)
        for j in fs[1:]:
            uf2.union("f:%d" % fs[0], "f:%d" % j)
    troots = {uf2.find("f:%d" % i) for i in keep if frames[i]["creator"] in test_creators}
    pulled["frames_without_dhash_edges"] = sum(
        1 for i in keep if uf2.find("f:%d" % i) in troots and frames[i]["creator"] not in test_creators)
    pulled["cats_without_dhash_edges"] = sum(
        frames[i]["n_cats"] for i in keep
        if uf2.find("f:%d" % i) in troots and frames[i]["creator"] not in test_creators)
    for g in list(members):
        members[g] = [i for i in members[g] if i not in dropped]
        if not members[g]:
            del members[g]
    keep = [i for i in keep if i not in dropped]
    rest = sorted((g for g in members if g not in test_groups),
                  key=lambda g: (C.hkey(C.SPLIT_SEED, g), g))
    tot_c = sum(frames[i]["n_cats"] for g in rest for i in members[g])
    tot_b = sum(1 for g in rest for i in members[g] if not frames[i]["n_cats"])
    want = {"cats": C.VAL_FRAC * tot_c, "bg": C.VAL_FRAC * tot_b}
    got = Counter()
    for g in rest:
        c = Counter({"cats": sum(frames[i]["n_cats"] for i in members[g]),
                     "bg": sum(1 for i in members[g] if not frames[i]["n_cats"])})
        side = "val" if any(c[k] and got[k] < want[k] for k in c) else "train"
        if side == "val":
            got.update(c)
        for i in members[g]:
            split[i] = side

    # ── backgrounds ─────────────────────────────────────────────────────────
    chosen = {}
    bg_report = {}
    for sp in SPLITS:
        pos = [i for i in keep if split[i] == sp and frames[i]["n_cats"]]
        for i in pos:
            chosen[i] = sp
        need = int(round(len(pos) * C.BG_SHARE / (1 - C.BG_SHARE)))
        cands = sorted((i for i in keep if split[i] == sp and not frames[i]["n_cats"]),
                       key=lambda i: (C.hkey(C.BG_SEED, "bg:%d" % i), i))
        per_seq = Counter()
        took = 0
        for i in cands:
            if took >= need:
                break
            if per_seq[frames[i]["seq"]] >= C.BG_PER_SEQ:
                continue
            per_seq[frames[i]["seq"]] += 1
            chosen[i] = sp
            took += 1
        bg_report[sp] = {"cat_frames": len(pos), "bg_needed": need, "bg_candidates": len(cands),
                         "bg_taken": took, "shortfall": need - took}
    log("backgrounds: %s" % json.dumps(bg_report))

    # ── write ───────────────────────────────────────────────────────────────
    t1 = time.time()
    tmp_ds = C.DETECT / (".%s.building-%d" % (C.NAME, os.getpid()))
    tmp_te = C.DETECT / (".%s.building-%d" % (C.TEST_DIR.name, os.getpid()))
    for sp in ("train", "val"):
        (tmp_ds / "images" / sp).mkdir(parents=True)
        (tmp_ds / "labels" / sp).mkdir(parents=True)
    (tmp_te / "images").mkdir(parents=True)
    (tmp_te / "labels").mkdir(parents=True)
    rows, box_rows = [], []
    for i in sorted(chosen):
        sp = chosen[i]
        f, d = frames[i], dec[i]
        base = tmp_te if sp == "test" else tmp_ds
        img = base / "images" / ("" if sp == "test" else sp) / ("%d.jpg" % i)
        lab = base / "labels" / ("" if sp == "test" else sp) / ("%d.txt" % i)
        os.link(C.CACHE_DIR / ("%d.jpg" % i), img)
        # the sweep's own mapping: original px * (wd / w0) * s -> net px
        kx = d["wd"] / float(d["w0"]) * d["s"]
        ky = d["hd"] / float(d["h0"]) * d["s"]
        lines = []
        for k, c in enumerate(f["cats"]):
            x1, y1, x2, y2 = c["box"]
            X1, Y1 = max(0.0, x1 * kx), max(0.0, y1 * ky)
            X2, Y2 = min(float(d["nw"]), x2 * kx), min(float(d["nh"]), y2 * ky)
            cx, cy = 0.5 * (X1 + X2) / d["nw"], 0.5 * (Y1 + Y2) / d["nh"]
            w, h = (X2 - X1) / d["nw"], (Y2 - Y1) / d["nh"]
            lines.append("0 %.6f %.6f %.6f %.6f\n" % (cx, cy, w, h))
            box_rows.append({"image_id": str(i), "split": sp, "k": k,
                             "cand_ids": ",".join(c["cand_ids"]), "corrected": c["corrected"],
                             "rule": c["rule"],
                             "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                             "box_px_1280": float(((X2 - X1) * (Y2 - Y1)) ** 0.5)})
        lab.write_text("".join(lines))
        rows.append({
            "split": sp, "image_id": str(i), "seq": f["seq"], "creator": f["creator"],
            "group": gid[i], "sha256": H[i][0], "dhash": "%016x" % H[i][1],
            "dhash256": "%064x" % H[i][3],
            "img_sha256": H[i][2],
            "n_cats": f["n_cats"], "is_bg": f["n_cats"] == 0, "is_pano": f["is_pano"],
            "src": f["frame_path"], "rec_w": f["W"], "rec_h": f["H"],
            "w0": d["w0"], "h0": d["h0"], "reduce": d["reduce"], "wd": d["wd"], "hd": d["hd"],
            "s": d["s"], "out_w": d["nw"], "out_h": d["nh"], "scale": kx, "scale_y": ky,
            "ts": f["ts"], "lon": f["lon"], "lat": f["lat"],
            "test_creator": f["creator"] in test_creators,
            "others": json.dumps(f["others"], sort_keys=True),
            "cand_ids": ",".join(f["cand_ids"]),
        })
    import pyarrow as pa
    man = pa.Table.from_pylist(rows)
    pq.write_table(man, str(tmp_ds / "manifest.parquet"))
    pq.write_table(pa.Table.from_pylist(box_rows), str(tmp_ds / "boxes.parquet"))
    pq.write_table(pa.Table.from_pylist([r for r in rows if r["split"] == "test"]),
                   str(tmp_te / "manifest.parquet"))
    (tmp_ds / "dataset.yaml").write_text(
        "# %s: cat detector, human labels only.\n"
        "# Only train and val are listed; the held-out test set never is.\n"
        "path: %s\ntrain: images/train\nval: images/val\nnc: 1\nnames:\n  0: cat\n"
        % (C.NAME, C.DATASET_DIR))
    T["write_s"] = round(time.time() - t1, 1)

    # ── report (recounted from what was written) ────────────────────────────
    def stats(sp):
        rs = [r for r in rows if r["split"] == sp]
        bx = [b["box_px_1280"] for b in box_rows if b["split"] == sp]
        base = tmp_te if sp == "test" else tmp_ds
        sub = "" if sp == "test" else sp
        n_img = len(os.listdir(base / "images" / sub))
        n_lab = len(os.listdir(base / "labels" / sub))
        n_lines = sum(len((base / "labels" / sub / ("%s.txt" % r["image_id"])).read_text().splitlines())
                      for r in rs)
        return {
            "frames": len(rs), "images_on_disk": n_img, "labels_on_disk": n_lab,
            "cat_frames": sum(1 for r in rs if not r["is_bg"]),
            "cats": sum(r["n_cats"] for r in rs), "label_lines": n_lines,
            "backgrounds": sum(1 for r in rs if r["is_bg"]),
            "bg_share": round(sum(1 for r in rs if r["is_bg"]) / max(1, len(rs)), 4),
            "bg_kinds": dict(Counter(
                ("dog" if json.loads(r["others"]).get("dog") else
                 "other_animal" if json.loads(r["others"]).get("other_animal") else "not_animal_only")
                for r in rs if r["is_bg"])),
            "sequences": len({r["seq"] for r in rs}),
            "creators": len({r["creator"] for r in rs}),
            "groups": len({r["group"] for r in rs}),
            "pano_share_frames": round(sum(r["is_pano"] for r in rs) / max(1, len(rs)), 4),
            "pano_share_cats": round(sum(r["n_cats"] for r in rs if r["is_pano"]) /
                                     max(1, sum(r["n_cats"] for r in rs)), 4),
            "pano_share_bg": round(sum(1 for r in rs if r["is_bg"] and r["is_pano"]) /
                                   max(1, sum(1 for r in rs if r["is_bg"])), 4),
            "cat_box_px_1280_min_q1_med_q3_max": quart(bx),
            "cat_box_share_lt16": round(sum(1 for v in bx if v < 16) / max(1, len(bx)), 4),
            "cat_box_share_lt32": round(sum(1 for v in bx if v < 32) / max(1, len(bx)), 4),
            "corrected_boxes": sum(1 for b in box_rows if b["split"] == sp and b["corrected"]),
            "frames_reserved_creators": sum(1 for r in rs if r["test_creator"]),
            "cats_reserved_creators": sum(r["n_cats"] for r in rs if r["test_creator"]),
            "bg_reserved_creators": sum(1 for r in rs if r["test_creator"] and r["is_bg"]),
            "max_bg_per_seq": max(Counter(r["seq"] for r in rs if r["is_bg"]).values() or [0]),
        }
    man_sha = C.sha256_file(tmp_ds / "manifest.parquet")
    box_sha = C.sha256_file(tmp_ds / "boxes.parquet")
    gsz = Counter(gid[i] for i in keep)
    gseq = defaultdict(set)
    for i in keep:
        gseq[gid[i]].add(frames[i]["seq"])
    largest = max(gsz, key=lambda g: gsz[g]) if gsz else None
    report = {
        "name": C.NAME, "version": C.VERSION, "created_at": C.now_iso(),
        "build_id": "%s_%s" % (C.NAME, man_sha[:12]),
        "label_source": "human labels only (labels.sqlite label_source='human')",
        "test_name": C.TEST_DIR.name,
        "manifest_sha256": man_sha, "boxes_sha256": box_sha,
        "provenance": {
            "detect_build_py_sha256_rules_copied_from": (
                C.sha256_file(C.DETECT_BUILD_SRC) if C.DETECT_BUILD_SRC.exists() else None),
            "code_sha256": {p.name: C.sha256_file(p) for p in sorted(HERE.glob("*.py"))},
            "det_gate_pool_sha256": C.sha256_file(C.DET_POOL),
        },
        "label_rule": "human labels only: labels.sqlite rows with label_source='human', "
                      "label 'cat'; box = tasks.x1..y2 or labels.crop_box when redrawn",
        "classes": ["cat"], "imgsz": C.IMGSZ, "jpeg_quality": C.JPEG_QUALITY,
        "reservation": {"path": str(C.RESERVATION.relative_to(C.REPO)), "sha256": res_sha,
                        "creators": len(test_creators), "reserved_cats": res["reserved_cats"]},
        "hidden_cats": {"path": str(C.HIDDEN_STORE.relative_to(C.REPO)), "sha256": hid_sha,
                        "raw_path": str(C.HIDDEN_RAW.relative_to(C.REPO)), "raw_sha256": raw_sha,
                        "reflagged_with_final_boxes": [str(i) for i in reflagged],
                        "weights_sha256": hid["params"]["weights_sha256"],
                        "screened": len(screened), "flagged": len(flagged),
                        "dropped_from_candidates": dict(dropped_hidden)},
        "eligibility": elig,
        "candidates": {"screened_eligible": len(cand), "after_hidden": len(cand) - sum(dropped_hidden.values()),
                       "decode_failures": dict(dec_bad), "used_for_split": len(keep)},
        "groups": {"n": len(gsz), "unions": dict(unions), "sha256_dup_pairs": sha_pairs,
                   "dhash_pairs": len(dh_pairs), "dhash64_pairs_unconfirmed": dh_raw, "capture_twin_pairs": len(tw_pairs),
                   "co_capture_pairs": len(cocap),
                   "co_capture_cross_creator_pairs": [[str(x), str(y)] for x, y in cocap],
                   "creators_linked_to_reserved": linked_out,
                   "largest_group_frames": gsz[largest] if largest else 0,
                   "largest_group_seqs": len(gseq[largest]) if largest else 0,
                   "test_closure_dropped": dict(pulled),
                   "dropped_frames": {str(i): w for i, w in sorted(dropped.items())}},
        "val_target": {"cats": round(want["cats"], 1), "bg_candidates": round(want["bg"], 1),
                       "got": dict(got)},
        "backgrounds": bg_report,
        "splits": {sp: stats(sp) for sp in SPLITS},
        "params": {"test_seed": C.TEST_SEED, "split_seed": C.SPLIT_SEED, "bg_seed": C.BG_SEED,
                   "val_frac": C.VAL_FRAC, "bg_share": C.BG_SHARE, "bg_per_seq": C.BG_PER_SEQ,
                   "twin_dhash": C.TWIN_DHASH, "dhash_confirm_256": C.DHASH_CONFIRM, "twin_seconds": C.TWIN_SECONDS,
                   "twin_metres": C.TWIN_METRES, "twin_seconds_nogeo": C.TWIN_SECONDS_NOGEO,
                   "cocap_seconds": C.COCAP_SECONDS, "cocap_metres": C.COCAP_METRES,
                   "size_tol": C.SIZE_TOL, "dup_iou": C.DUP_IOU,
                   "dup_contain": C.DUP_CONTAIN, "loose_iou": C.LOOSE_IOU,
                   "nest_contain": C.NEST_CONTAIN},
        "decode": "dog sweep path: SOF dims, IMREAD_REDUCED_COLOR_r (largest r in 8/4/2/1 with "
                  "long/r >= 1280) | IGNORE_ORIENTATION, LetterBox(scaleup=False) resize "
                  "INTER_LINEAR to 1280 long side; written unpadded as JPEG q95; images are "
                  "hard links to data/detect/catdet_cache_v1",
        "timings_s": T,
    }
    report["timings_s"]["total"] = round(time.time() - t0, 1)
    C.write_json_atomic(tmp_ds / "build_report.json", report)
    os.rename(tmp_te, C.TEST_DIR)
    os.rename(tmp_ds, C.DATASET_DIR)
    log(json.dumps({"splits": report["splits"], "groups": report["groups"],
                    "candidates": report["candidates"], "timings": T}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
