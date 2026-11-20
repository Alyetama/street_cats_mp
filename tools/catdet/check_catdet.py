#!/usr/bin/env python3
"""Pre-training checks for the cat detector dataset. Exit 1 on any FAIL.

    python tools/catdet/check_catdet.py [--quick]
        [--dataset DIR] [--test DIR] [--reservation FILE] [--hidden FILE]

Each check prints one `ok   <name>: ...` or `FAIL <name>: ...` line. Wherever
it can, a check recomputes its facts from the source rather than trusting the
build's manifest: labels from labels.sqlite (read-only), sequences / creators /
capture times from ga_meta, dHash and sha256 from the images on disk, sha256
from the source JPEGs, the expected box of every human group re-derived with
the catdet box rule, hidden cats re-derived from the screen's raw detections,
and (full mode) every copy re-decoded from its source the dog sweep's way
(redecode_check.py in the cv2 env) and compared by PSNR. --quick trusts the
manifest's source sha256, only opens image headers and skips the re-decode;
selftest_check.py uses it except for the mutations aimed at those parts.

The path options exist for selftest_check.py, which breaks each invariant in a
temporary copy and proves the matching check fails.
"""
import argparse
import json
import os
import sqlite3
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import catdet_common as C  # noqa: E402

RESULTS = []


def report(name, ok, detail):
    RESULTS.append((name, ok))
    print("%s %s: %s" % ("ok  " if ok else "FAIL", name, detail), flush=True)


def read_labels(path):
    out = []
    for ln in Path(path).read_text().splitlines():
        if ln.strip():
            out.append(ln.split())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", default=str(C.DATASET_DIR))
    ap.add_argument("--test", default=str(C.TEST_DIR))
    ap.add_argument("--reservation", default=str(C.RESERVATION))
    ap.add_argument("--hidden", default=str(C.HIDDEN_STORE))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--redecode-workers", type=int, default=12)
    a = ap.parse_args(argv)
    RESULTS.clear()
    DS, TE = Path(a.dataset), Path(a.test)
    import pyarrow.parquet as pq

    rep = json.load(open(DS / "build_report.json"))
    man = pq.read_table(str(DS / "manifest.parquet")).to_pylist()
    boxes = pq.read_table(str(DS / "boxes.parquet")).to_pylist()
    res = json.load(open(a.reservation))
    hid = json.load(open(a.hidden))

    # what is actually on disk, per split
    disk = {}
    for sp in ("train", "val", "test"):
        base = TE if sp == "test" else DS
        sub = "" if sp == "test" else sp
        imgs = {p.stem: p for p in (base / "images" / sub).glob("*") if p.is_file()}
        labs = {p.stem: p for p in (base / "labels" / sub).glob("*.txt")}
        disk[sp] = (imgs, labs)
    split_of = {}
    dup_ids = []
    for sp, (imgs, labs) in disk.items():
        for s in set(imgs) | set(labs):
            if s in split_of:
                dup_ids.append(s)
            split_of[s] = sp
    man_by = {r["image_id"]: r for r in man}
    lab_lines = {s: read_labels(disk[sp][1][s]) for s, sp in split_of.items()
                 if s in disk[sp][1]}

    # ── 1. image/label 1:1 (and no image id in two splits) ─────────────────
    bad = []
    for sp, (imgs, labs) in disk.items():
        bad += ["%s:%s" % (sp, s) for s in set(imgs) ^ set(labs)]
    bad += ["two_splits:%s" % s for s in dup_ids]
    bad += ["%s not in manifest" % s for s in split_of if s not in man_by]
    bad += ["%s manifest split %s, disk %s" % (s, man_by[s]["split"], split_of.get(s))
            for s in man_by if split_of.get(s) != man_by[s]["split"]]
    report("image_label_1to1", not bad,
           "%d images, every image has one label and one manifest row" % len(split_of)
           if not bad else "%d problems, e.g. %s" % (len(bad), bad[:5]))

    # ── 2. label format, single class ──────────────────────────────────────
    fmt_bad, cls_bad, n_lines = [], [], 0
    for s, lines in lab_lines.items():
        for ln in lines:
            n_lines += 1
            if len(ln) != 5:
                fmt_bad.append((s, ln))
                continue
            try:
                v = [float(x) for x in ln]
            except ValueError:
                fmt_bad.append((s, ln))
                continue
            if ln[0] != "0":
                cls_bad.append((s, ln[0]))
            if not all(0.0 <= x <= 1.0 for x in v[1:]) or v[3] <= 0 or v[4] <= 0:
                fmt_bad.append((s, ln))
    report("single_class_0", not cls_bad,
           "%d label lines, all class 0" % n_lines if not cls_bad
           else "%d lines with another class, e.g. %s" % (len(cls_bad), cls_bad[:3]))
    report("label_line_format", not fmt_bad,
           "every line has 5 numbers, coords in [0,1], w,h > 0" if not fmt_bad
           else "%d bad lines, e.g. %s" % (len(fmt_bad), fmt_bad[:3]))

    # ── 3. images: open, 1280 long side ────────────────────────────────────
    from PIL import Image

    def probe(item):
        s, p = item
        try:
            with Image.open(p) as im:
                if not a.quick:
                    im.load()
                w, h = im.size
            return s, (w, h), None
        except Exception as exc:  # noqa: BLE001
            return s, None, str(exc)[:80]
    items = [(s, disk[sp][0][s]) for s, sp in split_of.items() if s in disk[sp][0]]
    with ThreadPoolExecutor(16) as ex:
        sizes = list(ex.map(probe, items))
    bad = [(s, e) for s, sz, e in sizes if e] + \
          [(s, sz) for s, sz, e in sizes if sz and max(sz) != C.IMGSZ]
    report("images_1280_and_open", not bad,
           "%d images open%s, long side 1280" % (len(items), " (decoded)" if not a.quick else "")
           if not bad else "%d bad, e.g. %s" % (len(bad), bad[:3]))
    size_of = {s: sz for s, sz, e in sizes if sz}

    # ── 3b. images are the manifest's images ───────────────────────────────
    def ident(item):
        s, p = item
        try:
            with Image.open(p) as im:
                ori = im.getexif().get(0x0112)
        except Exception:  # noqa: BLE001 -- unreadable is reported by check 3
            ori = None
        return s, C.sha256_file(p), C.dhash(str(p)), ori, C.dhash256(str(p))
    with ThreadPoolExecutor(16) as ex:
        idn = {s: (h, d, o, d2) for s, h, d, o, d2 in ex.map(ident, items)}
    bad = []
    for s, (h, d, o, d2) in idn.items():
        r = man_by.get(s)
        if not r:
            continue
        if size_of.get(s) != (r["out_w"], r["out_h"]):
            bad.append((s, "size %s != manifest %s" % (size_of.get(s), (r["out_w"], r["out_h"]))))
        if h != r.get("img_sha256"):
            bad.append((s, "sha256 differs from manifest img_sha256"))
        if d is None or "%016x" % d != r["dhash"]:
            bad.append((s, "dHash differs from manifest"))
        if d2 is None or "%064x" % d2 != r.get("dhash256"):
            bad.append((s, "dHash-256 differs from manifest"))
        if o is not None:
            bad.append((s, "EXIF orientation tag %s" % o))
    report("images_match_manifest", not bad,
           "%d images: size == (out_w, out_h), sha256 == img_sha256, dHash/dHash-256 == manifest, "
           "no EXIF orientation tag" % len(idn) if not bad
           else "%d problems, e.g. %s" % (len(bad), bad[:4]))

    # ── 3c. pixels are a fresh sweep decode of the source (full mode) ──────
    if a.quick:
        report("pixels_match_sweep_decode", True, "SKIPPED in --quick mode")
    else:
        import subprocess
        import tempfile
        loc = C.local_config()
        with tempfile.TemporaryDirectory(prefix="catdet_redecode_") as td:
            jobs, out = Path(td) / "jobs.json", Path(td) / "out.jsonl"
            jobs.write_text(json.dumps({"frames": [
                [s, man_by[s]["src"], str(p)] for s, p in items if s in man_by]}))
            rc = subprocess.call([loc["cv2_python"], "-I", str(HERE / "redecode_check.py"),
                                  str(jobs), str(out), "--workers", str(a.redecode_workers)])
            rd = [json.loads(ln) for ln in out.read_text().splitlines()] if out.exists() else []
        bad = []
        if rc or len(rd) != len([1 for s, p in items if s in man_by]):
            bad.append("redecode_check rc %s, %d results" % (rc, len(rd)))
        for r in rd:
            if "error" in r:
                bad.append((r["image_id"], r["error"]))
            elif r["ref"] != r["disk"]:
                bad.append((r["image_id"], "shape %s vs fresh decode %s" % (r["disk"], r["ref"])))
            elif r["psnr"] < C.PSNR_MIN:
                bad.append((r["image_id"], "PSNR %.1f dB" % r["psnr"]))
        ps = sorted(r["psnr"] for r in rd if r.get("psnr") is not None)
        report("pixels_match_sweep_decode", not bad,
               "%d copies re-decoded from source the sweep's way: shapes equal, PSNR min %.1f / "
               "median %.1f dB (>= %.0f)" % (len(rd), ps[0], ps[len(ps) // 2], C.PSNR_MIN)
               if not bad and ps else "%d problems, e.g. %s" % (len(bad), bad[:4]))

    # ── 4. every box traces to a human row; every human cat is boxed ───────
    con = sqlite3.connect("file:%s?mode=ro" % C.LABELS_DB, uri=True)
    ids = sorted(split_of)
    human = defaultdict(list)          # image_id -> [(cand_id, label, source, box)]
    task_frame = {}
    qmarks = ",".join("?" * 500)
    for k in range(0, len(ids), 500):
        chunk = ids[k:k + 500]
        q = ("SELECT t.cand_id, t.image_id, l.label, l.label_source, t.x1, t.y1, t.x2, t.y2, "
             "l.crop_box, t.frame_path, l.labeled_at FROM tasks t JOIN labels l "
             "ON l.cand_id = t.cand_id WHERE t.image_id IN (%s)" % ",".join("?" * len(chunk)))
        for cid, iid, lab, src, x1, y1, x2, y2, cb, fp, at in con.execute(q, chunk):
            box = (x1, y1, x2, y2)
            if cb:
                d = json.loads(cb)
                box = (d["x1"], d["y1"], d["x2"], d["y2"])
            human[str(iid)].append((cid, lab, src, tuple(float(v) for v in box), bool(cb), at))
            task_frame[str(iid)] = fp
    del qmarks
    by_img_boxes = defaultdict(list)
    for b in boxes:
        by_img_boxes[b["image_id"]].append(b)
    trace_bad = []
    rules = Counter()
    worst_px = 0.0
    for s in ids:
        rows = {c: (lab, src, bx, corr) for c, lab, src, bx, corr, at in human.get(s, [])}
        bl = by_img_boxes.get(s, [])
        lines = lab_lines.get(s, [])
        r = man_by.get(s)
        if len(lines) != len(bl):
            trace_bad.append((s, "label lines %d != traced boxes %d" % (len(lines), len(bl))))
        used = Counter()
        for b in bl:
            cids = [c for c in b["cand_ids"].split(",") if c]
            if not cids:
                trace_bad.append((s, "box without a task id"))
            for c in cids:
                used[c] += 1
                if c not in rows:
                    trace_bad.append((s, "%s is not a labels row on this frame" % c))
                elif rows[c][0] != "cat" or rows[c][1] != "human":
                    trace_bad.append((s, "%s is %s/%s" % (c, rows[c][0], rows[c][1])))
        for c, (lab, src, bx, corr) in rows.items():
            if lab == "cat" and used[c] != 1:
                trace_bad.append((s, "human cat %s boxed %d times" % (c, used[c])))
        # re-derive every human cat group and its box (catdet box rule) from
        # the labels rows alone, then demand boxes.parquet AND the label lines
        # carry exactly those boxes (all four coordinates, <= 1 px)
        hrows = [{"cand_id": c, "label": lab, "box": bx, "corrected": corr, "labeled_at": at}
                 for c, lab, src, bx, corr, at in human.get(s, []) if src == "human"]
        expect = {}
        for grp in C.cluster_rows(hrows):
            if {m["label"] for m in grp} != {"cat"}:
                continue
            ebox, rule = C.box_rule(grp)
            rules[rule] += 1
            if ebox is None:
                trace_bad.append((s, "group %s has no trustworthy box (%s)" % (
                    sorted(m["cand_id"] for m in grp), rule)))
                continue
            if r:
                ebox = (max(0.0, ebox[0]), max(0.0, ebox[1]),
                        min(float(r["w0"]), ebox[2]), min(float(r["h0"]), ebox[3]))
            expect[",".join(sorted(m["cand_id"] for m in grp))] = ebox
        got = {",".join(sorted(c for c in b["cand_ids"].split(",") if c)): b for b in bl}
        if set(got) != set(expect):
            trace_bad.append((s, "box groups %s != human groups %s" % (sorted(got), sorted(expect))))
        for k, ebox in expect.items():
            b = got.get(k)
            if b is not None:
                d = max(abs(u - v) for u, v in zip((b["x1"], b["y1"], b["x2"], b["y2"]), ebox))
                if d > 1.0:
                    trace_bad.append((s, "boxes.parquet box %s is %.1f px off the rule box" % (k, d)))
        if r and len(lines) == len(expect):
            kx, ky = r["scale"], r.get("scale_y") or r["out_h"] / float(r["h0"])
            W, H = float(r["out_w"]), float(r["out_h"])
            want = []
            for e in expect.values():
                X1, Y1 = max(0.0, e[0] * kx), max(0.0, e[1] * ky)
                X2, Y2 = min(W, e[2] * kx), min(H, e[3] * ky)
                want.append((0.5 * (X1 + X2), 0.5 * (Y1 + Y2), X2 - X1, Y2 - Y1))
            have = []
            for ln in lines:
                try:
                    v = [float(x) for x in ln[1:5]]
                except ValueError:
                    v = [float("nan")] * 4
                have.append((v[0] * W, v[1] * H, v[2] * W, v[3] * H))
            left = list(range(len(want)))
            for h in have:
                ds = [(max(abs(p - q) for p, q in zip(h, want[j])), j) for j in left]
                d, j = min(ds) if ds else (float("inf"), None)
                if not d <= 1.0:
                    trace_bad.append((s, "label line %s is %.1f px off every rule box" % (
                        tuple(round(x, 1) for x in h), d)))
                else:
                    worst_px = max(worst_px, d)
                    left.remove(j)
    report("boxes_trace_to_human_rows", not trace_bad,
           "%d boxes on %d frames, each made of human 'cat' rows (task ids), every human cat "
           "on an included frame boxed exactly once; groups and all 4 coords re-derived from "
           "labels.sqlite with the box rule %s (label lines within %.3f px at 1280)"
           % (len(boxes), len(ids), dict(rules), worst_px)
           if not trace_bad else "%d problems, e.g. %s" % (len(trace_bad), trace_bad[:4]))

    # ── 5. no machine-only source ──────────────────────────────────────────
    mbad = []
    for s in ids:
        r = man_by.get(s)
        if not r:
            continue
        srcs = {src for c, lab, src, bx, corr, at in human.get(s, [])}
        if srcs - {"human"}:
            mbad.append((s, "label_source %s" % srcs))
        if r["src"] != task_frame.get(s):
            mbad.append((s, "src %s is not the task's frame" % r["src"]))
        for bad_word in ("bootstrap", "automated", "llm", "siglip"):
            if bad_word in r["src"].lower():
                mbad.append((s, "src mentions %s" % bad_word))
    total_rows = con.execute("SELECT count(*), sum(label_source='human') FROM labels").fetchone()
    con.close()
    report("no_machine_only_source", not mbad,
           "every frame is its labels task's own source frame; every contributing row "
           "label_source='human' (labels table: %d rows, %d human)" % total_rows
           if not mbad else "%d problems, e.g. %s" % (len(mbad), mbad[:4]))

    # ── independent metadata from ga_meta ──────────────────────────────────
    meta = C.ga_meta([int(s) for s in ids])
    seq_of = {s: meta[int(s)]["seq"] if int(s) in meta else None for s in ids}
    cr_of = {s: meta[int(s)]["creator"] if int(s) in meta else None for s in ids}
    trainval = [s for s in ids if split_of[s] in ("train", "val")]
    tests = [s for s in ids if split_of[s] == "test"]

    # ── 6. test creators, sequences, groups not in train/val ───────────────
    tcr = set(res["creators"])
    tseq = {seq_of[s] for s in tests} | set(res.get("sequences", []))
    tgrp = {man_by[s]["group"] for s in tests if s in man_by}
    leak = [(s, "creator") for s in trainval if cr_of[s] in tcr] + \
           [(s, "sequence") for s in trainval if seq_of[s] in tseq] + \
           [(s, "group") for s in trainval if s in man_by and man_by[s]["group"] in tgrp]
    report("test_isolated", not leak,
           "%d test frames (%d reserved creators); none of their creators, sequences or "
           "groups in train/val" % (len(tests), len(tcr))
           if not leak else "%d leaks, e.g. %s" % (len(leak), leak[:4]))

    # ── 6b. test = reserved uploaders only, none of them in train/val ──────
    test_crs = {cr_of[s] for s in tests}
    tv_crs = {cr_of[s] for s in trainval}
    linked = set(rep["groups"].get("creators_linked_to_reserved", []))
    bad = sorted(c for c in test_crs if c not in tcr)
    both = sorted(test_crs & tv_crs)
    lk = sorted(linked & ({cr_of[s] for s in ids}))
    ok = not bad and not both and not lk and None not in test_crs
    report("test_uploaders_reserved_only", ok,
           "%d test frames from %d creators, all reserved; 0 creators of a test frame in train/val; "
           "%d co-capture-linked creator(s) in no split" % (len(tests), len(test_crs), len(linked))
           if ok else "%d test creators not reserved (e.g. %s), %d test creators also in train/val "
           "(e.g. %s), linked creators present %s" % (len(bad), bad[:3], len(both), both[:3], lk[:3]))

    # ── 7. sequence-disjoint splits ────────────────────────────────────────
    seq_splits = defaultdict(set)
    for s in ids:
        seq_splits[seq_of[s]].add(split_of[s])
    nos = [s for s in ids if not seq_of[s]]
    cross = [q for q, sp in seq_splits.items() if len(sp) > 1]
    report("sequence_disjoint", not cross and not nos,
           "%d sequences, each in one split" % len(seq_splits)
           if not cross and not nos else "%d sequences in >1 split, %d frames without a "
           "sequence, e.g. %s" % (len(cross), len(nos), cross[:3]))

    # ── 8. sha256 / dHash pairs across splits ──────────────────────────────
    if a.quick:
        sha = {s: man_by[s]["sha256"] for s in ids if s in man_by}
        sha_note = "manifest sha256"
    else:
        with ThreadPoolExecutor(16) as ex:
            sha = dict(zip(ids, ex.map(lambda s: C.sha256_file(task_frame[s]), ids)))
        mism = [s for s in ids if s in man_by and man_by[s]["sha256"] != sha[s]]
        sha_note = "sha256 recomputed from %d source JPEGs (%d differ from manifest)" % (
            len(sha), len(mism))
    by_sha = defaultdict(set)
    for s, h in sha.items():
        by_sha[h].add(split_of[s])
    sha_cross = [h for h, sps in by_sha.items() if len(sps) > 1]
    def dh2(s):
        p = str(disk[split_of[s]][0][s])
        return C.dhash(p), C.dhash256(p)
    with ThreadPoolExecutor(16) as ex:
        dh = dict(zip(ids, ex.map(dh2, ids)))
    pairs = C.confirmed_dhash_pairs([(s, dh[s][0], dh[s][1]) for s in ids])
    raw_cross = sum(1 for x, y in C.dhash_pairs([(s, dh[s][0]) for s in ids])
                    if split_of[x] != split_of[y])
    dh_cross = [(x, y) for x, y in pairs if split_of[x] != split_of[y]]
    ok = not sha_cross and not dh_cross and (a.quick or not mism)
    report("no_hash_twins_across_splits", ok,
           "%s; 0 byte-identical and 0 dHash-64<=%d & dHash-256<=%d pairs across splits "
           "(%d within-split; %d unconfirmed dHash-64 pairs cross splits)"
           % (sha_note, C.TWIN_DHASH, C.DHASH_CONFIRM, len(pairs), raw_cross) if ok else
           "%d sha256 groups and %d dHash pairs cross splits%s, e.g. %s"
           % (len(sha_cross), len(dh_cross),
              "" if a.quick else ", %d manifest sha256 wrong" % len(mism), dh_cross[:3]))

    # ── 9. capture twins across splits ─────────────────────────────────────
    tw = C.capture_twins([(s, {"creator": cr_of[s], "ts": meta[int(s)]["ts"],
                               "lon": meta[int(s)]["lon"], "lat": meta[int(s)]["lat"]})
                          for s in ids if int(s) in meta])
    tw_cross = [(x, y) for x, y in tw if split_of[x] != split_of[y]]
    report("no_capture_twin_across_splits", not tw_cross,
           "%d capture-twin pairs (same creator, <=%ds and <=%dm), none across splits"
           % (len(tw), C.TWIN_SECONDS, C.TWIN_METRES) if not tw_cross
           else "%d twin pairs across splits, e.g. %s" % (len(tw_cross), tw_cross[:3]))

    co = C.co_captures([(s, {"creator": cr_of[s], "ts": meta[int(s)]["ts"],
                             "lon": meta[int(s)]["lon"], "lat": meta[int(s)]["lat"]})
                        for s in ids if int(s) in meta])
    co_cross = [(x, y) for x, y in co if split_of[x] != split_of[y]]
    report("no_co_capture_across_splits", not co_cross,
           "%d co-capture pairs (different creators, <=%ds and <=%dm), none across splits"
           % (len(co), C.COCAP_SECONDS, C.COCAP_METRES) if not co_cross
           else "%d co-capture pairs across splits, e.g. %s" % (len(co_cross), co_cross[:3]))

    # ── 10. backgrounds ────────────────────────────────────────────────────
    bad, parts = [], []
    for sp in ("train", "val", "test"):
        ss = [s for s in ids if split_of[s] == sp]
        bg = [s for s in ss if not lab_lines.get(s)]
        share = len(bg) / max(1, len(ss))
        per = Counter(seq_of[s] for s in bg)
        mx = max(per.values() or [0])
        parts.append("%s %d/%d=%.3f max/seq %d" % (sp, len(bg), len(ss), share, mx))
        if not (0.15 <= share <= 0.25):
            bad.append("%s share %.3f" % (sp, share))
        if mx > C.BG_PER_SEQ:
            bad.append("%s has %d backgrounds in one sequence" % (sp, mx))
    report("background_share_and_per_seq", not bad,
           "; ".join(parts) if not bad else "; ".join(bad))

    # ── 11. hidden-cat flags ───────────────────────────────────────────────
    flagged = set(hid.get("frames", {}))
    screened = set(hid.get("screened", []))
    fl = [s for s in ids if s in flagged]
    ns = [s for s in ids if s not in screened]
    hsha = C.sha256_file(a.hidden)
    raw_path = Path(a.hidden).with_name(C.HIDDEN_RAW.name)
    if not raw_path.exists():
        raw_path = C.HIDDEN_RAW
    rsha = C.sha256_file(raw_path) if raw_path.exists() else None
    pin_bad = []
    if hsha != rep["hidden_cats"]["sha256"]:
        pin_bad.append("flagged.json sha256 %s != build_report %s"
                       % (hsha[:12], rep["hidden_cats"]["sha256"][:12]))
    if rsha != rep["hidden_cats"].get("raw_sha256"):
        pin_bad.append("screen_raw.jsonl sha256 differs from build_report")
    # re-derive: any raw COCO cat detection with IoU < 0.3 to every box of the frame
    rehid = []
    if rsha:
        want_ids = set(ids)
        bx_of = defaultdict(list)
        for b in boxes:
            bx_of[b["image_id"]].append((b["x1"], b["y1"], b["x2"], b["y2"]))
        seen = set()
        with open(raw_path) as fh:
            for ln in fh:
                rr = json.loads(ln)
                if rr["image_id"] not in want_ids:
                    continue
                seen.add(rr["image_id"])
                if any(d[4] >= C.HIDDEN_CONF and
                       all(C.iou(d[:4], c) < C.HIDDEN_IOU for c in bx_of.get(rr["image_id"], []))
                       for d in rr.get("dets", [])):
                    rehid.append(rr["image_id"])
        ns += [s for s in ids if s not in seen and s not in ns]
    ok = not fl and not ns and not pin_bad and not rehid and hid.get("tier") == "unverified"
    report("no_hidden_cat_frame", ok,
           "%d frames, all screened, none of the %d flagged; store sha256 pinned (flagged.json, "
           "screen_raw.jsonl); 0 frames hidden against the final boxes" % (len(ids), len(flagged))
           if ok else "%d flagged, %d unscreened, %d re-derived hidden frames included (e.g. %s); %s"
           % (len(fl), len(ns), len(rehid), (fl + ns + rehid)[:3], "; ".join(pin_bad)))

    # ── 12. counts equal build_report ──────────────────────────────────────
    bad = []
    for sp in ("train", "val", "test"):
        ss = [s for s in ids if split_of[s] == sp]
        got = {"frames": len(ss), "images_on_disk": len(disk[sp][0]),
               "labels_on_disk": len(disk[sp][1]),
               "cats": sum(len(lab_lines.get(s, [])) for s in ss),
               "label_lines": sum(len(lab_lines.get(s, [])) for s in ss),
               "backgrounds": sum(1 for s in ss if not lab_lines.get(s)),
               "cat_frames": sum(1 for s in ss if lab_lines.get(s)),
               "sequences": len({seq_of[s] for s in ss}),
               "creators": len({cr_of[s] for s in ss})}
        want = rep["splits"][sp]
        for k, v in got.items():
            if want.get(k) != v:
                bad.append("%s.%s report %s disk %s" % (sp, k, want.get(k), v))
    for key, fn in (("manifest_sha256", "manifest.parquet"), ("boxes_sha256", "boxes.parquet")):
        if rep.get(key) != C.sha256_file(DS / fn):
            bad.append("%s sha256 differs from build_report.%s" % (fn, key))
    nb = sum(1 for b in boxes)
    if nb != sum(rep["splits"][sp]["cats"] for sp in ("train", "val", "test")):
        bad.append("boxes.parquet %d rows vs report cats" % nb)
    report("counts_equal_build_report", not bad,
           "frames/images/labels/cats/backgrounds/sequences/creators per split match"
           if not bad else "; ".join(bad[:6]))

    # ── 13. dataset.yaml ───────────────────────────────────────────────────
    ytxt = (DS / "dataset.yaml").read_text()
    kv = {}
    for ln in ytxt.splitlines():
        ln = ln.split("#", 1)[0].rstrip()
        if ln and not ln.startswith(" ") and ":" in ln:
            k, v = ln.split(":", 1)
            kv[k.strip()] = v.strip()
    names = [ln.strip() for ln in ytxt.splitlines() if ln.startswith("  ")]
    ok = (set(kv) == {"path", "train", "val", "nc", "names"} and kv["train"] == "images/train"
          and kv["val"] == "images/val" and kv["nc"] == "1" and names == ["0: cat"]
          and Path(kv["path"]).resolve() == DS.resolve())
    report("dataset_yaml_train_val_only", ok,
           "path=%s train=images/train val=images/val nc=1 names=[cat]" % kv.get("path")
           if ok else "unexpected yaml: %r" % kv)
    yl = ytxt.lower()
    ok = ("test" not in kv and TE.name.lower() not in yl and str(TE).lower() not in yl)
    report("test_dir_not_in_yaml", ok,
           "no test key, %s never referenced" % TE.name if ok else "yaml references the test set")

    # ── 14. reservation older than the dataset and unchanged ───────────────
    rsha = C.sha256_file(a.reservation)
    rmt = os.path.getmtime(a.reservation)
    dmt = min([os.path.getmtime(DS / "build_report.json")] +
              [os.path.getmtime(p) for sp in disk for p in disk[sp][1].values()])
    ok = rsha == rep["reservation"]["sha256"] and rmt < dmt and \
        rsha == hid.get("reservation_sha256")
    report("reservation_older_and_unchanged", ok,
           "sha256 %s == build_report == hidden store; reservation %.0f s older than the "
           "oldest dataset file" % (rsha[:16], dmt - rmt) if ok else
           "sha256 %s vs report %s, mtime reservation %.0f dataset %.0f"
           % (rsha[:16], rep["reservation"]["sha256"][:16], rmt, dmt))

    n_fail = sum(1 for _, o in RESULTS if not o)
    print("%d checks, %d FAIL" % (len(RESULTS), n_fail))
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
