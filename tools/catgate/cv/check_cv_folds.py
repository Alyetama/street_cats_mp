#!/usr/bin/env python3
"""Checks of the cat-gate CV folds (models/runs/catgate_cv_v1/folds.json).
Exit 1 on any FAIL.

    python tools/catgate/cv/check_cv_folds.py

Every fact is re-derived from the sources, not from make_folds' plan:
  * the pool == catbin_v1 train+val (manifest), labels re-read from
    labels.sqlite (read-only URI, human crop_label rows only);
  * folds.json reproduces from the rule (cv_common.make_folds) and its sha256
    equals the one pre-registered in tools/catgate/cv/README.md;
  * folds.json holds exactly the inner vals 0..4 and final;
  * catbin_test_v1 (spent) is outside the pool: no test crop, creator
    (manifest or ga_meta), image, sequence, crop sha256, reserved (catdet)
    creator or creator co-capture / tz / near-capture-linked to a reserved
    one in the pool;
  * the box every pool and test crop stands for in labels.sqlite (the
    catgate rule) still equals the frozen manifest box (float32), so the
    in-memory YOLO prediction and the pad050 cut (manifest boxes) and the
    cached crop files agree;
  * DISJOINTNESS of every partition the CV uses -- the 5 outer folds; per
    fold k its inner-train / inner-val / held-out fold; 'final' inner-train /
    inner-val -- with the test crops as one more part each time, on:
      creator (manifest and ga_meta), manifest group, sequence (tasks and
      ga_meta), image_id, crop sha256 (recomputed from the files), frame
      sha256, confirmed crop dHash pairs, same-creator crop dHash-64 pairs,
      confirmed frame dHash pairs (1280 copies), capture twins, co-captures,
      time-zone co-captures, near-captures (the CV's extra edge, cv_common:
      two creators <= 120 s and <= 50 m), revisits, dedup_map clusters, and a fresh
      union-find over every labelled frame with all of those edges (the
      check_catgate implementations: its tz / revisit rules, its file
      hashing, catdet_common's dHash / twins / co-captures);
  * the gate-framing crop files the DINOv3 gate arm reads
    (data/gate/catbin_crops_v1/<cand_id>.jpg) have the manifest's sha256.
"""
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv_common as V  # noqa: E402

G, C = V.G, V.C
import check_catgate as K  # noqa: E402  (tools/catgate: tz_pairs, revisit_pairs, db_rows, file_hashes)

RESULTS = []


def report(name, ok, detail):
    RESULTS.append((name, "ok" if ok else "FAIL", detail))
    print("%s %s: %s" % ("ok  " if ok else "FAIL", name, detail), flush=True)


def warn(name, detail):
    print("WARN %s: %s" % (name, detail), flush=True)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args(argv)
    RESULTS.clear()
    doc, fsha = V.read_folds()
    man = V.load_manifest()
    tman = V.load_test_manifest()
    rows = V.pool_rows(man)
    by = {r["cand_id"]: r for r in man}
    pool = {r["cand_id"]: r for r in rows}
    test = {r["cand_id"]: r for r in tman}

    # ── 1. the file and the pre-registration ────────────────────────────────
    pre = V.readme_folds_sha()
    if pre is None:
        report("folds_preregistered", False, "README.md records no folds.json sha256 (pre-registration missing)")
    else:
        report("folds_preregistered", pre == fsha, "folds.json sha256 %s == README pre-registration" % fsha[:16]
               if pre == fsha else "folds.json sha256 %s != README's %s" % (fsha[:16], pre[:16]))
    msha = C.sha256_file(G.DATASET_DIR / "manifest.parquet")
    items = doc["items"]
    fold = {c: f for c, f, _ in items}
    bad = []
    if len(fold) != len(items):
        bad.append("cand_id listed twice")
    if set(fold) != set(pool):
        bad.append("folds items != catbin_v1 train+val (%d vs %d, %d missing, %d extra)"
                   % (len(fold), len(pool), len(set(pool) - set(fold)), len(set(fold) - set(pool))))
    if set(fold.values()) != set(range(V.K_FOLDS)):
        bad.append("fold values %s" % sorted(set(fold.values())))
    if doc["pool"]["manifest_sha256"] != msha:
        bad.append("catbin_v1 manifest sha256 changed since the folds were written")
    report("pool_is_catbin_trainval", not bad, "%d crops == catbin_v1 train+val, 5 folds, manifest sha256 == "
           "folds.json's" % len(fold) if not bad else "; ".join(bad))
    core = V.make_folds(rows)
    same = core["items"] == doc["items"] and core["inner_val"] == doc["inner_val"]
    tags = set(doc.get("inner_val", {}))
    report("inner_val_keys", tags == set(V.INNER_TAGS), "folds.json inner vals == %s" % list(V.INNER_TAGS)
           if tags == set(V.INNER_TAGS) else "folds.json inner vals %s != %s" % (sorted(tags), list(V.INNER_TAGS)))
    report("folds_reproduce", same, "make_folds(pool) == folds.json items and all 6 inner splits" if same
           else "the rule no longer reproduces folds.json")
    bad = []
    for tag, ivs in doc["inner_val"].items():
        if tag == "final":
            if set(ivs) - set(pool):
                bad.append("final inner val outside the pool")
            continue
        if any(fold.get(c) == int(tag) for c in ivs) or set(ivs) - set(pool):
            bad.append("inner val %s holds crops of its own held-out fold or outside the pool" % tag)
    report("inner_val_inside_outer_train", not bad, "every inner val lies inside its outer-train part"
           if not bad else "; ".join(bad))

    # ── 2. labels from the DB ───────────────────────────────────────────────
    DB = K.db_rows(C.LABELS_DB)
    bad = []
    for c, r in list(pool.items()) + list(test.items()):
        d = DB.get(c)
        if d is None or d["source"] != "human" or d["ltt"] != "crop_label" or d["ttt"] != "crop_label":
            bad.append((c, "not a human crop_label row"))
        elif d["label"] != r["label"] or G.LABEL_CLASS.get(d["label"]) != r["class"]:
            bad.append((c, "db %s, manifest %s/%s" % (d["label"], r["label"], r["class"])))
    report("labels_human_and_current", not bad, "%d pool + %d test crops: human crop_label rows in labels.sqlite, "
           "label and class == manifest" % (len(pool), len(test)) if not bad
           else "%d problems, e.g. %s" % (len(bad), bad[:3]))

    # ── metadata for every labelled frame ──────────────────────────────────
    human = {c: d for c, d in DB.items() if d["source"] == "human" and d["ltt"] == "crop_label"
             and d["ttt"] == "crop_label"}
    frames = defaultdict(list)
    for c, d in human.items():
        frames[d["image_id"]].append(c)
    ids = sorted(frames)
    meta = C.ga_meta(ids)
    creator_of = {i: meta[i]["creator"] for i in ids if i in meta and meta[i].get("creator")}

    # ── 3. test outside the pool ───────────────────────────────────────────
    cres = json.load(open(C.RESERVATION))
    reserved = set(cres["creators"])
    capi = [(i, {"creator": meta[i]["creator"], "ts": meta[i]["ts"], "lon": meta[i]["lon"], "lat": meta[i]["lat"]})
            for i in ids if i in meta]
    co = C.co_captures(capi)
    tz = K.tz_pairs(capi)
    near = V.near_captures(capi)
    croot = C.linked_creators([(x, y) for x, y in co + tz + near if x in creator_of and y in creator_of], creator_of)
    rroots = {croot[c] for c in reserved if c in croot}
    linked = {c for c, rt in croot.items() if rt in rroots}
    pcr = {r["creator"] for r in rows} | {creator_of.get(int(r["image_id"])) for r in rows}
    tcr = ({r["creator"] for r in tman} | {creator_of.get(int(r["image_id"])) for r in tman}) - {None}
    pcr.discard(None)
    bad = []
    for name, ks in (("cand_id", set(test)), ("creator", tcr),
                     ("image_id", {r["image_id"] for r in tman}), ("seq", {r["seq"] for r in tman}),
                     ("crop_sha256", {r["crop_sha256"] for r in tman})):
        pk = {r[name] for r in rows} if name != "creator" else pcr
        x = ks & pk
        if x:
            bad.append("%d test %s in the pool" % (len(x), name))
    if pcr & reserved:
        bad.append("%d catdet-reserved creators in the pool" % len(pcr & reserved))
    if pcr & linked:
        bad.append("%d creators co-capture-linked to a reserved creator in the pool" % len(pcr & linked - reserved))
    report("test_outside_pool", not bad, "no catbin_test_v1 crop, creator, image, sequence or crop sha256 in the "
           "pool (creators from the manifest and ga_meta); no catdet-reserved creator and none co-capture/tz/"
           "near-capture-linked to one (%d reserved)" % len(reserved) if not bad else "; ".join(bad))

    # ── the frozen manifest box == the box labels.sqlite gives now ──────────
    f32 = G.struct_f32
    bad = []
    for c, r in list(pool.items()) + list(test.items()):
        d = DB[c]
        try:
            box = G.parse_box(*d["box"], d["crop_box"])[0]
        except (TypeError, ValueError):
            box = None
        if box is None or [f32(v) for v in box] != [f32(r[k]) for k in ("x1", "y1", "x2", "y2")]:
            bad.append(c)
    report("manifest_box_is_db_box", not bad, "%d pool + test crops: labels.sqlite box (catgate rule) == manifest "
           "x1..y2 (float32)" % (len(pool) + len(test)) if not bad
           else "%d boxes changed since catbin_v1 was built, e.g. %s" % (len(bad), bad[:3]))

    # ── crop hashes (every cut crop: included files + crop cache for dropped) ──
    cpath = {}
    for c, r in by.items():
        if r["split"] in ("train", "val"):
            cpath[c] = G.DATASET_DIR / r["file"]
        elif r["split"] == "test":
            cpath[c] = G.TEST_DIR / r["file"]
        elif r["crop_sha256"]:
            p = G.CROP_CACHE / ("%s.jpg" % c)
            if p.exists():
                cpath[c] = p
    keys = sorted(cpath)
    with ThreadPoolExecutor(a.workers) as ex:
        CH = dict(zip(keys, ex.map(lambda c: K.file_hashes(cpath[c]), keys)))
    bad = [c for c in list(pool) + list(test) if CH.get(c, (None,))[0] != by[c]["crop_sha256"]]
    report("crop_files_match_manifest", not bad, "%d pool+test crop files: sha256 == manifest" %
           (len(pool) + len(test)) if not bad else "%d differ, e.g. %s" % (len(bad), bad[:3]))
    gc = [c for c in list(pool) + list(test)]
    with ThreadPoolExecutor(a.workers) as ex:
        gsha = dict(zip(gc, ex.map(lambda c: C.sha256_file(G.CROP_CACHE / ("%s.jpg" % c)), gc)))
    bad = [c for c in gc if gsha[c] != by[c]["crop_sha256"]]
    report("gate_crop_cache_matches", not bad, "%d crops: data/gate/catbin_crops_v1/<cand_id>.jpg (the DINOv3 gate "
           "arm's input) sha256 == manifest" % len(gc) if not bad else "%d differ, e.g. %s" % (len(bad), bad[:3]))

    # ── edges over every labelled frame ────────────────────────────────────
    fsha = {}
    for r in man:
        if r["frame_sha256"]:
            fsha[int(r["image_id"])] = r["frame_sha256"]
    cdec = G.catdet_decoded()
    fpaths = {i: G.frame_copy_path(i, cdec) for i in ids}
    have = [i for i in ids if fpaths[i].exists()]
    with ThreadPoolExecutor(a.workers) as ex:
        fdh = dict(zip(have, ex.map(lambda i: K.frame_dhash(fpaths[i]), have)))
    fpairs = C.confirmed_dhash_pairs([(i, x, y) for i, (x, y) in fdh.items()])
    tw = C.capture_twins(capi)
    rv = K.revisit_pairs(capi)
    t = __import__("pyarrow.parquet", fromlist=["x"]).read_table(str(G.DEDUP_MAP), columns=["cand_id", "cluster"])
    by_cl = defaultdict(set)
    for cid, cl in zip(t["cand_id"].to_pylist(), t["cluster"].to_pylist()):
        if cid in human:
            by_cl[cl].add(human[cid]["image_id"])
    cframe = {c: human[c]["image_id"] for c in CH if c in human}
    citems = sorted((c, v[1], v[2]) for c, v in CH.items() if c in cframe)
    cpairs = C.confirmed_dhash_pairs(citems)
    c64 = C.dhash_pairs([(c, x) for c, x, y in citems], G.CROP_SAME_CREATOR_DHASH)
    csc = [(x, y) for x, y in c64 if creator_of.get(cframe[x]) is not None
           and creator_of.get(cframe[x]) == creator_of.get(cframe[y])]
    uf = G.UF()
    for i in ids:
        uf.find("f:%d" % i)
        uf.union("f:%d" % i, "s:%s" % DB[frames[i][0]]["seq"])
        if meta.get(i, {}).get("seq"):
            uf.union("f:%d" % i, "s:%s" % meta[i]["seq"])
    shab = defaultdict(list)
    for i, s in fsha.items():
        shab[s].append(i)
    fsame = [(v[0], j) for v in shab.values() for j in v[1:]]
    for x, y in fpairs + tw + co + tz + near + rv + fsame:
        uf.union("f:%d" % x, "f:%d" % y)
    for fs in by_cl.values():
        fs = sorted(fs)
        for j in fs[1:]:
            uf.union("f:%d" % fs[0], "f:%d" % j)
    cshab = defaultdict(list)
    for c, v in CH.items():
        if c in cframe:
            cshab[v[0]].append(c)
    csame = [(v[0], c) for v in cshab.values() for c in v[1:]]
    for x, y in cpairs + csc + csame:
        uf.union("f:%d" % cframe[x], "f:%d" % cframe[y])
    print("edges: %d frames, %d frame-dHash pairs, %d twins, %d co-captures, %d tz co-captures, %d near-captures, "
          "%d revisits, %d dedup clusters, %d confirmed crop dHash pairs, %d same-creator crop dHash-64 pairs over %d "
          "crops" % (len(ids), len(fpairs), len(tw), len(co), len(tz), len(near), len(rv), len(by_cl), len(cpairs),
                     len(csc), len(CH)), flush=True)

    # ── 4. every partition ──────────────────────────────────────────────────
    parts = {"outer": {c: "fold%d" % f for c, f in fold.items()}}
    for tag in V.INNER_TAGS:
        if tag not in doc.get("inner_val", {}):
            report("disjoint_inner_%s" % tag, False, "folds.json has no inner val %s" % tag)
            continue
        parts["inner_%s" % tag] = V.partitions(doc, tag)
    for name, P in parts.items():
        P = dict(P)
        for c in test:
            P[c] = "test"
        bad = defaultdict(int)
        ex_ = {}

        def keyed(kname, fn):
            side = defaultdict(set)
            for c, p in P.items():
                k = fn(c)
                if k is not None:
                    side[k].add(p)
            x = [k for k, v in side.items() if len(v) > 1]
            if x:
                bad[kname] += len(x)
                ex_.setdefault(kname, x[0])
        keyed("creator", lambda c: by[c]["creator"])
        keyed("ga_meta creator", lambda c: creator_of.get(int(by[c]["image_id"])))
        keyed("group", lambda c: by[c]["group"])
        keyed("tasks seq", lambda c: DB[c]["seq"])
        keyed("ga_meta seq", lambda c: (meta.get(int(by[c]["image_id"])) or {}).get("seq"))
        keyed("image_id", lambda c: by[c]["image_id"])
        keyed("crop sha256", lambda c: CH[c][0])
        keyed("frame sha256", lambda c: by[c]["frame_sha256"])
        keyed("union-find group", lambda c: uf.find("f:%d" % int(by[c]["image_id"])))
        fp = defaultdict(set)
        for c, p in P.items():
            fp[int(by[c]["image_id"])].add(p)

        def across(kname, pairs, crop=False):
            n = 0
            for x, y in pairs:
                if crop:
                    if x in P and y in P and P[x] != P[y]:
                        n += 1
                        ex_.setdefault(kname, (x, y))
                elif x in fp and y in fp and len(fp[x] | fp[y]) > 1:
                    n += 1
                    ex_.setdefault(kname, (x, y))
            if n:
                bad[kname] += n
        across("confirmed crop dHash", cpairs, crop=True)
        across("same-creator crop dHash-64", csc, crop=True)
        across("confirmed frame dHash", fpairs)
        across("capture twin", tw)
        across("co-capture", co)
        across("tz co-capture", tz)
        across("near-capture", near)
        across("revisit", rv)
        across("dedup_map", [(sorted(fs)[0], j) for fs in by_cl.values() for j in sorted(fs)[1:]])
        cnt = Counter(P.values())
        report("disjoint_%s" % name, not bad,
               "parts %s: no creator, group, sequence, image, crop/frame sha256, confirmed crop/frame dHash, "
               "same-creator crop dHash-64, twin, co-capture, tz co-capture, near-capture, revisit, dedup_map or "
               "recomputed "
               "union-find group spans two parts" % dict(sorted(cnt.items())) if not bad
               else "%s, e.g. %s" % (dict(bad), {k: ex_[k] for k in list(bad)[:3]}))

    nf = sum(1 for _, s, _ in RESULTS if s == "FAIL")
    print("%d checks: %d ok, %d FAIL, %d skipped" % (len(RESULTS), sum(1 for _, s, _ in RESULTS if s == "ok"), nf,
                                                      sum(1 for _, s, _ in RESULTS if s == "SKIP")))
    return 1 if nf else 0


if __name__ == "__main__":
    sys.exit(main())
