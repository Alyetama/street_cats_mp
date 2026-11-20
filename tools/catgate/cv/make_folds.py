#!/usr/bin/env python3
"""Write the cat-gate CV folds ONCE: models/runs/catgate_cv_v1/folds.json.

    python tools/catgate/cv/make_folds.py            # write (refuses to change an existing file)
    python tools/catgate/cv/make_folds.py --show     # print the fold table of the existing file

Pool = catbin_v1 train + val (catbin_test_v1 is never read except to assert
it is disjoint). Rule (cv_common.make_folds):
  * connected components of the bipartite creator <-> manifest-group graph
    plus creator <-> creator near-capture links (two creators' pool frames
    <= 120 s and <= 50 m apart), so no creator, no union-find group and no
    near-capture can span two folds;
  * 5 outer folds: components largest first (ties sha256(0:comp)), each to
    the fold that best balances the cat AND not_cat shares;
  * per outer fold, an inner val (~15% of the outer-train cats and not_cats)
    of whole components in sha256(0:'inner:<k>:'+comp) order, a component
    skipped if it would push a class past 1.10 x the target; the same rule
    on the whole pool gives the 'final' inner val (secondary endpoint).
The file is written once (mode 444). A rerun that derives the same items and
inner splits leaves it untouched; a different result is refused.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv_common as V  # noqa: E402

G, C = V.G, V.C

RULE = ("pool = catbin_v1 train+val; components of the bipartite creator<->group graph plus creator<->creator "
        "near-capture links (different creators' pool frames <= 120 s and <= 50 m apart); 5 outer folds, "
        "components largest first (ties sha256(0:comp)), each to the fold minimising "
        "sum_f (cat_f/T_cat-0.2)^2+(nc_f/T_nc-0.2)^2 (ties lower fold); inner val per outer fold = whole "
        "components of its outer-train in sha256(0:'inner:<k>:'+comp) order, skip a component that would "
        "push a class past 1.10x15%, take it iff it lowers (cat_iv/T_cat-.15)^2+(nc_iv/T_nc-.15)^2; 'final' = the "
        "same on the whole pool")


def table(doc, rows):
    st = V.fold_stats(rows, doc)
    lines = ["fold  crops   cat  not_cat   dog  creators  components  groups  <=64cat"]
    for f, s in st["folds"].items():
        lines.append("%4s %6d %5d %8d %5d %9d %11d %7d %8d" % (f, s["crops"], s["cat"], s["not_cat"], s["dog"],
                                                             s["creators"], s["components"], s["groups"],
                                                             s["le64_cat"]))
    lines.append("inner  train(cat)   inner_val cat/not_cat (share of part)  creators components")
    for t, s in st["inner"].items():
        lines.append("%5s %6d(%4d)   %4d / %4d (%.3f / %.3f)   %4d %4d" % (
            t, s["train"], s["train_cat"], s["inner_val_cat"], s["inner_val_not_cat"],
            s["inner_val_share_cat"], s["inner_val_share_not_cat"], s["inner_val_creators"],
            s["inner_val_components"]))
    lb = st["components"]["largest"]
    lines.append("components %d; largest %s: %d crops (%.1f%% of the pool), %d cats (%.1f%% of all cats), "
                 "%d creators, in fold %d; top sizes %s" % (
                     st["components"]["n"], lb["key"], lb["crops"], 100 * lb["share_crops"], lb["cat"],
                     100 * lb["share_cats"], lb["creators"], lb["fold"], st["components"]["top10_sizes"]))
    return "\n".join(lines), st


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args(argv)
    man = V.load_manifest()
    rows = V.pool_rows(man)
    if a.show:
        doc, sha = V.read_folds()
        txt, _ = table(doc, rows)
        print("folds.json sha256 %s" % sha)
        print(txt)
        return 0
    rep = json.load(open(G.DATASET_DIR / "build_report.json"))
    tman = V.load_test_manifest()
    test_ids = {r["cand_id"] for r in tman}
    test_creators = {r["creator"] for r in tman}
    pool_ids = {r["cand_id"] for r in rows}
    if pool_ids & test_ids or {r["creator"] for r in rows} & test_creators:
        print("REFUSED: catbin_test_v1 crops or creators in the pool")
        return 2
    core = V.make_folds(rows)
    txt, st = table(core, rows)
    doc = {"kind": "catgate_cv_folds", "version": 2, "name": V.NAME, "rule": RULE,
           "k": V.K_FOLDS, "seed": V.FOLD_SEED, "inner_frac": V.INNER_FRAC, "inner_tol": V.INNER_TOL,
           "pool": {"dataset_build_id": rep["build_id"], "manifest_sha256": C.sha256_file(G.DATASET_DIR /
                                                                                         "manifest.parquet"),
                    "splits": ["train", "val"], "n": len(rows),
                    "cat": sum(1 for r in rows if r["class"] == "cat")},
           "created_at": C.now_iso(), "stats": st, **core}
    V.OUT.mkdir(parents=True, exist_ok=True)
    if V.FOLDS.exists():
        old, sha = V.read_folds()
        if old["items"] == core["items"] and old["inner_val"] == core["inner_val"] \
                and old["pool"]["manifest_sha256"] == doc["pool"]["manifest_sha256"]:
            print("folds.json unchanged (sha256 %s)" % sha)
            print(txt)
            return 0
        print("REFUSED: %s exists and the rule now gives different folds (the pool or the code changed); "
              "folds are written once" % V.FOLDS)
        return 2
    tmp = V.FOLDS.with_name(V.FOLDS.name + ".tmp-%d" % os.getpid())
    with open(tmp, "w") as fh:
        json.dump(doc, fh, indent=0)
    os.chmod(tmp, 0o444)
    os.replace(tmp, V.FOLDS)
    _, sha = V.read_folds()
    print("wrote %s (sha256 %s)" % (V.FOLDS, sha))
    print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
