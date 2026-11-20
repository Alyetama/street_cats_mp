#!/usr/bin/env python3
"""Score a trained cat gate by the PRE-REGISTERED protocol (README.md).

    python tools/catgate/score_catgate.py --run catbin_v1_YYYYMMDD --split val
    python tools/catgate/score_catgate.py --run catbin_v1_YYYYMMDD --split test   # ONCE
    python tools/catgate/score_catgate.py --weights W.pt --split val --smoke 64 --out DIR  # code smoke test

Order: val first (it fixes the threshold), then test, once. Weights are
<run>/weights/best.pt (ultralytics keeps the epoch with the best val top-1,
as the dog-bin gate was promoted). Outputs go to models/runs/<run>.val_eval/
and models/runs/<run>.test_eval/; the test step refuses if <run>.test_eval
exists (the one-shot guard) or if <run>.val_eval has no threshold, and the
val step refuses once a test_eval exists. Both refuse unless
check_catgate.py --quick passes.

p(cat) = probs[0] of YOLO(best.pt).predict(imgsz = the checkpoint's train
imgsz = 640, batch 32) -- Resize(short side 640) + CenterCrop(640) +
ToTensor + Normalize, the chain gate_store.classify_spec accepts
(predict_catgate.py, gpu_python env). Two inputs per crop:
  p_mem  (PRIMARY)   the crop re-cut in memory from the source frame by
                     gate_store's decode + cut_crops, never JPEG-encoded --
                     what production hands the model;
  p_file (secondary) the dataset's JPEG q95 file, what ultralytics val reads.

Fixed choices (pre-registered):
  * a crop is called cat iff p >= t;
  * t_val = the candidate maximising val balanced accuracy, candidates = the
    sorted unique val p_mem values plus 0.5, ties broken toward the candidate
    closest to 0.5 and then the smaller one; t = 0.5 is reported too;
  * metrics: balanced accuracy, cat recall, not_cat rejection (specificity),
    dog rejection (not_cat crops labelled dog), ROC AUC (Mann-Whitney, ties
    half);
  * 95% CIs: creator-clustered percentile bootstrap (2.5 / 97.5), 2,000 draws,
    numpy default_rng(0), creators resampled with replacement, thresholds held
    fixed inside every draw, draws missing a class skipped and counted;
  * breakdowns: size band (crop short side, dog SIZE_BANDS), aspect band
    (long/short <= 4/3, 4/3-2, > 2), source_pool (tasks.source_pool from
    labels.sqlite -- selection metadata, never a label), continent (iso3 ->
    continent from data/meta/pts_country.parquet), and on test the
    catdet-matched subset (crops on catdet test frames whose box a catdet_v1
    last.pt detection at conf >= 0.25 overlaps at IoU >= 0.5, from the saved
    catdet test predictions); a band's balanced accuracy / AUC is reported
    only with >= 30 cats AND >= 30 not_cats, a one-class rate only with >= 30
    of that class;
  * primary endpoint: test balanced accuracy at t_val on p_mem, with CI;
    named secondary endpoints: test dog rejection at t_val, test cat recall
    at t_val in the <=64 px band; reference baseline: no gate (every
    detection passes: cat recall 1, rejection 0, balanced accuracy 0.5).
"""
import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import catgate_common as G  # noqa: E402

C = G.C
N_BOOT = 2000
BOOT_SEED = 0
MIN_BAND = 30
CATDET_CONF = 0.25
CATDET_IOU = 0.5
ASPECT_BANDS = ((None, 4 / 3, "<=4/3"), (4 / 3, 2.0, "4/3-2"), (2.0, None, ">2"))


def aspect_band(w, h):
    r = max(w, h) / max(1, min(w, h))
    for lo, hi, name in ASPECT_BANDS:
        if (lo is None or r > lo) and (hi is None or r <= hi):
            return name
    return ASPECT_BANDS[-1][2]


def auc(y, p):
    import numpy as np
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return None
    allp = np.concatenate([pos, neg])
    order = np.argsort(allp, kind="mergesort")
    srt = allp[order]
    r = np.empty(len(allp), dtype=float)
    # average ranks over ties (Mann-Whitney U, ties count one half)
    uniq, first, counts = np.unique(srt, return_index=True, return_counts=True)
    avg = first + (counts + 1) / 2.0
    r[order] = np.repeat(avg, counts)
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def rates(y, p, dog, t):
    import numpy as np
    y, p, dog = np.asarray(y), np.asarray(p, dtype=float), np.asarray(dog)
    call = p >= t
    npos, nneg, ndog = int((y == 1).sum()), int((y == 0).sum()), int(dog.sum())
    out = {"n_cat": npos, "n_not_cat": nneg, "n_dog": ndog}
    out["cat_recall"] = float(call[y == 1].mean()) if npos else None
    out["not_cat_rejection"] = float((~call[y == 0]).mean()) if nneg else None
    out["dog_rejection"] = float((~call[dog]).mean()) if ndog else None
    out["balanced_accuracy"] = (None if out["cat_recall"] is None or out["not_cat_rejection"] is None
                                else (out["cat_recall"] + out["not_cat_rejection"]) / 2)
    return out


def choose_threshold(y, p):
    import numpy as np
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    cands = sorted(set(p.tolist()) | {0.5})
    best = None
    for t in cands:
        ba = rates(y, p, np.zeros_like(y, dtype=bool), t)["balanced_accuracy"]
        key = (-ba, abs(t - 0.5), t)
        if best is None or key < best[0]:
            best = (key, t, ba)
    return best[1], best[2], len(cands)


def summarise(rows, key, thr, boot=True):
    """Point metrics at each threshold + creator-clustered bootstrap CIs."""
    import numpy as np
    y = np.array([r["y"] for r in rows])
    p = np.array([r[key] for r in rows], dtype=float)
    dog = np.array([r["label"] == "dog" for r in rows])
    out = {"n": len(rows), "auc": auc(y, p)}
    for name, t in thr.items():
        out[name] = dict(rates(y, p, dog, t), threshold=t)
    if not boot or not len(rows):
        return out
    cr = defaultdict(list)
    for i, r in enumerate(rows):
        cr[r["creator"]].append(i)
    groups = [np.array(v) for _, v in sorted(cr.items(), key=lambda kv: str(kv[0]))]
    rng = np.random.default_rng(BOOT_SEED)
    draws = defaultdict(list)
    skipped = 0
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[k] for k in pick])
        yy, pp, dd = y[idx], p[idx], dog[idx]
        if (yy == 1).sum() == 0 or (yy == 0).sum() == 0:
            skipped += 1
            continue
        a = auc(yy, pp)
        draws["auc"].append(a)
        for name, t in thr.items():
            rr = rates(yy, pp, dd, t)
            for m in ("balanced_accuracy", "cat_recall", "not_cat_rejection", "dog_rejection"):
                if rr[m] is not None:
                    draws["%s.%s" % (name, m)].append(rr[m])
    ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in draws.items() if v}
    out["ci95"] = ci
    out["bootstrap"] = {"draws": N_BOOT, "skipped_missing_class": skipped, "seed": BOOT_SEED,
                        "unit": "creator", "kind": "percentile"}
    return out


def gated(res, rows):
    """Blank what a band is too small to say (pre-registered minimums)."""
    ncat = sum(r["y"] for r in rows)
    nnc = len(rows) - ncat
    ndog = sum(r["label"] == "dog" for r in rows)
    for k, v in list(res.items()):
        if isinstance(v, dict) and "threshold" in v:
            if ncat < MIN_BAND or nnc < MIN_BAND:
                v["balanced_accuracy"] = None
            if ncat < MIN_BAND:
                v["cat_recall"] = None
            if nnc < MIN_BAND:
                v["not_cat_rejection"] = None
            if ndog < MIN_BAND:
                v["dog_rejection"] = None
    if ncat < MIN_BAND or nnc < MIN_BAND:
        res["auc"] = None
    if "ci95" in res:
        res["ci95"] = {k: v for k, v in res["ci95"].items()
                       if not (k == "auc" and res["auc"] is None)
                       and not any(k.endswith(m) and (ncat < MIN_BAND if m == "cat_recall" else
                                                      nnc < MIN_BAND if m == "not_cat_rejection" else
                                                      ndog < MIN_BAND if m == "dog_rejection" else
                                                      (ncat < MIN_BAND or nnc < MIN_BAND))
                                   for m in ("balanced_accuracy", "cat_recall", "not_cat_rejection",
                                             "dog_rejection"))}
    return res


def continents():
    import pyarrow.parquet as pq
    t = pq.read_table(str(C.DATA / "meta" / "pts_country.parquet"), columns=["iso3", "continent", "n"]).to_pylist()
    w = defaultdict(Counter)
    for r in t:
        if r["iso3"] and r["continent"]:
            w[r["iso3"]][r["continent"]] += r["n"] or 1
    return {k: v.most_common(1)[0][0] for k, v in w.items()}


def catdet_matched(rows, pred_path):
    """cand_ids on catdet test frames whose (DB) box a catdet detection at
    conf >= CATDET_CONF overlaps at IoU >= CATDET_IOU (detections scaled from
    the 1280 copy to source pixels)."""
    dets = {}
    with open(pred_path) as fh:
        for ln in fh:
            d = json.loads(ln)
            dets[str(d["image_id"])] = d
    out = set()
    for r in rows:
        d = dets.get(r["image_id"])
        if d is None:
            continue
        sx, sy = r["frame_w"] / d["w"], r["frame_h"] / d["h"]
        for x1, y1, x2, y2, cf in d["dets"]:
            if cf >= CATDET_CONF and C.iou((x1 * sx, y1 * sy, x2 * sx, y2 * sy), r["box"]) >= CATDET_IOU:
                out.add(r["cand_id"])
                break
    return out, len(dets)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", help="run name under models/runs")
    ap.add_argument("--weights", help="override <run>/weights/best.pt (smoke tests)")
    ap.add_argument("--split", choices=("val", "test"), required=True)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--catdet-pred", default=None,
                    help="catdet_v1 last.pt test predictions (default: the newest "
                         "models/runs/catdet_v1_*.test_eval/pred/last_test.jsonl; last.pt is "
                         "catdet's pre-registered checkpoint)")
    ap.add_argument("--smoke", type=int, default=0, help="score only N seeded val crops, names/imgsz not "
                                                         "enforced, output to --out (code smoke test)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.smoke:
        if a.split != "val" or not a.out or not a.weights:
            print("REFUSED: --smoke needs --split val, --weights and --out (test is never smoke-scored)")
            return 2
        out_dir = Path(a.out)
        run = None
    else:
        if not a.run:
            print("REFUSED: --run is required")
            return 2
        run = C.RUNS_DIR.resolve() / a.run
        out_dir = C.RUNS_DIR.resolve() / ("%s.%s_eval" % (a.run, a.split))
        val_dir = C.RUNS_DIR.resolve() / ("%s.val_eval" % a.run)
        test_dir = C.RUNS_DIR.resolve() / ("%s.test_eval" % a.run)
        if test_dir.exists():
            print("REFUSED: %s exists -- test has been scored; nothing is re-scored after that" % test_dir)
            return 2
        if a.split == "test" and not (val_dir / "threshold.json").exists():
            print("REFUSED: score val first (no %s)" % (val_dir / "threshold.json"))
            return 2
    weights = Path(a.weights) if a.weights else run / "weights" / "best.pt"
    if not weights.exists():
        print("REFUSED: no weights %s" % weights)
        return 2
    import check_catgate as K
    if K.main(["--quick"]):
        print("REFUSED: check_catgate.py --quick fails")
        return 2
    import pyarrow.parquet as pq
    src = G.TEST_DIR if a.split == "test" else G.DATASET_DIR
    man = [r for r in pq.read_table(str(src / "manifest.parquet")).to_pylist() if r["split"] == a.split]
    if a.smoke:
        man = sorted(man, key=lambda r: G.hkey(0, "smoke:" + r["cand_id"]))[:a.smoke]
    con = sqlite3.connect("file:%s?mode=ro" % C.LABELS_DB, uri=True)
    db = {c: (cb, x1, y1, x2, y2, pool) for c, cb, x1, y1, x2, y2, pool in con.execute(
        "SELECT l.cand_id, l.crop_box, t.x1, t.y1, t.x2, t.y2, t.source_pool FROM labels l "
        "JOIN tasks t ON t.cand_id = l.cand_id")}
    con.close()
    cont = continents()
    rows = []
    for r in man:
        cb, x1, y1, x2, y2, pool = db[r["cand_id"]]
        box = G.parse_box(x1, y1, x2, y2, cb)[0]
        base = G.TEST_DIR if a.split == "test" else G.DATASET_DIR
        rows.append({"cand_id": r["cand_id"], "image_id": r["image_id"], "y": int(r["class"] == "cat"),
                     "label": r["label"], "creator": r["creator"], "box": box, "frame_path": r["frame_path"],
                     "file": str(base / r["file"]), "frame_w": r["frame_w"], "frame_h": r["frame_h"],
                     "size_band": r["size_band"], "aspect_band": aspect_band(r["crop_w"], r["crop_h"]),
                     "source_pool": pool, "continent": cont.get(r["iso3"], "unknown"),
                     "catdet_split": r["catdet_split"]})
    fr = defaultdict(list)
    for r in rows:
        fr[r["frame_path"]].append([r["cand_id"]] + list(r["box"]) + [r["file"]])
    t0 = time.time()
    loc = C.local_config()
    with tempfile.TemporaryDirectory(prefix=".catgate_score_", dir=str(G.GATE)) as td:
        jobs, outp = Path(td) / "jobs.json", Path(td) / "out.jsonl"
        jobs.write_text(json.dumps({"frames": sorted([fp, v] for fp, v in fr.items())}))
        cmd = [loc["gpu_python"], "-I", str(HERE / "predict_catgate.py"), str(weights), str(jobs), str(outp),
               "--device", str(a.device), "--workers", str(a.workers)] + (["--smoke"] if a.smoke else [])
        rc = subprocess.call(cmd)
        if rc or not outp.exists():
            print("FAILED: predict_catgate.py rc %d" % rc)
            return 1
        lines = [json.loads(ln) for ln in outp.read_text().splitlines()]
    model, preds = lines[0]["model"], {x["cand_id"]: x for x in lines[1:]}
    bad = [c for c, x in preds.items() if x["error"] or x["p_mem"] is None or x["p_file"] is None]
    if bad:
        print("FAILED: %d crops without both predictions, e.g. %s" % (len(bad), bad[:3]))
        return 1
    for r in rows:
        r["p_mem"], r["p_file"] = preds[r["cand_id"]]["p_mem"], preds[r["cand_id"]]["p_file"]
        r["recut_equal_file"] = preds[r["cand_id"]]["recut_equal_file"]
    res = {"split": a.split, "weights": str(weights), "weights_sha256": C.sha256_file(weights), "model": model,
           "dataset_build_id": json.load(open(G.DATASET_DIR / "build_report.json"))["build_id"],
           "n": len(rows), "recut_equal_file": sum(bool(r["recut_equal_file"]) for r in rows),
           "predict_s": round(time.time() - t0, 1), "created_at": C.now_iso(),
           "protocol": {"call": "cat iff p >= t", "primary_input": "p_mem", "n_boot": N_BOOT,
                        "boot_seed": BOOT_SEED, "min_band": MIN_BAND}}
    if a.split == "val":
        t_val, ba, ncand = choose_threshold([r["y"] for r in rows], [r["p_mem"] for r in rows])
        res["threshold"] = {"t_val": t_val, "val_balanced_accuracy": ba, "candidates": ncand,
                            "rule": "max val BA on p_mem over unique val p_mem + 0.5; ties -> closest to "
                                    "0.5, then smaller"}
    else:
        res["threshold"] = json.load(open(val_dir / "threshold.json"))
        t_val = res["threshold"]["t_val"]
    thr = {"t0.5": 0.5, "t_val": t_val}
    res["overall"] = {k: summarise(rows, k, thr) for k in ("p_mem", "p_file")}
    flips = sum((r["p_mem"] >= t) != (r["p_file"] >= t) for r in rows for t in (0.5,))
    res["mem_vs_file"] = {"flips_at_0.5": flips,
                          "mean_abs_dp": sum(abs(r["p_mem"] - r["p_file"]) for r in rows) / max(1, len(rows))}
    bands = {}
    for field in ("size_band", "aspect_band", "source_pool", "continent"):
        bands[field] = {}
        for v in sorted({str(r[field]) for r in rows}):
            sub = [r for r in rows if str(r[field]) == v]
            bands[field][v] = gated(summarise(sub, "p_mem", thr), sub)
    if a.split == "test":
        cp = a.catdet_pred
        if not cp:
            cands = sorted(C.RUNS_DIR.glob("catdet_v1_*.test_eval/pred/last_test.jsonl"))
            cp = str(cands[-1]) if cands else None
        if cp:
            on = [r for r in rows if r["catdet_split"] == "test"]
            hit, nfr = catdet_matched(on, cp)
            sub = [r for r in on if r["cand_id"] in hit]
            bands["catdet_matched"] = {"pred_file": cp, "frames_with_pred": nfr, "crops_on_catdet_test": len(on),
                                       "matched": len(sub), "metrics": gated(summarise(sub, "p_mem", thr), sub)}
        else:
            bands["catdet_matched"] = {"skipped": "no catdet test predictions found"}
    res["breakdowns"] = bands
    o = res["overall"]["p_mem"]
    le64 = bands["size_band"].get("<=64", {}).get("t_val", {})
    res["endpoints"] = {
        "primary_balanced_accuracy_t_val": [o["t_val"]["balanced_accuracy"], o.get("ci95", {}).get(
            "t_val.balanced_accuracy")],
        "secondary_dog_rejection_t_val": [o["t_val"]["dog_rejection"], o.get("ci95", {}).get("t_val.dog_rejection")],
        "secondary_cat_recall_t_val_le64": [le64.get("cat_recall"), bands["size_band"].get("<=64", {}).get(
            "ci95", {}).get("t_val.cat_recall")],
        "baseline_no_gate": {"cat_recall": 1.0, "not_cat_rejection": 0.0, "balanced_accuracy": 0.5}}
    tmp = out_dir.with_name(out_dir.name + ".tmp-%d" % os.getpid())
    tmp.mkdir(parents=True)
    with open(tmp / "metrics.json", "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    with open(tmp / "predictions.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps({k: r[k] for k in ("cand_id", "y", "label", "creator", "p_mem", "p_file",
                                                   "recut_equal_file", "size_band", "aspect_band",
                                                   "source_pool", "continent")}) + "\n")
    if a.split == "val":
        with open(tmp / "threshold.json", "w") as fh:
            json.dump(res["threshold"], fh, indent=1)
    if a.split == "test" and out_dir.exists():
        shutil.rmtree(tmp)
        print("REFUSED: %s appeared while scoring" % out_dir)
        return 2
    if out_dir.exists():
        shutil.rmtree(out_dir)
    os.rename(tmp, out_dir)
    print(json.dumps({"out": str(out_dir), "n": len(rows), "threshold": res["threshold"],
                      "endpoints": res["endpoints"], "mem_vs_file": res["mem_vs_file"],
                      "recut_equal_file": res["recut_equal_file"]}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
