#!/usr/bin/env python3
"""Train the production-recipe DINOv3 cat gate on one catbin build (catbin_vN).

    CAT_DATASET_VERSION=N python tools/catgate/train_catgate_dino.py [--name catgate_vN_YYYYMMDD]
        [--print] [--dry-run] [--no-gpu-check] [--skip-check]

Runs under mp14 (torch-free). The model work is tools/catgate/cv/dino_ft.py
under `dino_python` (data/gate/catgate_cv_local.json, the env with torch,
transformers and the cached DINOv3 weights), the same program and recipe that
made the production gate (models/runs/catgate_cv_v1/dino_gate/final, chosen by
the creator-grouped CV of 2026-11-20): ViT-L/16, last 4 blocks, 12 epochs,
gate-framed crops (data/gate/catbin_crops_v1, gate_store's cut, q95),
letterbox 448, eval batch 32, --save-model.

Roles come from the build itself, never from this script:
  catbin_vN train  -> train
  catbin_vN val    -> inner_val (chooses the epoch and the threshold)
  catbin_test_vN   -> test      (scored once, after the choice)
The CV final fit drew its inner val by a component rule over the whole pool;
here the build's own val split (group-disjoint from train) plays that part.

Outputs, under models/runs/<name>/ (gitignored):
  dino/                config.json, trainable.pt, parity.json (what
                       catgate_vit.load / predict_catgate_vit.py read), log.txt,
                       summary.json, oof.jsonl
  threshold.json       t = max inner-val BA (score_catgate.choose_threshold)
  metrics.json         inner-val and test metrics at t and at 0.5
  jobs.json            the crop list dino_ft trained on
and <name>.catbin_build_report.json beside the run (which build it trained on).

Prints `PROGRESS <done> <total> epochs` lines (the dashboard draws a bar from
them). Refuses an existing run name, a build that fails check_catgate.py
--quick (unless --skip-check), a missing crop, or a GPU with less than ~7.5 GB
free. The test split here is the reserved creators' crops; for v1 it was read
during model selection, so a v1 test number is secondary.
"""
import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "cv"))
import catgate_common as G  # noqa: E402
import cv_common as V  # noqa: E402

C = G.C
EPOCHS = 12                    # run_cv.DINO_DEFAULTS, the CV's dino_gate recipe
GPU_NEED_MIB = 7500            # run_cv.GPU_NEED_MIB["dino_gate"]
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
EPOCH_RE = re.compile(r"^\s*epoch\s+(\d+)/(\d+)\b")


def gpu_free_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout.split()
        return int(out[0]) if out else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def items():
    """[(item, role)] for the build, in cand_id order; every crop must exist."""
    man = V.load_manifest()
    test = V.load_test_manifest()
    role_of = {"train": V.ROLE_TRAIN, "val": V.ROLE_IV}
    out = [(V.item_of(r, G.DATASET_DIR), role_of[r["split"]])
           for r in man if r["split"] in role_of]
    out += [(V.item_of(r, G.TEST_DIR), V.ROLE_TEST) for r in test]
    out.sort(key=lambda x: (x[1], x[0]["cand_id"]))
    missing = [it["cand_id"] for it, _ in out if not os.path.exists(it["gate_crop"])]
    if missing:
        raise SystemExit("%d gate crops missing from %s (e.g. %s); rebuild catbin_v%d"
                         % (len(missing), G.CROP_CACHE, missing[:3], G.VERSION))
    return out


def metrics_of(rows, t):
    SC = V.score_module()
    y = [r["y"] for r in rows]
    p = [r["p"] for r in rows]
    dog = [r["label"] == "dog" for r in rows]
    return {"n": len(rows), "auc": SC.auc(y, p),
            "at_threshold": dict(SC.rates(y, p, dog, t), threshold=t),
            "at_0_5": dict(SC.rates(y, p, dog, 0.5), threshold=0.5)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", default="catgate_v%d_%s" % (G.VERSION, datetime.date.today().strftime("%Y%m%d")))
    ap.add_argument("--print", action="store_true", help="print the command, run nothing")
    ap.add_argument("--dry-run", action="store_true", help="write nothing; report the crop counts")
    ap.add_argument("--no-gpu-check", action="store_true")
    ap.add_argument("--skip-check", action="store_true", help="do not run check_catgate.py --quick first")
    a = ap.parse_args(argv)

    if not NAME_RE.match(a.name):
        print("REFUSED: bad run name %r" % a.name)
        return 2
    rep_path = G.DATASET_DIR / "build_report.json"
    if not rep_path.exists() or not (G.TEST_DIR / "manifest.parquet").exists():
        print("REFUSED: %s is not built (no build_report.json / test manifest)" % G.NAME)
        return 2
    run_dir = C.RUNS_DIR / a.name
    rep_copy = C.RUNS_DIR / (a.name + ".catbin_build_report.json")
    if run_dir.exists() or rep_copy.exists():
        print("REFUSED: run %s already exists under %s; pick a new --name (no resume)" % (a.name, C.RUNS_DIR))
        return 2
    dino_python = V.cv_local()["dino_python"]
    if a.print:
        print("cd %s && CAT_DATASET_VERSION=%d %s %s --name %s"
              % (C.REPO, G.VERSION, sys.executable, Path(__file__).resolve(), a.name))
        return 0

    its = items()
    counts = {}
    for it, role in its:
        k = "%s_%s" % (role, "cat" if it["y"] else "not_cat")
        counts[k] = counts.get(k, 0) + 1
    rep = json.load(open(rep_path))
    print("[gate] %s (build %s): %s" % (G.NAME, rep.get("build_id"), json.dumps(counts, sort_keys=True)), flush=True)
    if a.dry_run:
        return 0

    if not a.skip_check:
        print("[gate] check_catgate.py --quick", flush=True)
        rc = subprocess.call([sys.executable, str(HERE / "check_catgate.py"), "--quick"])
        if rc:
            print("REFUSED: check_catgate.py --quick failed (%d)" % rc)
            return 2
    if not a.no_gpu_check:
        free = gpu_free_mib()
        if free is not None and free < GPU_NEED_MIB:
            print("REFUSED: GPU has %d MiB free; the DINOv3 fine-tune needs ~%d" % (free, GPU_NEED_MIB))
            return 2

    run_dir.mkdir(parents=True)
    shutil.copyfile(rep_path, rep_copy)
    jobs = run_dir / "jobs.json"
    jitems = [{"cand_id": it["cand_id"], "role": role, "y": it["y"], "path": it["gate_crop"],
               "frame_path": it["frame_path"], "box": it["box"]} for it, role in its]
    jobs.write_text(json.dumps({"arm": "dino_gate", "fold": a.name, "framing": "gate", "items": jitems}))
    work = run_dir / "dino"
    cmd = [dino_python, str(HERE / "cv" / "dino_ft.py"), "--jobs", str(jobs), "--out", str(work),
           "--epochs", str(EPOCHS), "--save-model"]
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="4",
               MKL_NUM_THREADS="4")
    env.pop("LD_LIBRARY_PATH", None)     # another env's cuDNN otherwise wins
    print("PROGRESS 0 %d epochs" % EPOCHS, flush=True)
    print("[gate] %s" % " ".join(cmd), flush=True)
    t0 = time.time()
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        sys.stdout.write(line)
        m = EPOCH_RE.match(line)
        if m:
            print("PROGRESS %s %s epochs" % (m.group(1), m.group(2)), flush=True)
        sys.stdout.flush()
    rc = proc.wait()
    oof = work / "oof.jsonl"
    if rc or not oof.exists() or not (work / "trainable.pt").exists():
        print("[gate] dino_ft failed (rc %d); see %s" % (rc, work / "log.txt"))
        return 1

    by = {it["cand_id"]: it for it, _ in its}
    rows = []
    for r in V.read_oof(oof):
        it = by[r["cand_id"]]
        rows.append({"cand_id": r["cand_id"], "role": r["role"], "y": it["y"], "label": it["label"],
                     "creator": it["creator"], "size_band": it["size_band"], "p": float(r["p"])})
    iv = [r for r in rows if r["role"] == V.ROLE_IV]
    te = [r for r in rows if r["role"] == V.ROLE_TEST]
    t, ba, ncand = V.choose_threshold([r["y"] for r in iv], [r["p"] for r in iv])
    json.dump({"t": t, "inner_val_ba": ba, "candidates": ncand, "n_inner_val": len(iv),
               "rule": "max inner-val BA over unique inner-val p + 0.5; ties -> closest to 0.5, then smaller"},
              open(run_dir / "threshold.json", "w"), indent=1)
    summ = json.load(open(work / "summary.json"))
    metrics = {
        "run": a.name, "kind": "catgate_dino", "dataset": G.NAME, "build_id": rep.get("build_id"),
        "label_source": rep.get("label_source") or "human labels only",
        "threshold": t, "chosen_epoch": summ.get("chosen_epoch"), "epochs": EPOCHS,
        "train_wall_min": round((time.time() - t0) / 60.0, 1),
        "counts": counts,
        "inner_val": metrics_of(iv, t),
        "test": metrics_of(te, t) if te else None,
        "model_dir": str(work), "finished_at": C.now_iso(),
    }
    json.dump(metrics, open(run_dir / "metrics.json", "w"), indent=1)
    print("PROGRESS %d %d epochs" % (EPOCHS, EPOCHS), flush=True)
    print(json.dumps({k: metrics[k] for k in ("run", "threshold", "chosen_epoch", "inner_val", "test")},
                     indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
