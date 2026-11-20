#!/usr/bin/env python3
"""PRINT (never run) the training command for catdet_v1.

    python tools/catdet/train_catdet.py [--name catdet_v1_YYYYMMDD]

The recipe is the dog detector's (yolo26x from COCO, 1280, batch 2, SGD
0.01/0.01, warmup 3, mosaic 1.0 closed for the last 10 epochs, single class,
letterboxed whole frames), with the one fix the dog 0923 run needed: epochs
and patience are both 120, so the full linear LR schedule and close_mosaic are
reached (0923 set 500 epochs, stopped at 261 and never annealed).

Refuses a run name that already exists under models/runs and never resumes
(resume=False, exist_ok=False). Because ultralytics silently increments an
existing name even with exist_ok=False, the PRINTED command itself starts with
`test ! -e <run dir>` so a re-paste of it refuses too. Before training starts
it copies the dataset's build_report.json next to the run as
<run>.catdet_build_report.json (the dataset dir is rebuilt in place by
--replace; that copy and its build_id say which build a run trained on). The Comet key is read from the env file named
in data/detect/catdet_local.json by the printed shell line itself; this script
never reads or prints its value. COMET_PROJECT_NAME is set in the environment
so the absolute `project=` does not become a junk Comet project.
"""
import argparse
import datetime
import json
import shlex
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import catdet_common as C  # noqa: E402

PARAMS = dict(
    imgsz=1280, batch=2, epochs=120, patience=120, optimizer="SGD", lr0=0.01, lrf=0.01,
    cos_lr=False, warmup_epochs=3, close_mosaic=10, mosaic=1.0, single_cls=True,
    rect=False, cache=False, workers=8, seed=0, deterministic=True, amp=True,
    resume=False, exist_ok=False,
)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", default="catdet_v1_" + datetime.date.today().strftime("%Y%m%d"))
    a = ap.parse_args(argv)
    loc = C.local_config()
    py = loc["gpu_python"]
    weights = loc["coco_weights"]
    data = C.DATASET_DIR / "dataset.yaml"
    project = C.RUNS_DIR.resolve()
    if (project / a.name).exists() or (project / (a.name + ".catdet_build_report.json")).exists():
        print("REFUSED: run %s already exists under %s; pick a new --name (no resume)."
              % (a.name, project))
        return 2
    if not data.exists():
        print("REFUSED: %s does not exist; build the dataset first." % data)
        return 2
    want = loc.get("ultralytics_version", "8.4.115")
    got = subprocess.run([py, "-c", "import importlib.metadata as m; print(m.version('ultralytics'))"],
                         capture_output=True, text=True).stdout.strip()
    if got != want:
        print("REFUSED: %s has ultralytics %s, the recipe needs %s" % (py, got, want))
        return 2
    keys = [ln.split("=", 1)[0] for ln in open(loc["comet_env_file"]) if "=" in ln]
    if "COMET_API_KEY" not in keys:
        print("WARNING: no COMET_API_KEY in %s; the run would not log to Comet" % loc["comet_env_file"])
    kw = dict(data=str(data), project=str(project), name=a.name, **PARAMS)
    def lit(v):          # double-quoted literals, so the shell line stays readable
        return json.dumps(v) if isinstance(v, str) else repr(v)
    code = ("from ultralytics import YOLO; "
            "YOLO(%s).train(%s)" % (lit(weights), ", ".join("%s=%s" % (k, lit(v))
                                                           for k, v in kw.items())))
    env_file = shlex.quote(loc["comet_env_file"])
    rep = json.load(open(C.DATASET_DIR / "build_report.json"))
    run_dir = project / a.name
    rep_copy = project / (a.name + ".catdet_build_report.json")
    print("# catdet_v1 training -- PRINTED, NOT RUN. ultralytics %s, %s" % (got, py))
    print("# weights: %s (COCO yolo26x, sha256 %s)" % (weights, loc.get("coco_weights_sha256", "?")))
    print("# dataset build: %s (manifest sha256 %s)" % (rep.get("build_id"), rep.get("manifest_sha256")))
    print("test ! -e %s && test ! -e %s && \\" % (shlex.quote(str(run_dir)), shlex.quote(str(rep_copy))))
    print("mkdir -p %s && cp %s %s && \\" % (shlex.quote(str(project)),
          shlex.quote(str(C.DATASET_DIR / "build_report.json")), shlex.quote(str(rep_copy))))
    print("cd %s && \\" % shlex.quote(str(C.MODELS_DIR.resolve())))
    print("COMET_API_KEY=\"$(grep -m1 '^COMET_API_KEY=' %s | cut -d= -f2- | tr -d '\\\"')\" \\"
          % env_file)
    print("COMET_PROJECT_NAME=catdetection \\")
    print("YOLO_CONFIG_DIR=%s \\" % shlex.quote(str(C.TRAIN_CONFIG_DIR.resolve())))
    print("%s -c %s" % (shlex.quote(py), shlex.quote(code)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
