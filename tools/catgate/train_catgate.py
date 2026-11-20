#!/usr/bin/env python3
"""PRINT (never run) the training command for the cat gate (catbin_v1).

    python tools/catgate/train_catgate.py [--name catbin_v1_YYYYMMDD] [--quick-check]

The recipe is the promoted dog-bin gate's (dog repo run
dogbin_20261114_06c6b6_20261114-1130, args.yaml): yolo26x-cls.pt, imgsz 640,
epochs 500, patience 100, batch 16, optimizer auto (MuSGD lr0 0.01, momentum
0.9 at this length -- ultralytics picks MuSGD above 10,000 iterations, as it
did for dogbin_20261114), seed 0, deterministic, amp, workers 8, ultralytics
defaults otherwise. Needs ~12 GB free VRAM (11.7 GB measured at batch 16 on
the 16 GB card): check nvidia-smi first. The
classify dataset root is data/gate/catbin_v1 (train/ and val/ only; the test
set lives outside it, so ultralytics can never pick it up). Classes are the
folder names in sorted order: 0 = cat, 1 = not_cat.

Refuses unless check_catgate.py passes in FULL mode (every crop re-cut from
its source frame, every source frame re-hashed, ~10 min; --quick-check gates
on the quick mode instead and says so in the printed header), refuses a run
name that already exists under models/runs, refuses classifier weights whose
sha256 differs from cls_weights_sha256 in data/gate/catgate_local.json, and
never resumes. Like
train_catdet.py, the PRINTED command starts with `test ! -e <run dir>`
(ultralytics silently renames an existing run even with exist_ok=False) and
copies the dataset's build_report.json next to the run as
<run>.catbin_build_report.json. If the launch dies before epoch 1, delete
that file and the empty run dir (or pick a new --name): the `test ! -e` guard
refuses a retry under the same name. The weights are cls_weights in
data/gate/catgate_local.json, pinned by its cls_weights_sha256. The Comet key
is read from the env file named there by the printed shell line itself; this
script never reads or prints its value. COMET_PROJECT_NAME is set so the
absolute `project=` does not become a junk Comet project.
"""
import argparse
import datetime
import json
import shlex
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import catgate_common as G  # noqa: E402

C = G.C
COMET_PROJECT = "cat-bin"
PARAMS = dict(
    imgsz=640, epochs=500, patience=100, batch=16, optimizer="auto", seed=0, deterministic=True,
    amp=True, workers=8, pretrained=True, cache=False, resume=False, exist_ok=False,
)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", default="catbin_v1_" + datetime.date.today().strftime("%Y%m%d"))
    ap.add_argument("--quick-check", action="store_true",
                    help="gate on check_catgate --quick instead of the full check")
    a = ap.parse_args(argv)
    loc = C.local_config()
    gl = G.gate_local()
    py = loc["gpu_python"]
    weights = Path(gl["cls_weights"])
    project = C.RUNS_DIR.resolve()
    rep_copy = project / (a.name + ".catbin_build_report.json")
    if (project / a.name).exists() or rep_copy.exists():
        print("REFUSED: run %s already exists under %s; pick a new --name (no resume)." % (a.name, project))
        return 2
    if not (G.DATASET_DIR / "build_report.json").exists():
        print("REFUSED: %s is not built; run build_catgate.py first." % G.DATASET_DIR)
        return 2
    if not weights.exists():
        print("REFUSED: classifier weights %s do not exist" % weights)
        return 2
    wsha = C.sha256_file(weights)
    if wsha != gl["cls_weights_sha256"]:
        print("REFUSED: %s sha256 %s != cls_weights_sha256 %s pinned in %s"
              % (weights, wsha, gl["cls_weights_sha256"], G.GATE_LOCAL))
        return 2
    import check_catgate as K
    rc = K.main(["--quick"] if a.quick_check else [])
    if rc:
        print("REFUSED: check_catgate.py failed; fix the dataset before training.")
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
    kw = dict(data=str(G.DATASET_DIR), project=str(project), name=a.name, **PARAMS)

    def lit(v):
        return json.dumps(v) if isinstance(v, str) else repr(v)
    code = ("from ultralytics import YOLO; YOLO(%s).train(%s)"
            % (lit(str(weights)), ", ".join("%s=%s" % (k, lit(v)) for k, v in kw.items())))
    rep = json.load(open(G.DATASET_DIR / "build_report.json"))
    run_dir = project / a.name
    env_file = shlex.quote(loc["comet_env_file"])
    print()
    print("# catbin_v1 training (cat gate) -- PRINTED, NOT RUN. Paste into tmux.")
    print("# ultralytics %s, %s" % (got, py))
    print("# gated by: check_catgate.py %s (%d checks, 0 FAIL, %d skipped)"
          % ("--quick" if a.quick_check else "full mode", len(K.RESULTS),
             sum(1 for _, s, _ in K.RESULTS if s == "SKIP")))
    print("# weights: %s (sha256 %s == pinned)" % (weights, wsha))
    print("# dataset build: %s (manifest sha256 %s); train %s, val %s; classes 0=cat 1=not_cat"
          % (rep["build_id"], rep["manifest_sha256"], rep["splits_summary"]["train"],
             rep["splits_summary"]["val"]))
    print("test ! -e %s && test ! -e %s && \\" % (shlex.quote(str(run_dir)), shlex.quote(str(rep_copy))))
    print("mkdir -p %s && cp %s %s && \\" % (shlex.quote(str(project)),
          shlex.quote(str(G.DATASET_DIR / "build_report.json")), shlex.quote(str(rep_copy))))
    print("cd %s && \\" % shlex.quote(str(C.MODELS_DIR.resolve())))
    print("COMET_API_KEY=\"$(grep -m1 '^COMET_API_KEY=' %s | cut -d= -f2- | tr -d '\\\"')\" \\" % env_file)
    print("COMET_PROJECT_NAME=%s \\" % COMET_PROJECT)
    print("YOLO_CONFIG_DIR=%s \\" % shlex.quote(str(C.TRAIN_CONFIG_DIR.resolve())))
    print("%s -c %s" % (shlex.quote(py), shlex.quote(code)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
