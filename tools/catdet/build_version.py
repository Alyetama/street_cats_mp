#!/usr/bin/env python3
"""Build the next cat dataset version, detector and gate, from the labels as they are now.

    python tools/catdet/build_version.py [--version N] [--plan-only]

Runs under mp14 (the dashboard starts it as a job; it is also fine by hand).
Steps, each a separate program with CAT_DATASET_VERSION=N in its environment:

  1. tools/catdet/hidden_cats.py       hidden-cat screen; reuses every earlier
                                       screen's detections, GPU only for new frames
  2. tools/catdet/build_catdet.py      data/detect/catdet_vN + catdet_test_vN
  3. tools/catdet/check_catdet.py      the 20 pre-training checks (full mode)
  4. tools/catgate/build_catgate.py    data/gate/catbin_vN + catbin_test_vN
  5. tools/catgate/check_catgate.py    the gate checks (--quick)

N defaults to one past the highest catdet_v*/catbin_v* already on disk, and the
runner refuses a version whose directories exist: an earlier version, and the
runs trained on it, are never rebuilt underneath. Every version keeps the v1
test reservation (data/detect/catdet_test_v1.json): the same reserved creators
are the test set, and their newly labelled frames join it.

The outcome is recorded in data/detect/catdet_vN.pipeline.json (each step's exit
code and time); a build whose checks failed is still on disk and says so there.
Prints `PROGRESS <done> <total> steps` for the dashboard's bar.
"""
import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import catdet_common as C  # noqa: E402  (paths only; its VERSION is not used here)

GATE = C.DATA / "gate"
VER_RE = re.compile(r"^(?:catdet|catbin)(?:_test)?_v(\d+)$")


def versions_on_disk():
    out = set()
    for base in (C.DETECT, GATE):
        try:
            for p in base.iterdir():
                name = p.name.lstrip(".").split(".building", 1)[0]
                m = VER_RE.match(name)
                if m and p.is_dir():
                    out.add(int(m.group(1)))
        except OSError:
            pass
    return out


def next_version():
    return max(versions_on_disk() | {1}) + 1


def pipeline_path(n):
    return C.DETECT / ("catdet_v%d.pipeline.json" % n)


def steps(n, quick_catdet=False):
    py = sys.executable
    return [
        ("hidden-cat screen", [py, str(HERE / "hidden_cats.py")]),
        ("build detector set", [py, str(HERE / "build_catdet.py")]),
        ("check detector set", [py, str(HERE / "check_catdet.py")] + (["--quick"] if quick_catdet else [])),
        ("build gate set", [py, str(REPO / "tools" / "catgate" / "build_catgate.py")]),
        ("check gate set", [py, str(REPO / "tools" / "catgate" / "check_catgate.py"), "--quick"]),
    ]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--version", type=int, default=None, help="default: next free version (>= 2)")
    ap.add_argument("--quick-check", action="store_true", help="check_catdet.py --quick (no re-decode)")
    ap.add_argument("--plan-only", action="store_true",
                    help="the hidden-cat plan for this version (how many frames need the GPU); builds nothing")
    a = ap.parse_args(argv)
    n = a.version if a.version is not None else next_version()
    if n < 2:
        print("REFUSED: v1 is the frozen gen-1 build; a dashboard build starts at v2")
        return 2
    taken = [d for d in (C.DETECT / ("catdet_v%d" % n), C.DETECT / ("catdet_test_v%d" % n),
                         GATE / ("catbin_v%d" % n), GATE / ("catbin_test_v%d" % n)) if d.exists()]
    if taken and not a.plan_only:
        print("REFUSED: version %d already exists (%s); versions are never rebuilt in place"
              % (n, ", ".join(str(d) for d in taken)))
        return 2
    env = dict(os.environ, CAT_DATASET_VERSION=str(n), PYTHONUNBUFFERED="1")
    if a.plan_only:
        return subprocess.call([sys.executable, str(HERE / "hidden_cats.py"), "--plan-only"], env=env)

    plan = steps(n, a.quick_check)
    rec = {"version": n, "started_at": C.now_iso(), "steps": [], "ok": None,
           "datasets": {"detector": "catdet_v%d" % n, "gate": "catbin_v%d" % n}}

    def save():
        C.write_json_atomic(pipeline_path(n), rec)

    save()
    print("[build v%d] %d steps" % (n, len(plan)), flush=True)
    print("PROGRESS 0 %d steps" % len(plan), flush=True)
    for k, (label, cmd) in enumerate(plan, 1):
        print("[build v%d] step %d/%d: %s" % (n, k, len(plan), label), flush=True)
        t0 = time.time()
        rc = subprocess.call(cmd, env=env, cwd=str(REPO))
        rec["steps"].append({"step": label, "rc": rc, "seconds": round(time.time() - t0, 1)})
        if rc:
            rec["ok"] = False
            rec["failed_step"] = label
            rec["finished_at"] = C.now_iso()
            save()
            print("[build v%d] FAILED at %s (exit %d)" % (n, label, rc), flush=True)
            return 1
        save()
        print("PROGRESS %d %d steps" % (k, len(plan)), flush=True)
    rec["ok"] = True
    rec["finished_at"] = C.now_iso()
    save()
    print("[build v%d] done: catdet_v%d and catbin_v%d are built and checked" % (n, n, n), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
