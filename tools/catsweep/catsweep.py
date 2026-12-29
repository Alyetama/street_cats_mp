#!/usr/bin/env python3
"""The gen-1 cat detector sweep: catdet_v1 over every harvested ground-animal frame.

    python tools/catsweep/catsweep.py init                 # once: store + worklist + provenance
    <yolo python> tools/catsweep/catsweep.py run [sweep.py run flags]
    python tools/catsweep/catsweep.py status

It does not re-implement the sweep. It drives the dog repo's own
tools/detect/sweep.py (pacing, per-drive readers, the TensorRT pipeline,
resumable shards, status.json), in this process, against a CAT store in this
repo:

  * store: data/sweep/ (gitignored), passed to sweep.py as DETECT_ROOT -- the
    dog repo's store, its status.json, its review queue and its dashboard are
    never touched;
  * frames: a byte-for-byte copy of the dog sweep's frozen worklist
    (gen=0001, 32,542,334 frames over 1,192 cell x drive pairs), re-hashed
    against its _meta.json, so cat shard N covers exactly the frames of dog
    shard N;
  * model: the catdet_v1 last.pt TensorRT engine (models/engines/), its
    sha256 pinned in data/sweep/catsweep.json at init and checked before
    every run;
  * always --gen 1 --no-preview: the preview crops would land in the dog
    repo's review queue.

Run it IN this process (runpy), not exec'd: the dog dashboard finds "its"
sweep by an argument that is, or ends in, /sweep.py, so an exec'd sweep.py
would show up there as the dog sweep and its Stop button would kill it.
Here the command line stays tools/catsweep/catsweep.py.

The store keeps every box at conf >= 0.05 (the sweep's own floor). Cats are
counted at the catdet val F1-max threshold recorded in catsweep.json
(0.4727), never at 0.05.

Machine-local paths come from data/sweep/catsweep_local.json (gitignored),
written by `init` from the dog repo path in data/gate/catgate_local.json.
"""
import argparse
import hashlib
import json
import os
import runpy
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# CATSWEEP_STORE (absolute) points a TRIAL at a scratch store; the real
# sweep, and the dashboard, use data/sweep
STORE = Path(os.environ.get("CATSWEEP_STORE") or (REPO / "data" / "sweep"))
if not STORE.is_absolute():
    raise SystemExit("CATSWEEP_STORE must be an absolute path")
PROV = STORE / "catsweep.json"
LOCAL = STORE / "catsweep_local.json"
GEN = 1
ENGINE = REPO / "models" / "engines" / "catdet_v1_20261118_last.engine"
WEIGHTS = REPO / "models" / "runs" / "catdet_v1_20261118" / "weights" / "last.pt"
METRICS = REPO / "models" / "runs" / "catdet_v1_20261118.test_eval" / "metrics.json"
GATE_DIR = REPO / "models" / "runs" / "catgate_cv_v1" / "dino_gate" / "final"
# flags catsweep.py sets itself; passing them again would fight the pins
OWNED = ("--gen", "--engine", "--no-preview")
# what the dog sweep's load_cfg() gives with no tools/detect/detect.config.json:
# the box floor, NMS and cap every row in this store is written at
INFERENCE = {"conf": 0.05, "iou": 0.9, "max_det": 256}


def sha256_file(p, bs=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(bs), b""):
            h.update(b)
    return h.hexdigest()


def rel(p):
    r = os.path.relpath(str(p), str(REPO))
    return str(p) if r.startswith("..") else r


def load_local():
    try:
        return json.loads(LOCAL.read_text())
    except (OSError, ValueError):
        raise SystemExit("no %s -- run `catsweep.py init` first" % rel(LOCAL))


def dog_repo_from_gate_config():
    """The dog repo, from the gate tools' local config (dog_gate_store =
    <dog repo>/tools/detect/gate_store.py)."""
    cfg = REPO / "data" / "gate" / "catgate_local.json"
    try:
        gs = Path(json.loads(cfg.read_text())["dog_gate_store"])
    except (OSError, ValueError, KeyError):
        raise SystemExit("cannot read dog_gate_store from %s; pass --dog-repo" % rel(cfg))
    return gs.resolve().parents[2]


def count_conf():
    m = json.loads(METRICS.read_text())
    return float(m["thr_f1max_on_val"]["last"][0])


def verify_worklist(gen_dir):
    """worklist.py verify's per-file part, re-done here: every file's sha256
    against _meta.json, and no stray files. (The combined hash is compared
    with the dog copy's _meta.json by the caller.)"""
    meta = json.loads((gen_dir / "_meta.json").read_text())
    errs = []
    for r, want in sorted(meta["files"].items()):
        p = gen_dir / r
        if not p.is_file() or sha256_file(p) != want:
            errs.append(r)
    for dp, _, names in os.walk(gen_dir):
        for n in names:
            r = os.path.relpath(os.path.join(dp, n), gen_dir)
            if r not in meta["files"] and r != "_meta.json":
                errs.append("stray " + r)
    return meta, errs


def cmd_init(a):
    dog = Path(a.dog_repo).resolve() if a.dog_repo else dog_repo_from_gate_config()
    sweep_py = dog / "tools" / "detect" / "sweep.py"
    src = dog / "data" / "detect" / "worklist" / ("gen=%04d" % GEN)
    if not sweep_py.is_file():
        raise SystemExit("no %s" % sweep_py)
    if not (src / "_meta.json").is_file():
        raise SystemExit("no dog worklist at %s" % src)
    if not ENGINE.is_file():
        raise SystemExit("no engine at %s -- export catdet_v1 last.pt first (README)" % rel(ENGINE))
    dst = STORE / "worklist" / ("gen=%04d" % GEN)
    STORE.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        print("copying the dog worklist %s -> %s" % (src, rel(dst)), flush=True)
        tmp = dst.with_name(dst.name + ".tmp")
        if tmp.exists():
            shutil.rmtree(tmp)
        shutil.copytree(src, tmp)
        os.replace(tmp, dst)
    meta, errs = verify_worklist(dst)
    if errs:
        raise SystemExit("worklist copy does not verify (%d problems, e.g. %s)" % (len(errs), errs[:3]))
    smeta = json.loads((src / "_meta.json").read_text())
    if smeta["sha256"] != meta["sha256"]:
        raise SystemExit("worklist sha256 differs from the dog copy")
    print("worklist OK: %d frames, %d pairs, %d shards, sha256 %s"
          % (meta["n_images"], meta["n_pairs"], meta["n_shards"], meta["sha256"][:12]))
    py = a.sweep_python
    if not py:
        try:
            py = json.loads((dog / "tools" / "dashboard" / "dashboard.config.json").read_text())["sweep_python"]
        except (OSError, ValueError, KeyError):
            py = None
    LOCAL.write_text(json.dumps({
        "_comment": "machine-local paths for tools/catsweep (data/ is gitignored): the dog repo whose "
                    "tools/detect/sweep.py runs the sweep, and the interpreter it runs under.",
        "dog_repo": str(dog), "sweep_python": py}, indent=1) + "\n")
    eng_sha = sha256_file(ENGINE)
    prov = {
        "_comment": "what the cat sweep in this store runs; written by catsweep.py init, checked by run",
        "gen": GEN,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "detector": {"name": "catdet_v1_20261118 last.pt", "weights": rel(WEIGHTS),
                     "weights_sha256": sha256_file(WEIGHTS), "engine": rel(ENGINE),
                     "engine_sha256": eng_sha,
                     "export": "dogdet env, ultralytics 8.4.115, TensorRT 10.12: format=engine half=True "
                               "imgsz=1280 batch=8 dynamic=False simplify=True (end to end)",
                     "count_conf": count_conf(),
                     "count_conf_rule": "catdet_v1 last.pt val F1-max threshold (test eval metrics.json)",
                     "store_conf": INFERENCE["conf"], "inference": dict(INFERENCE)},
        "gate": {"name": "catgate_cv_v1 dino_gate final (DINOv3 ViT-L/16, gate framing)",
                 "model_dir": rel(GATE_DIR / "dino"),
                 "threshold": json.loads((GATE_DIR / "threshold.json").read_text())["t"]
                 if (GATE_DIR / "threshold.json").is_file() else None},
        "worklist": {"source": "dog repo data/detect/worklist/gen=0001 (frozen 2026-08-02)",
                     "sha256": meta["sha256"], "n_images": meta["n_images"],
                     "n_pairs": meta["n_pairs"], "n_shards": meta["n_shards"]},
    }
    if PROV.exists():
        old = json.loads(PROV.read_text())
        if old.get("detector", {}).get("engine_sha256") not in (None, eng_sha):
            raise SystemExit("%s pins another engine (%s); this store is that model's -- refusing"
                             % (rel(PROV), old["detector"]["engine_sha256"][:12]))
        prov["created"] = old.get("created", prov["created"])
    PROV.write_text(json.dumps(prov, indent=1) + "\n")
    print("wrote %s and %s" % (rel(PROV), rel(LOCAL)))
    print("next: %s %s run" % (py or "<yolo python>", rel(Path(__file__))))
    return 0


def cmd_run(a, extra):
    loc = load_local()
    try:
        prov = json.loads(PROV.read_text())
    except (OSError, ValueError):
        raise SystemExit("no %s -- run `catsweep.py init` first" % rel(PROV))
    for x in extra:
        # argparse in sweep.py takes abbreviations (--en, --ge=2), so refuse
        # any option that is a prefix of a pinned one, not only the full name
        name = x.split("=", 1)[0]
        if name.startswith("--") and len(name) > 2 and any(f.startswith(name) for f in OWNED):
            raise SystemExit("%s is set by catsweep.py; do not pass it (or an abbreviation of it)" % name)
    if os.environ.get("LD_LIBRARY_PATH"):
        # the shell's LD_LIBRARY_PATH (another env's cuDNN/CUDA) is not what
        # the engine was built against; re-run clean, same command line
        env = dict(os.environ)
        env.pop("LD_LIBRARY_PATH")
        print("catsweep: re-running with LD_LIBRARY_PATH unset", flush=True)
        os.execve(sys.executable, [sys.executable] + sys.argv, env)
    eng = REPO / prov["detector"]["engine"]
    print("catsweep: checking the engine sha256 ...", flush=True)
    got = sha256_file(eng)
    if got != prov["detector"]["engine_sha256"]:
        raise SystemExit("engine %s sha256 %s != pinned %s -- refusing (one store, one model)"
                         % (rel(eng), got[:12], prov["detector"]["engine_sha256"][:12]))
    sweep_py = Path(loc["dog_repo"]) / "tools" / "detect" / "sweep.py"
    if not sweep_py.is_file():
        raise SystemExit("no %s" % sweep_py)
    if loc.get("sweep_python") and os.path.realpath(sys.executable) != os.path.realpath(loc["sweep_python"]):
        print("catsweep: WARNING: running under %s, the dog sweep's interpreter is %s"
              % (sys.executable, loc["sweep_python"]), file=sys.stderr, flush=True)
    # ultralytics 8.3 (this env) and 8.4 (dogdet) reset each other's
    # ~/.config/Ultralytics/settings.json; keep this process's copy here.
    # Before anything below can import ultralytics.
    os.environ.setdefault("YOLO_CONFIG_DIR", str(STORE / "ultralytics_cfg"))
    # the box floor / NMS / cap come from the dog repo's load_cfg(), which
    # reads an optional, gitignored detect.config.json there: refuse if it
    # would change what this store's rows mean partway through a sweep
    pin = ((prov.get("detector") or {}).get("inference")) or INFERENCE
    cfg = runpy.run_path(str(sweep_py), run_name="catsweep_probe")["load_cfg"]()
    got_inf = {k: cfg.get(k) for k in pin}
    if any(float(got_inf[k]) != float(pin[k]) for k in pin):
        raise SystemExit("the dog sweep's config now gives %s, this store was pinned at %s -- refusing"
                         % (got_inf, pin))
    os.environ["DETECT_ROOT"] = str(STORE)
    # the pins go LAST: sweep.py's argparse keeps the last value of a flag
    sys.argv = [str(sweep_py), "run"] + extra + ["--gen", str(prov["gen"]), "--engine", str(eng),
                                                 "--no-preview"]
    print("catsweep: DETECT_ROOT=%s  sweep.py %s" % (STORE, " ".join(sys.argv[1:])), flush=True)
    runpy.run_path(str(sweep_py), run_name="__main__")
    return 0


def cmd_status(a):
    try:
        st = json.loads((STORE / "status.json").read_text())
    except (OSError, ValueError):
        print("no status.json yet: the sweep has not started")
        return 0
    age = time.time() - float(st.get("ts") or 0)
    done, tot = st.get("imgs_done") or 0, st.get("imgs_total") or 0
    print("state %s (%.0f s ago) | %s / %s frames (%.2f%%) | %.1f img/s | boxes %s"
          % (st.get("state"), age, f"{done:,}", f"{tot:,}", 100.0 * done / tot if tot else 0,
             (st.get("img_per_sec") or {}).get("w900") or 0, f"{st.get('boxes_total') or 0:,}"))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("init", help="create data/sweep: worklist copy, provenance, local config")
    i.add_argument("--dog-repo", help="the dog repo (default: from data/gate/catgate_local.json)")
    i.add_argument("--sweep-python", help="the dog sweep's interpreter (default: its dashboard config)")
    sub.add_parser("run", help="run the sweep (other flags go to sweep.py run)")
    sub.add_parser("status", help="one line from status.json")
    a, extra = ap.parse_known_args(argv)
    if a.cmd == "run":
        return cmd_run(a, extra)
    if extra:
        ap.error("unrecognized arguments: %s" % " ".join(extra))
    return cmd_init(a) if a.cmd == "init" else cmd_status(a)


if __name__ == "__main__":
    sys.exit(main())
