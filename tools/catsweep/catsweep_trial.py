#!/usr/bin/env python3
"""Another cat detector on the sweep's frames: a random slice, or all of them.

    python tools/catsweep/catsweep_trial.py init --store DIR --engine E --weights W
                                                 --name N [--frames 300000 | --all] [--seed 0]
    CATSWEEP_STORE=DIR <yolo python> tools/catsweep/catsweep_trial.py run [sweep.py run flags]

init  draws --frames distinct images at random from the real store's frozen
      worklist (data/sweep, read only) and writes them as a worklist of the
      same layout in DIR, with a catsweep.json that pins the trial's engine.
      Every (cell, drive) pair keeps its worklist order. The gen-1 boxes of
      the same frames are already in data/sweep, so nothing is run twice.
      --all takes the whole worklist instead, hard-linked, not copied.
run   catsweep.py's own run on DIR, with one change made in this process
      only: a detector with more classes than "cat" has its other boxes
      dropped before the store, because the store has no class column and
      would count them as cats. Refuses an engine whose header does not name
      exactly one class "cat".

The gate then runs on DIR with CATSWEEP_STORE=DIR catgate_sweep.py plan / run.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
REAL = REPO / "data" / "sweep"
GEN = "gen=0001"
SHARD = 4000


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cmd_init(a):
    import numpy as np
    dst = Path(a.store).resolve()
    if dst == REAL or (dst / "catsweep.json").exists():
        raise SystemExit("%s is the real store, or already a trial -- refusing" % dst)
    src = REAL / "worklist" / GEN
    if a.all:
        gd = dst / "worklist" / GEN
        shutil.copytree(src, gd, copy_function=os.link)
        meta = json.loads((gd / "_meta.json").read_text())
        for r, want in meta["files"].items():
            if sha(gd / r) != want:
                raise SystemExit("worklist file %s does not match its sha256" % r)
        return write_store(a, dst, "every frame of the sweep's worklist",
                           json.loads((REAL / "catsweep.json").read_text())["worklist"])
    dirs = json.loads((src / "_dirs.json").read_text())
    ids = [np.load(src / d["cell"] / (d["drive"] + ".ids.npy")) for d in dirs]
    n = np.array([len(x) for x in ids])
    allids = np.concatenate(ids)
    pair = np.repeat(np.arange(len(dirs)), n)
    _, first = np.unique(allids, return_index=True)     # a twin is drawn once
    pick = np.sort(np.random.default_rng(a.seed).choice(first, size=a.frames, replace=False))
    gd = dst / "worklist" / GEN
    out, files, shards = [], {}, 0
    for k in np.unique(pair[pick]):
        d = dirs[int(k)]
        x = allids[pick[pair[pick] == k]]
        p = gd / d["cell"] / (d["drive"] + ".ids.npy")
        p.parent.mkdir(parents=True, exist_ok=True)
        np.save(p, x)
        files[str(p.relative_to(gd))] = sha(p)
        out.append(dict(d, n_ids=int(len(x))))
        shards += (len(x) + SHARD - 1) // SHARD
    (gd / "_dirs.json").write_text(json.dumps(out, indent=1))
    files["_dirs.json"] = sha(gd / "_dirs.json")
    real = json.loads((REAL / "catsweep.json").read_text())
    meta = {"gen": 1, "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "n_images": int(len(pick)),
            "n_pairs": len(out), "n_shards": shards, "shard_size": SHARD, "files": files, "pairs": out,
            "sample_of": real["worklist"]["sha256"], "seed": a.seed}
    (gd / "_meta.json").write_text(json.dumps(meta, indent=1))
    return write_store(a, dst, "a random slice of the sweep's frames",
                       {"source": "%d random frames of data/sweep's worklist, seed %d" % (len(pick), a.seed),
                        "n_images": int(len(pick)), "n_pairs": len(out), "n_shards": shards})


def write_store(a, dst, what, worklist):
    real = json.loads((REAL / "catsweep.json").read_text())
    eng, w = Path(a.engine).resolve(), Path(a.weights).resolve()
    prov = dict(real, _comment="another detector's store (catsweep_trial.py): " + what,
                created=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                detector=dict(real["detector"], name=a.name, weights=os.path.relpath(w, REPO),
                              weights_sha256=sha(w), engine=os.path.relpath(eng, REPO), engine_sha256=sha(eng),
                              export="see the .log beside the engine", count_conf=a.count_conf,
                              count_conf_rule="a low floor for the gate's plan, not a chosen threshold",
                              classes_kept=["cat"]),
                worklist=worklist)
    (dst / "catsweep_local.json").write_text((REAL / "catsweep_local.json").read_text())
    (dst / "catsweep.json").write_text(json.dumps(prov, indent=1) + "\n")
    print("store %s: %d frames, %d pairs, %d shards"
          % (dst, worklist["n_images"], worklist["n_pairs"], worklist["n_shards"]))


def cat_only(engine_mod, path):
    """Patch this process's engine module so only the class "cat" is stored."""
    names = engine_mod.read_engine_meta(path).get("names") or {}
    if isinstance(names, (list, tuple)):
        names = dict(enumerate(names))
    cats = [int(k) for k, v in names.items() if v == "cat"]
    if len(cats) != 1:
        raise SystemExit("engine classes are %r: need exactly one named cat" % (names,))
    real = engine_mod.e2e_nms

    def e2e_nms(pred, conf, iou, max_det):
        # every class goes through the sweep's own per-class NMS first
        return [p[p[:, 5].long() == cats[0]][:max_det] for p in real(pred, conf, iou, int(pred.shape[1]))]
    engine_mod.e2e_nms = e2e_nms
    print("catsweep_trial: storing class %d (cat) of %s" % (cats[0], names), flush=True)


def cmd_run(extra):
    store = os.environ.get("CATSWEEP_STORE")
    if not store or Path(store).resolve() == REAL:
        raise SystemExit("set CATSWEEP_STORE to the trial store")
    if not os.environ.get("LD_LIBRARY_PATH"):       # else catsweep re-runs this script without it
        os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(store) / "ultralytics_cfg"))
        dog = json.loads((Path(store) / "catsweep_local.json").read_text())["dog_repo"]
        sys.path.insert(0, os.path.join(dog, "tools", "detect"))
        import engine
        p = REPO / json.loads((Path(store) / "catsweep.json").read_text())["detector"]["engine"]
        if engine.read_engine_meta(str(p)).get("end2end") is not True:
            raise SystemExit("the engine header does not say end2end: refusing")
        cat_only(engine, str(p))
    sys.path.insert(0, str(HERE))
    import catsweep
    return catsweep.main(["run"] + extra)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        return cmd_run(sys.argv[2:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = ap.add_subparsers(dest="cmd", required=True).add_parser("init")
    for f in ("--store", "--engine", "--weights", "--name"):
        s.add_argument(f, required=True)
    s.add_argument("--frames", type=int, default=300000)
    s.add_argument("--all", action="store_true", help="every frame, not a random slice")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--count-conf", type=float, default=0.10)
    return cmd_init(ap.parse_args())


if __name__ == "__main__":
    sys.exit(main())
