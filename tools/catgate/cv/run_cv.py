#!/usr/bin/env python3
"""Run one arm of the cat-gate CV, fold by fold, resumably (pre-registered in
tools/catgate/cv/README.md).

    python tools/catgate/cv/run_cv.py --print-commands                # the exact tmux lines
    python tools/catgate/cv/run_cv.py --arm siglip|dino_gate|dino_pad050|yolo [--folds 0,1,2,3,4]
    python tools/catgate/cv/run_cv.py --arm ARM --final               # secondary endpoint, winner only
    python tools/catgate/cv/run_cv.py --arm ARM --smoke 200 --out DIR # code smoke test, never models/runs

Runs under mp14 (torch-free). Each arm's model work runs in a subprocess
under its own interpreter: yolo under `gpu_python` (data/detect/
catdet_local.json, the dogdet env, ultralytics 8.4.115), the DINOv3 arms
under `dino_python` (data/gate/catgate_cv_local.json). One arm, one fold at
a time.

Refuses unless check_cv_folds.py passes, README.md pre-registers the
sha256 of folds.json and (real runs) models/runs/catgate_cv_v1/
preregistration.json (preregister.py) pins this folds.json and the current
sha256 of every analysis and pipeline file. Boxes come from the frozen
catbin_v1 manifest (check_cv_folds asserts labels.sqlite still agrees). A fold is skipped when its done.json records the same
folds.json sha256, the same recipe and the same sha256 of the arm's code;
otherwise it is (re)run from scratch. Outputs per fold, under
models/runs/catgate_cv_v1/<arm>/fold<k>/ (or final/):
  oof.jsonl       one row per inner_val and held-out crop: cand_id, fold, role
                  (inner_val | outer | test), y, label, creator, size_band, p
  threshold.json  t = inner-val BA-max (score_catgate.choose_threshold)
  done.json       hashes (folds, code, oof) + recipe + timings
  worker.log      the arm subprocess's output
Arms:
  yolo         yolo26x-cls.pt retrained on the fold's inner-train (inner val =
               ultralytics val, best.pt by its top-1): the catbin recipe
               (train_catgate.PARAMS) but epochs 120, patience 30; dataset =
               copies of the catbin_v1 q95 files; p = probs[0] of
               predict_catgate.py on the IN-MEMORY gate_store crop (p_mem).
  dino_gate    dino_ft.py on the gate framing (data/gate/catbin_crops_v1, the
               q95 files of gate_store's cut; check_cv_folds asserts sha256).
  dino_pad050  dino_ft.py on pad050 crops (cut_pad050.py, q95), cut first.
  siglip       tasks.siglip_cat as-is (zero-shot, nothing trained).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cv_common as V  # noqa: E402

G, C = V.G, V.C
CATGATE = HERE.parent
YOLO_OVERRIDES = {"epochs": 120, "patience": 30}
DINO_DEFAULTS = {"epochs": 12}
ARM_VERSION = {"yolo": 1, "dino_gate": 1, "dino_pad050": 1, "siglip": 1}
GPU_NEED_MIB = {"yolo": 12500, "dino_gate": 7500, "dino_pad050": 7500, "siglip": 0}


def arm_code_files(arm):
    if arm == "yolo":
        return [CATGATE / "predict_catgate.py", CATGATE / "cut_crops.py", CATGATE / "train_catgate.py"]
    if arm == "dino_gate":
        return [HERE / "dino_ft.py"]
    if arm == "dino_pad050":
        return [HERE / "dino_ft.py", HERE / "cut_pad050.py"]
    return []


def recipe_of(arm, smoke):
    if arm == "yolo":
        sys.path.insert(0, str(CATGATE))
        import train_catgate as T
        r = dict(T.PARAMS, **YOLO_OVERRIDES, weights_sha256=G.gate_local()["cls_weights_sha256"])
        if smoke:
            r.update(epochs=1, patience=1)
        return r
    if arm.startswith("dino"):
        r = dict(DINO_DEFAULTS, framing=arm.split("_", 1)[1], dino_ft_defaults="dino_ft.py argparse defaults")
        if smoke:
            r.update(epochs=1, max_steps=smoke // 16 + 1)
        return r
    return {"score": "tasks.siglip_cat"}


def log(path, msg):
    s = "[%s] %s" % (time.strftime("%F %T"), msg)
    print(s, flush=True)
    with open(path, "a") as fh:
        fh.write(s + "\n")


def gpu_free_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout.split()
        return int(out[0])
    except Exception:  # noqa: BLE001
        return None


# ── items per fold ──────────────────────────────────────────────────────────
def fold_items(doc, tag, pool, test, smoke):
    """[(item, role)] for one fold tag ('0'..'4' or 'final'); smoke subsamples
    each role (stratified, sha256(0:'smoke:'+cand_id) order)."""
    roles = V.partitions(doc, tag)
    out = [(pool[c], r) for c, r in sorted(roles.items())]
    if tag == "final":
        out += [(test[c], V.ROLE_TEST) for c in sorted(test)]
    if smoke:
        keep = []
        for role, n in ((V.ROLE_TRAIN, smoke), (V.ROLE_IV, max(32, smoke // 4)), (V.ROLE_OUT, max(32, smoke // 4)),
                        (V.ROLE_TEST, max(32, smoke // 4))):
            sub = [x for x in out if x[1] == role]
            if not sub:
                continue
            cats = sorted([x for x in sub if x[0]["y"] == 1], key=lambda x: V.hkey(0, "smoke:" + x[0]["cand_id"]))
            nots = sorted([x for x in sub if x[0]["y"] == 0], key=lambda x: V.hkey(0, "smoke:" + x[0]["cand_id"]))
            k = max(4, round(n * len(cats) / len(sub)))
            keep += cats[:k] + nots[:max(4, n - k)]
        out = sorted(keep, key=lambda x: x[0]["cand_id"])
    return out


# ── arms ────────────────────────────────────────────────────────────────────
def run_logged(cmd, logf, cwd=None, env=None):
    with open(logf, "a") as fh:
        fh.write("$ %s\n" % " ".join(str(x) for x in cmd))
        fh.flush()
        return subprocess.call([str(x) for x in cmd], stdout=fh, stderr=subprocess.STDOUT, cwd=cwd, env=env)


def yolo_cfg_dir(base):
    """A private YOLO_CONFIG_DIR for the CV runs: ultralytics reads
    <dir>/Ultralytics/settings.json. It is the training config dir's settings
    with every logging integration off (no Comet / hub / mlflow ...), rewritten
    on every call, so CV folds never log anywhere and never touch the catbin
    training config dir."""
    d = base / "ultralytics_cfg"
    sub = d / "Ultralytics"
    sub.mkdir(parents=True, exist_ok=True)
    src = C.TRAIN_CONFIG_DIR / "Ultralytics" / "settings.json"
    s = json.load(open(src if src.exists() else C.TRAIN_CONFIG_DIR / "settings.json"))
    for k in ("clearml", "comet", "dvc", "hub", "mlflow", "neptune", "raytune", "tensorboard", "wandb", "sync"):
        if k in s:          # never add a key: ultralytics resets a settings file whose keys differ
            s[k] = False
    tmp = sub / "settings.json.tmp"
    json.dump(s, open(tmp, "w"), indent=2)
    os.replace(tmp, sub / "settings.json")
    for font_dir in (C.TRAIN_CONFIG_DIR / "Ultralytics", C.TRAIN_CONFIG_DIR):
        font = font_dir / "Arial.ttf"
        if font.exists() and not (sub / "Arial.ttf").exists():
            shutil.copy2(font, sub / "Arial.ttf")
            break
    return d


def predict_yolo(weights, items, run_dir, logf, smoke, device):
    """predict_catgate.py (in-memory gate_store crop = p_mem, primary) on the
    inner_val + held-out items."""
    fr = {}
    for it, role in items:
        box = it["box"]
        fr.setdefault(it["frame_path"], []).append([it["cand_id"]] + list(box) + [it["file"]])
    jobs, outp = run_dir / "predict_jobs.json", run_dir / "predict_out.jsonl"
    jobs.write_text(json.dumps({"frames": sorted([fp, v] for fp, v in fr.items())}))
    cmd = [C.local_config()["gpu_python"], "-I", CATGATE / "predict_catgate.py", weights, jobs, outp,
           "--device", device] + (["--smoke"] if smoke else [])
    rc = run_logged(cmd, logf)
    if rc or not outp.exists():
        raise SystemExit("predict_catgate.py rc %d (see %s)" % (rc, logf))
    lines = [json.loads(ln) for ln in outp.read_text().splitlines()]
    preds = {x["cand_id"]: x for x in lines[1:]}
    bad = [c for c, x in preds.items() if x["error"] or x["p_mem"] is None]
    if bad or len(preds) != len(items):
        raise SystemExit("predict_catgate: %d crops without p_mem / %d of %d predicted" % (len(bad), len(preds),
                                                                                          len(items)))
    neq = [c for c, x in preds.items() if x["recut_equal_file"] is not True]
    if neq:      # the in-memory crop must be the crop whose q95 file is in the manifest (true by construction)
        raise SystemExit("predict_catgate: %d in-memory re-cuts differ from their catbin_v1 file, e.g. %s"
                         % (len(neq), neq[:3]))
    jobs.unlink()
    return {c: (x["p_mem"], {"p_file": x["p_file"], "recut_equal_file": x["recut_equal_file"]})
            for c, x in preds.items()}, lines[0]["model"]


def arm_yolo(items, run_dir, recipe, logf, smoke, device):
    data = run_dir / "data"
    if data.exists():
        shutil.rmtree(data)
    for it, role in items:
        if role not in (V.ROLE_TRAIN, V.ROLE_IV):
            continue
        sp = "train" if role == V.ROLE_TRAIN else "val"
        dst = data / sp / ("cat" if it["y"] else "not_cat") / ("%s.jpg" % it["cand_id"])
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(it["file"], dst)
    train_dir = run_dir / "train"
    if train_dir.exists():
        shutil.rmtree(train_dir)
    gl = G.gate_local()
    wsha = C.sha256_file(gl["cls_weights"])
    if wsha != gl["cls_weights_sha256"]:
        raise SystemExit("classifier weights sha256 %s != pinned %s" % (wsha, gl["cls_weights_sha256"]))
    kw = {k: v for k, v in recipe.items() if k != "weights_sha256"}
    kw.update(data=str(data), project=str(run_dir), name="train", device=device)

    def lit(v):
        return json.dumps(v) if isinstance(v, str) else repr(v)
    code = ("from ultralytics import YOLO; YOLO(%s).train(%s)"
            % (lit(str(gl["cls_weights"])), ", ".join("%s=%s" % (k, lit(v)) for k, v in sorted(kw.items()))))
    env = dict(os.environ, YOLO_CONFIG_DIR=str(yolo_cfg_dir(run_dir.parent)))
    env.pop("COMET_API_KEY", None)
    t0 = time.time()
    rc = run_logged([C.local_config()["gpu_python"], "-c", code], logf, cwd=str(C.MODELS_DIR.resolve()), env=env)
    best = train_dir / "weights" / "best.pt"
    if rc or not best.exists():
        raise SystemExit("yolo training rc %d, best.pt %s (see %s)" % (rc, best.exists(), logf))
    t_train = time.time() - t0
    shutil.rmtree(data)                      # copies only; the run keeps args.yaml + results.csv + weights
    held = [(it, r) for it, r in items if r != V.ROLE_TRAIN]
    t1 = time.time()
    preds, model = predict_yolo(best, held, run_dir, logf, smoke, device)
    epochs = None
    rc_csv = train_dir / "results.csv"
    if rc_csv.exists():
        epochs = max(0, len(rc_csv.read_text().splitlines()) - 1)
    info = {"train_s": round(t_train, 1), "predict_s": round(time.time() - t1, 1), "epochs_run": epochs,
            "best_pt_sha256": C.sha256_file(best), "predict_model": model}
    return preds, info


def pad050_records(crop_dir):
    """{cand_id: (box, sha256)} of the last cut_pad050 line per frame."""
    recs = {}
    f = crop_dir / "cut.jsonl"
    if not f.exists():
        return recs
    for ln in f.read_text().splitlines():
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        if "error" in r:
            continue
        bx = {b[0]: b[1:] for b in r["boxes"]}
        for c in r["crops"]:
            if "sha256" in c:
                recs[c["cand_id"]] = (bx.get(c["cand_id"]), c["sha256"])
    return recs


def stale_pad050(items, crop_dir):
    """The items whose pad050 file is missing, or was cut from another box, or
    no longer has the sha256 cut_pad050 recorded."""
    recs = pad050_records(crop_dir)
    out = []
    for it, _ in items:
        f = crop_dir / ("%s.jpg" % it["cand_id"])
        r = recs.get(it["cand_id"])
        if not f.exists() or r is None or r[0] != it["box"] or C.sha256_file(f) != r[1]:
            out.append(it)
    return out


def ensure_pad050(items, crop_dir, logf):
    """Cut the pad050 crops these items need (resumable) into crop_dir, from
    the manifest boxes; a reused crop must match cut.jsonl (box and sha256)."""
    fr = {}
    for it, _ in items:
        fr.setdefault((it["image_id"], it["frame_path"]), []).append([it["cand_id"]] + list(it["box"]))
    need = stale_pad050(items, crop_dir)
    if not need:
        return 0
    for it in need:                       # a stale file is never reused
        f = crop_dir / ("%s.jpg" % it["cand_id"])
        if f.exists():
            f.unlink()
    crop_dir.mkdir(parents=True, exist_ok=True)
    jobs = crop_dir / "cut_jobs.json"
    jobs.write_text(json.dumps({"frames": [[iid, fp, v, str(crop_dir)] for (iid, fp), v in sorted(fr.items())]}))
    t0 = time.time()
    rc = run_logged([C.local_config()["cv2_python"], "-I", HERE / "cut_pad050.py", jobs, crop_dir / "cut.jsonl",
                     "--workers", "8"], logf)
    missing = [it["cand_id"] for it in stale_pad050(items, crop_dir)]
    if rc or missing:
        raise SystemExit("cut_pad050 rc %d, %d crops missing (e.g. %s)" % (rc, len(missing), missing[:3]))
    return round(time.time() - t0, 1)


def arm_dino(arm, items, run_dir, recipe, logf, smoke, final, crop_dir):
    framing = recipe["framing"]
    t_cut = ensure_pad050(items, crop_dir, logf) if framing == "pad050" else 0
    key = "gate_crop" if framing == "gate" else None
    jitems = []
    for it, role in items:
        path = it[key] if key else str(crop_dir / ("%s.jpg" % it["cand_id"]))
        jitems.append({"cand_id": it["cand_id"], "role": role, "y": it["y"], "path": path,
                       "frame_path": it["frame_path"], "box": it["box"]})
    jobs = run_dir / "jobs.json"
    jobs.write_text(json.dumps({"arm": arm, "fold": run_dir.name, "framing": framing, "items": jitems}))
    work = run_dir / "dino"
    cmd = [V.cv_local()["dino_python"], HERE / "dino_ft.py", "--jobs", jobs, "--out", work,
           "--epochs", recipe["epochs"]]
    if recipe.get("max_steps"):
        cmd += ["--max-steps", recipe["max_steps"]]
    if final:
        cmd += ["--save-model"]
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    t0 = time.time()
    rc = run_logged(cmd, logf, env=env)
    oof = work / "oof.jsonl"
    if rc or not oof.exists():
        raise SystemExit("dino_ft rc %d (see %s)" % (rc, logf))
    s = json.load(open(work / "summary.json"))
    preds = {r["cand_id"]: (r["p"], {}) for r in V.read_oof(oof)}
    info = {"cut_s": t_cut, "train_s": round(time.time() - t0, 1), "chosen_epoch": s["chosen_epoch"],
            "seconds_per_epoch_mean": round(sum(h["epoch_s"] for h in s["history"]) / len(s["history"]), 1),
            "s_per_step": round(sum(h["train_s"] for h in s["history"]) / max(1, s["steps_per_epoch"] * len(
                s["history"])), 3),
            "peak_gpu_gib": s["peak_gpu_gib"], "peak_rss_gib": s["peak_rss_gib"],
            "restore_max_abs_dp_inner": s["restore_max_abs_dp_inner"], "input_sha256": s["input_sha256"]}
    jobs.unlink()
    return preds, info


def arm_siglip(items):
    sc = V.siglip_scores([it["cand_id"] for it, r in items])
    miss = [it["cand_id"] for it, r in items if r != V.ROLE_TRAIN and sc.get(it["cand_id"]) is None]
    if miss:
        raise SystemExit("%d crops without tasks.siglip_cat, e.g. %s" % (len(miss), miss[:3]))
    return {it["cand_id"]: (float(sc[it["cand_id"]]), {}) for it, r in items if r != V.ROLE_TRAIN}, {}


# ── main ────────────────────────────────────────────────────────────────────
def print_commands():
    py = sys.executable
    me = HERE / "run_cv.py"
    repo = G.REPO
    print("# cat-gate CV (pre-registered: tools/catgate/cv/README.md + models/runs/%s/preregistration.json)." % V.NAME)
    print("# Run the arms ONE AT A TIME on the GPU. Each command resumes: a finished fold is skipped.")
    print("tmux new -s catgate_cv")
    print("cd %s" % repo)
    print("%s %s --arm siglip          # seconds, no GPU" % (py, me))
    print("%s %s --arm dino_gate       # ~1.8 h; needs 7.5 GB free (peak ~4.1 GiB alloc)" % (py, me))
    print("%s %s --arm dino_pad050     # ~1.9 h incl. ~3 min pad050 cutting; 7.5 GB free" % (py, me))
    print("%s %s --arm yolo            # ~8-12 h; needs 12.5 GB free (~11.7 GB used)" % (py, me))
    print("%s %s                       # pre-registered analysis -> models/runs/%s/summary.json"
          % (py, HERE / "summarize_cv.py", V.NAME))
    print("# then, only for the arm(s) summarize names in decision.json (secondary, CONTAMINATED test):")
    print("%s %s --arm <winner> --final" % (py, me))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arm", choices=V.ARMS)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--final", action="store_true", help="secondary endpoint: whole-pool fit, scored on test")
    ap.add_argument("--smoke", type=int, default=0, help="N train crops per fold, 1 short epoch; needs --out")
    ap.add_argument("--out", default=None, help="smoke output dir (never under models/runs)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--no-gpu-check", action="store_true")
    ap.add_argument("--print-commands", action="store_true")
    a = ap.parse_args(argv)
    if a.print_commands:
        return print_commands()
    if not a.arm:
        ap.error("--arm is required")
    if a.smoke:
        if not a.out:
            print("REFUSED: --smoke needs --out")
            return 2
        base = Path(a.out).resolve()
        if C.RUNS_DIR.resolve() in base.parents or base == C.RUNS_DIR.resolve():
            print("REFUSED: smoke output must not be under models/runs")
            return 2
    else:
        if a.out:
            print("REFUSED: --out is for --smoke only")
            return 2
        base = V.OUT
    doc, fsha = V.read_folds()
    pre = V.readme_folds_sha()
    if pre != fsha:
        print("REFUSED: README.md does not pre-register folds.json sha256 %s (found %s)" % (fsha, pre))
        return 2
    if not a.smoke:
        pr, _ = V.read_prereg()
        if pr is None:
            print("REFUSED: no %s (run tools/catgate/cv/preregister.py before any real run)" % V.PREREG)
            return 2
        if pr["folds_sha256"] != fsha:
            print("REFUSED: preregistration.json pins folds.json %s, the file is %s" % (pr["folds_sha256"], fsha))
            return 2
        mm = V.prereg_mismatch("analysis") + V.prereg_mismatch("pipeline")
        if mm:
            print("REFUSED: pre-registered files changed since preregistration.json: %s"
                  % ", ".join(f for f, _, _ in mm))
            return 2
    import check_cv_folds as Q
    if Q.main([]):
        print("REFUSED: check_cv_folds.py fails")
        return 2
    tags = ["final"] if a.final else [t.strip() for t in a.folds.split(",") if t.strip()]
    if a.final and not a.smoke:
        dec = V.OUT / "decision.json"
        if not dec.exists():
            print("REFUSED: --final needs %s (summarize_cv.py) naming this arm" % dec)
            return 2
        d = json.load(open(dec))
        allowed = list(d.get("final_arms", [])) + list(d.get("provisional_final_arms") or [])
        if a.arm not in allowed:
            print("REFUSED: decision.json final_arms %s (+ provisional %s) does not include %s"
                  % (d.get("final_arms"), d.get("provisional_final_arms"), a.arm))
            return 2
    if any(t not in [str(k) for k in range(V.K_FOLDS)] + ["final"] for t in tags):
        print("REFUSED: bad --folds %s" % a.folds)
        return 2
    man = V.load_manifest()
    pool = {r["cand_id"]: V.item_of(r, G.DATASET_DIR) for r in V.pool_rows(man)}
    test = ({r["cand_id"]: V.item_of(r, G.TEST_DIR) for r in V.load_test_manifest()} if a.final else {})
    recipe = recipe_of(a.arm, a.smoke)
    csha = V.code_sha(arm_code_files(a.arm))
    arm_dir = base / a.arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    mainlog = arm_dir / "run_cv.log"
    crop_dir = (base / "crops" / "pad050") if a.smoke else V.PAD050_DIR
    log(mainlog, "start arm %s folds %s%s; folds sha %s; code sha %s; recipe %s"
        % (a.arm, tags, " SMOKE %d" % a.smoke if a.smoke else "", fsha[:12], csha[:12], json.dumps(recipe)))
    for tag in tags:
        run_dir = arm_dir / ("final" if tag == "final" else "fold%s" % tag)
        dj = run_dir / "done.json"
        want = {"folds_sha256": fsha, "code_sha256": csha, "recipe": recipe, "arm_version": ARM_VERSION[a.arm],
                "smoke": a.smoke}
        if dj.exists():
            d = json.load(open(dj))
            if all(d.get(k) == v for k, v in want.items()) and (run_dir / "oof.jsonl").exists() \
                    and C.sha256_file(run_dir / "oof.jsonl") == d.get("oof_sha256"):
                log(mainlog, "skip %s %s: done, same folds/code/recipe" % (a.arm, run_dir.name))
                continue
            log(mainlog, "rerun %s %s: done.json differs (%s)" % (
                a.arm, run_dir.name, [k for k, v in want.items() if d.get(k) != v] or "oof hash"))
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True)
        items = fold_items(doc, tag, pool, test, a.smoke)
        need = GPU_NEED_MIB[a.arm]
        if need and not a.no_gpu_check:
            free = gpu_free_mib()
            if free is not None and free < need:
                log(mainlog, "REFUSED: GPU has %d MiB free, %s needs ~%d (--no-gpu-check to override)"
                    % (free, a.arm, need))
                return 2
        logf = run_dir / "worker.log"
        t0 = time.time()
        log(mainlog, "run %s %s: %s" % (a.arm, run_dir.name, {r: sum(1 for _, x in items if x == r)
                                                              for r in sorted({x for _, x in items})}))
        if a.arm == "yolo":
            preds, info = arm_yolo(items, run_dir, recipe, logf, a.smoke, a.device)
        elif a.arm.startswith("dino"):
            preds, info = arm_dino(a.arm, items, run_dir, recipe, logf, a.smoke, tag == "final", crop_dir)
        else:
            preds, info = arm_siglip(items)
        rows = []
        for it, role in items:
            if role == V.ROLE_TRAIN:
                continue
            p, extra = preds[it["cand_id"]]
            rows.append(dict({"cand_id": it["cand_id"], "fold": tag, "role": role, "y": it["y"], "label": it["label"],
                              "creator": it["creator"], "size_band": it["size_band"], "p": p}, **extra))
        iv = [r for r in rows if r["role"] == V.ROLE_IV]
        t, ba, ncand = V.choose_threshold([r["y"] for r in iv], [r["p"] for r in iv])
        with open(run_dir / "oof.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        json.dump({"t": t, "inner_val_ba": ba, "candidates": ncand, "n_inner_val": len(iv),
                   "rule": "max inner-val BA over unique inner-val p + 0.5; ties -> closest to 0.5, then smaller"},
                  open(run_dir / "threshold.json", "w"), indent=1)
        done = dict(want, oof_sha256=C.sha256_file(run_dir / "oof.jsonl"), n_rows=len(rows),
                    n_train=sum(1 for _, r in items if r == V.ROLE_TRAIN), threshold=t, seconds=round(time.time() - t0, 1),
                    info=info, finished_at=C.now_iso())
        json.dump(done, open(dj, "w"), indent=1, default=str)
        log(mainlog, "done %s %s in %.0fs: %d rows, t %.4f (inner-val BA %.4f) %s"
            % (a.arm, run_dir.name, time.time() - t0, len(rows), t, ba, json.dumps(info, default=str)[:400]))
    log(mainlog, "arm %s finished %s" % (a.arm, tags))
    return 0


if __name__ == "__main__":
    sys.exit(main())
