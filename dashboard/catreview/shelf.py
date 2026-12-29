"""The models each sweep ran with, for the Models tab.

A sweep store's catsweep.json names the detector weights and the cat gate
the store was swept and judged with. That makes one generation here: the
store's detector and its gate, newest generation first. Nothing is picked by
this module; "the best model" of a generation is the one the sweep was
actually run with.

Three things per model:

  what it is     its name, file, size, checksum, the settings the sweep ran
                 it at, and its scores on the frozen tests when a report for
                 exactly these weights is on disk
  its file       /api/models/download: the detector's .pt as it is, the gate
                 as a .tar of its trained part (the DINOv3 backbone is not
                 ours to hand out and is named in the tar's README)
  a demo         one dropped picture through the model

A demo is a separate process (tools/catdemo/catdemo.py) under the model's own
interpreter, started for one picture and gone when it has answered. Nothing
stays loaded between two pictures. It runs on the GPU only when the card has
NEED_MIB for the stage plus SPARE_MIB free at that moment, and is then capped
at NEED_MIB; otherwise, and whenever a GPU run fails, it runs on the CPU. One
demo at a time.

No path leaves this module: a model is asked for by generation and slot, and
every file it serves has to resolve inside models/.

Never imports torch or ultralytics.
"""
import io
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path

from . import sweep as swmod

SLOTS = ("detector", "gate")
NEED_MIB = {"detect": 2400, "gate": 3800}   # measured peaks: 1,018 and 3,068 MiB
SPARE_MIB = 4000                            # free memory the card must keep on top of that
STAGE_TIMEOUT_S = 240
UPLOAD_MAX = 25 * 1024 * 1024
MAX_GATE_BOXES = 24                         # boxes one demo sends to the gate, best first
KEEP_RUNS = 6                               # finished demos remembered (their pictures included)
GATE_FILES = ("trainable.pt", "config.json", "summary.json", "parity.json")
ENV_DEVICE = "CATDASH_DEMO_DEVICE"          # "cpu" keeps every demo off the GPU


def _json(p):
    try:
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _in_models(cfg, rel):
    """A path from catsweep.json, resolved; None unless it is inside models/."""
    if not rel or not isinstance(rel, str):
        return None
    try:
        p = (Path(cfg.root) / rel).resolve()
        p.relative_to(Path(cfg.models_dir).resolve())
    except (OSError, ValueError):
        return None
    return p


def _imgsz(store_dir):
    """The input side the store was swept at, from its newest run manifest."""
    d = Path(store_dir) / "runs" / ("gen=%04d" % swmod.GEN)
    best = (0, None)
    try:
        names = [n for n in os.listdir(d) if n.startswith("run_") and n.endswith(".json")]
    except OSError:
        names = []
    for n in names:
        m = _json(d / n) or {}
        size = (m.get("inference") or {}).get("imgsz")
        if size and (m.get("run_started_epoch") or 0) >= best[0]:
            best = (m.get("run_started_epoch") or 0, int(size))
    return best[1] or 1280


def _rate(block, key):
    v = (block or {}).get(key)
    if not isinstance(v, dict) or "value" not in v:
        return None
    return {"value": v["value"], "n": v.get("n"), "of": v.get("of")}


def _detector_scores(cfg, sha256):
    """Scores from the frozen-test reports written for exactly these weights
    (models/runs/*/frozen_tests/*.json, matched by sha256), at the sweep's
    own input side and score floor."""
    out = []
    if not sha256:
        return out
    try:
        runs = sorted(os.listdir(cfg.runs_dir))
    except OSError:
        return out
    seen = set()
    order = ("cats found", "dogs boxed as a cat", "other animals boxed as a cat")
    for run in runs:
        d = Path(cfg.runs_dir) / run / "frozen_tests"
        try:
            names = sorted(os.listdir(d))
        except OSError:
            continue
        for n in names:
            j = _json(d / n) if n.endswith(".json") else None
            if not j or j.get("weights_sha256") != sha256 or j.get("tests") in seen:
                continue
            seen.add(j.get("tests"))
            s = ((j.get("modes") or {}).get("full1280") or {}).get("summary") or {}
            for group, key, label in (
                    ("cat_frames", "cats_found", "cats found"),
                    ("no_cat_frames", "dog_drawn_as_cat", "dogs boxed as a cat"),
                    ("other_animals", "other_animal_drawn_as_cat", "other animals boxed as a cat")):
                r = _rate((s.get(group) or {}).get("conf0.05"), key)
                if r:
                    out.append(dict(r, label=label, tests=j.get("tests")))
    out.sort(key=lambda r: order.index(r["label"]))
    return out


def _gate_scores(model_dir):
    """The cross-validation summary of the gate's arm, when the model sits
    where the cat gate's runs put it: <cv run>/<arm>/final/<kind>/."""
    arm = model_dir.parent.parent.name
    s = ((_json(model_dir.parent.parent.parent / "summary.json") or {}).get("arms") or {}).get(arm)
    if not isinstance(s, dict):
        return []
    out = []
    for key, label in (("balanced_accuracy", "balanced accuracy"), ("cat_recall", "cats kept"),
                       ("auc_pooled", "AUC")):
        if isinstance(s.get(key), (int, float)):
            out.append({"label": label, "value": float(s[key]), "n": None, "of": None,
                        "tests": "five-fold cross-validation"})
    return out


def _stat(p):
    try:
        st = p.stat()
        return st.st_size, time.strftime("%Y-%m-%d", time.localtime(st.st_mtime))
    except OSError:
        return None, None


def _gen(cfg, s):
    """One generation, with the server-side paths under "_"."""
    store = Path(s["dir"])
    prov = _json(store / "catsweep.json") or {}
    det, gate = prov.get("detector") or {}, prov.get("gate") or {}
    local = _json(store / "catsweep_local.json") or {}
    dino = _json(Path(cfg.root) / "data" / "gate" / "catgate_cv_local.json") or {}
    swept = _json(store / "sample" / "boxes.json") or {}
    plan = _json(store / "gate" / "plan.json") or {}
    worker = Path(cfg.root) / "tools" / "catdemo" / "catdemo.py"

    wp = _in_models(cfg, det.get("weights"))
    wp = wp if wp and wp.is_file() else None
    size, when = _stat(wp) if wp else (None, None)
    inf = det.get("inference") or {}
    floor = plan.get("count_conf", det.get("count_conf"))
    py_det = local.get("sweep_python")
    d = {
        "slot": "detector", "name": det.get("name"), "available": bool(wp),
        "file": wp.name if wp else None, "bytes": size, "modified": when,
        "run": wp.parent.parent.name if wp else None,
        "sha256": det.get("weights_sha256"),
        "download_name": "%s_%s" % (wp.parent.parent.name, wp.name) if wp else None,
        "settings": {"imgsz": _imgsz(store), "conf": inf.get("conf", det.get("store_conf")),
                     "iou": inf.get("iou"), "max_det": inf.get("max_det"),
                     "classes_kept": det.get("classes_kept")},
        "scores": _detector_scores(cfg, det.get("weights_sha256")),
        "swept": {"boxes": swept.get("boxes"), "photos": swept.get("photos")} if swept else None,
        "demo": bool(wp and py_det and os.path.isfile(py_det) and worker.is_file()),
    }
    gp = _in_models(cfg, gate.get("model_dir"))
    gp = gp if gp and gp.is_dir() and (gp / "trainable.pt").is_file() else None
    gcfg = (_json(gp / "config.json") or {}) if gp else {}
    files = [gp / n for n in GATE_FILES if (gp / n).is_file()] if gp else []
    gsize, gwhen = _stat(gp / "trainable.pt") if gp else (None, None)
    py_gate = dino.get("dino_python")
    cv_name = gp.parent.parent.parent.name if gp else None
    g = {
        "slot": "gate", "name": gate.get("name"), "available": bool(gp),
        "file": "trainable.pt" if gp else None,
        "bytes": sum(f.stat().st_size for f in files) if files else None, "modified": gwhen,
        "run": "%s / %s" % (cv_name, gp.parent.parent.name) if gp else None,
        "sha256": gcfg.get("state_sha256"),
        "download_name": "%s_%s.tar" % (cv_name, gp.parent.parent.name) if gp else None,
        "settings": {"res": gcfg.get("res"), "threshold": gate.get("threshold"), "floor": floor,
                     "backbone": gcfg.get("model_id")},
        "scores": _gate_scores(gp) if gp else [],
        "swept": {"judged": swept.get("judged"), "cats": swept.get("cats")} if swept else None,
        # the gate's demo finds its boxes with this generation's detector
        "demo": bool(gp and d["demo"] and py_gate and os.path.isfile(py_gate)
                     and (Path(cfg.root) / "tools" / "catgate" / "catgate_vit.py").is_file()),
    }
    return {"key": s["key"], "label": s["label"], "created": str(prov.get("created") or "")[:10],
            "detector": d, "gate": g,
            "_": {"weights": wp, "gate_dir": gp, "gate_files": files, "py_det": py_det,
                  "py_gate": py_gate, "worker": worker, "store": store, "floor": floor}}


def _gens(cfg):
    out = [_gen(cfg, s) for s in swmod.stores(cfg) if not s["sample"]]
    out.reverse()                       # newest generation first: it is the default
    return out


def gens(cfg):
    """[{key, label, created, detector{...}, gate{...}}], newest first, as
    the browser may see it."""
    return [{k: v for k, v in g.items() if k != "_"} for g in _gens(cfg)]


def _find(cfg, key):
    return next((g for g in _gens(cfg) if g["key"] == key), None)


# ── downloads ───────────────────────────────────────────────────────────────

README = """The cat gate of the street cats sweep: the trained part of a DINOv3 ViT-L/16.

trainable.pt   the fine-tuned layers and the head (state dict)
config.json    how it was trained, its input size, and the checksums it expects

It is not a whole model. Loading it needs the frozen backbone it was trained
on, %(backbone)s, which is not in this archive
(it comes from its publisher under its own licence), and the loader in the
project's tools/catgate/catgate_vit.py, which refuses a backbone whose
checksum is not the one in config.json.

A box is a cat when the gate's score is %(threshold)s or more.
"""


def detector_file(cfg, key):
    """(path, download name) of a generation's detector weights, or None."""
    g = _find(cfg, key)
    if not g or not g["_"]["weights"]:
        return None
    return g["_"]["weights"], g["detector"]["download_name"]


def gate_tar(cfg, key):
    """(chunk generator, byte length, download name) of a generation's gate
    as an uncompressed tar, or None. Built as it is sent: the archive is
    never written to disk."""
    g = _find(cfg, key)
    if not g or not g["_"]["gate_dir"]:
        return None
    files = list(g["_"]["gate_files"])
    top = g["gate"]["download_name"][:-4]
    readme = (README % {"backbone": g["gate"]["settings"]["backbone"] or "DINOv3 ViT-L/16",
                        "threshold": "%.4f" % float(g["gate"]["settings"]["threshold"] or 0.5)}
              ).encode("utf-8")
    members = []
    info = tarfile.TarInfo(top + "/README.txt")
    info.size, info.mtime, info.mode = len(readme), int(time.time()), 0o644
    members.append((info, None, readme))
    for f in files:
        st = f.stat()
        info = tarfile.TarInfo("%s/%s" % (top, f.name))
        info.size, info.mtime, info.mode = st.st_size, int(st.st_mtime), 0o644
        members.append((info, f, None))

    def pad(n):
        return (-n) % tarfile.BLOCKSIZE

    total = sum(tarfile.BLOCKSIZE + m[0].size + pad(m[0].size) for m in members) \
        + 2 * tarfile.BLOCKSIZE

    def chunks():
        for info, path, data in members:
            yield info.tobuf(format=tarfile.GNU_FORMAT)
            sent = 0
            if path is None:
                sent = len(data)
                yield data
            else:
                with open(path, "rb") as fh:
                    while sent < info.size:
                        part = fh.read(min(1 << 20, info.size - sent))
                        if not part:
                            break
                        sent += len(part)
                        yield part
            # a file that shrank mid-send is padded out, so the archive stays the length promised
            yield b"\0" * (info.size - sent + pad(info.size))
        yield b"\0" * (2 * tarfile.BLOCKSIZE)
    return chunks(), total, g["gate"]["download_name"]


# ── demos ───────────────────────────────────────────────────────────────────

def gpu_free_mib():
    """Free memory on the card now, or None when it cannot be read."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        used, total = (int(v) for v in out.strip().splitlines()[0].split(","))
        return total - used
    except Exception:  # noqa: BLE001 -- no card, no driver, no nvidia-smi
        return None


def pick_device(stage):
    """"cuda" only when the card keeps SPARE_MIB free on top of what the
    stage may take; everything else is the CPU."""
    if os.environ.get(ENV_DEVICE, "").strip().lower() == "cpu":
        return "cpu"
    free = gpu_free_mib()
    return "cuda" if free is not None and free >= NEED_MIB[stage] + SPARE_MIB else "cpu"


def _is_picture(data):
    """Whether the bytes open as a picture, without decoding it: a model is
    not started for a file that is not one."""
    try:
        from PIL import Image
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
        return True
    except Exception:  # noqa: BLE001 -- PIL raises a dozen kinds for a bad file
        return False


class Demos:
    """The demo runs of one dashboard process: at most one at a time, the
    last few results kept in memory with their pictures."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.lock = threading.Lock()
        self.runs = OrderedDict()       # id -> run
        self.busy = None

    # the worker, behind one method so a test can stand in for it
    def _work(self, python, spec, tmp):
        """Run one stage; the worker's answer, or {"ok": False, "error"}."""
        sp = os.path.join(tmp, "spec_%s_%s.json" % (spec["stage"], spec["device"]))
        spec = dict(spec, out=sp + ".out", out_dir=tmp)
        with open(sp, "w", encoding="utf-8") as fh:
            json.dump(spec, fh)
        os.makedirs(self.cfg.train_config_dir, exist_ok=True)
        env = dict(os.environ)
        env.pop("LD_LIBRARY_PATH", None)
        env["YOLO_CONFIG_DIR"] = str(self.cfg.train_config_dir)     # never the shared settings file
        env["HF_HUB_OFFLINE"] = env["TRANSFORMERS_OFFLINE"] = "1"
        if spec["device"] == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
        try:
            with open(os.path.join(tmp, "worker.log"), "ab") as log:
                proc = subprocess.Popen(["nice", "-n", "10", python, str(spec["worker"]), sp],
                                        stdout=log, stderr=log, stdin=subprocess.DEVNULL,
                                        env=env, cwd=tmp)
                try:
                    proc.wait(timeout=STAGE_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    return {"ok": False, "error": "it took more than %d s and was stopped"
                                                  % STAGE_TIMEOUT_S}
        except OSError as e:
            return {"ok": False, "error": "the demo could not be started (%s)" % e.strerror}
        return _json(spec["out"]) or {"ok": False, "error": "the demo left without an answer"}

    def _stage(self, run, python, spec, tmp):
        """One stage on the device the card allows, and once more on the CPU
        when a GPU run fails. Returns the worker's answer."""
        device = pick_device(spec["stage"])
        with self.lock:
            run["device"] = device
        ans = self._work(python, dict(spec, device=device, mem_mib=NEED_MIB[spec["stage"]]), tmp)
        if not ans.get("ok") and device == "cuda" and not ans.get("input"):
            with self.lock:
                run["device"] = "cpu"
                run["fell_back"] = True
            ans = self._work(python, dict(spec, device="cpu"), tmp)
        return ans

    def _go(self, run, g, tmp):
        paths, cfg = g["_"], self.cfg
        outcome = {"state": "failed", "error": "the demo stopped before it finished"}
        try:
            base = {"image": os.path.join(tmp, "upload"), "worker": str(paths["worker"]),
                    "threads": max(1, min(8, (os.cpu_count() or 2) // 2))}
            d = g["detector"]["settings"]
            det = self._stage(run, paths["py_det"], dict(
                base, stage="detect", weights=str(paths["weights"]), imgsz=d["imgsz"],
                conf=d["conf"] if d["conf"] is not None else 0.05,
                iou=d["iou"] if d["iou"] is not None else 0.7,
                max_det=d["max_det"] or 300, keep=d["classes_kept"], preview=1600,
                yolo_cfg=str(cfg.train_config_dir)), tmp)
            if not det.get("ok"):
                raise RuntimeError(det.get("error") or "the detector failed")
            res = {"width": det["width"], "height": det["height"], "detections": det["detections"],
                   "devices": {"detector": det.get("device")},
                   "timing": {"detector": (det.get("timing") or {}).get("total")}}
            images = {"preview": det["preview"]}
            if run["slot"] == "gate":
                floor = float(paths["floor"] if paths["floor"] is not None else 0.0)
                picked = [i for i, x in enumerate(det["detections"]) if x["conf"] >= floor]
                res["below_floor"] = len(det["detections"]) - len(picked)
                res["not_sent"] = max(0, len(picked) - MAX_GATE_BOXES)
                picked = picked[:MAX_GATE_BOXES]
                whole = not picked
                boxes = [[0, 0, det["width"], det["height"]]] if whole \
                    else [det["detections"][i]["box"] for i in picked]
                with self.lock:
                    run["step"] = "gate"
                gate = self._stage(run, paths["py_gate"], dict(
                    base, stage="gate", model_dir=str(paths["gate_dir"]), boxes=boxes,
                    paths=[str(Path(cfg.root) / "tools" / "catgate")]), tmp)
                if not gate.get("ok"):
                    raise RuntimeError(gate.get("error") or "the gate failed")
                thr = float(g["gate"]["settings"]["threshold"] or 0.5)
                judged = []
                for n, (box, out) in enumerate(zip(boxes, gate["gate"])):
                    row = {"box": box, "det": None if whole else picked[n],
                           "conf": None if whole else det["detections"][picked[n]]["conf"],
                           "p": out["p"] if out else None,
                           "cat": bool(out and out["p"] >= thr), "crop": None}
                    if out:
                        row["crop"] = "crop%d" % n
                        images[row["crop"]] = out["crop"]
                    judged.append(row)
                res.update(gate=judged, whole=whole, threshold=thr, floor=floor)
                res["devices"]["gate"] = gate.get("device")
                res["timing"]["gate"] = (gate.get("timing") or {}).get("total")
            loaded = {}
            for name, fname in images.items():
                with open(os.path.join(tmp, os.path.basename(fname)), "rb") as fh:
                    loaded[name] = fh.read()
            res["preview"] = "preview"
            res["preview_size"] = det["preview_size"]
            outcome = {"state": "done", "result": res, "images": loaded}
        except Exception as e:  # noqa: BLE001 -- the page shows why
            outcome = {"state": "failed", "error": str(e)[:400]}
        finally:
            # The folder goes first, and the claim is dropped with the state:
            # a page that sees the run end finds nothing left behind and may
            # start the next one at once.
            shutil.rmtree(tmp, ignore_errors=True)
            with self.lock:
                run.update(outcome, ended=time.time())
                self.busy = None
                done = [k for k, r in self.runs.items() if r["state"] != "running"]
                for k in done[:-KEEP_RUNS]:
                    del self.runs[k]

    def start(self, key, slot, data):
        """(run id, None) or (None, (http status, why not))."""
        if slot not in SLOTS:
            return None, (400, "no such model")
        g = _find(self.cfg, key)
        if g is None:
            return None, (404, "no such generation")
        if not g[slot]["demo"]:
            return None, (503, "this model's demo is not set up on this machine")
        if not data:
            return None, (400, "no picture was sent")
        if len(data) > UPLOAD_MAX:
            return None, (413, "the picture is larger than %d MB" % (UPLOAD_MAX // 2 ** 20))
        if not _is_picture(data):
            return None, (400, "that file could not be read as a picture")
        with self.lock:
            if self.busy:
                return None, (409, "another demo is running: try again when it has finished")
            rid = uuid.uuid4().hex
            run = {"id": rid, "gen": key, "slot": slot, "state": "running", "step": "detector",
                   "device": None, "started": time.time(), "ended": None}
            self.runs[rid] = run
            self.busy = rid
        try:
            tmp = tempfile.mkdtemp(prefix="catdemo_")
            with open(os.path.join(tmp, "upload"), "wb") as fh:
                fh.write(data)
        except OSError as e:
            with self.lock:
                self.busy = None
                run.update(state="failed", error="the picture could not be stored (%s)" % e.strerror,
                           ended=time.time())
            return rid, None
        threading.Thread(target=self._go, args=(run, g, tmp), daemon=True).start()
        return rid, None

    def view(self, rid):
        """A run as the browser may see it, or None."""
        with self.lock:
            run = self.runs.get(rid)
            if run is None:
                return None
            out = {k: run.get(k) for k in ("id", "gen", "slot", "state", "step", "device", "error")}
            out["fell_back"] = bool(run.get("fell_back"))
            out["elapsed"] = round((run["ended"] or time.time()) - run["started"], 1)
            out["result"] = run.get("result")
            return out

    def image(self, rid, name):
        with self.lock:
            run = self.runs.get(rid)
            return (run.get("images") or {}).get(name) if run else None
