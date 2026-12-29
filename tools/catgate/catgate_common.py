"""Shared pieces of the gen-1 cat GATE build (tools/catgate).

The cat gate is the cat project's copy of the dog repo's dog-bin gate: a crop
classifier that runs on detector boxes and answers cat / not_cat. Everything
two catgate tools must agree on lives here:

  * where things are -- every path comes from tools/catdet/catdet_common
    (repo root from __file__, data dirs from the dashboard's committed
    config, machine paths from data/detect/catdet_local.json); this module
    adds only data/gate/... names derived from those;
  * the fixed decisions, each with the line of the dog repo it copies
    (pad rule, MIN_SIDE, JPEG quality, the per-(sequence, class) cap);
  * the label -> class mapping (cat vs not_cat; unsure dropped);
  * the box a human row stands for (labels.crop_box when a person redrew it,
    else tasks.x1..y2), and gate_store.cut_crops' rectangle for it;
  * small helpers shared by the build and the check (union-find, size bands,
    PSNR-free JPEG facts, subprocess runners for the cv2/PIL env).

The dog repo is never imported (read-only reference, another repo); the
rules are copied and the copies named. catdet_common is imported for its
grouping primitives (dHash, confirmed dHash pairs, capture twins,
co-captures, linked creators, ga_meta) so the two builds cannot drift.
This module never imports torch or cv2 (it runs under mp14).
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]                       # <repo>/tools/catgate/ -> <repo>
sys.path.insert(0, str(REPO / "tools" / "catdet"))
import catdet_common as C  # noqa: E402  (paths, dHash, twins, ga_meta)

# ── where things are (all derived) ──────────────────────────────────────────
GATE = C.DATA / "gate"
# The version follows catdet's (CAT_DATASET_VERSION, catdet_common.VERSION):
# catbin_vN is built on catdet_vN's manifest. Its test set is still the crops
# of the frozen catdet_test_v1.json creators; the crop list itself is recorded
# per version (catbin_test_vN.json, written once), because a later version
# holds the reserved creators' newly labelled crops too.
VERSION = C.VERSION
NAME = "catbin_v%d" % VERSION
TEST_NAME = "catbin_test_v%d" % VERSION
DATASET_DIR = GATE / NAME                    # train/, val/ only (ultralytics cls root)
TEST_DIR = GATE / TEST_NAME                  # cat/, not_cat/ -- never inside DATASET_DIR
RESERVATION = GATE / ("catbin_test_v%d.json" % VERSION)   # written once per version
CROP_CACHE = GATE / "catbin_crops_v1"        # every cut crop, <cand_id>.jpg + cut.jsonl (shared)
FRAME_CACHE = GATE / "catbin_frames_v1"      # 1280 copies of frames catdet never decoded (shared)
CATDET_MANIFEST = C.DATASET_DIR / "manifest.parquet"
CATDET_REPORT = C.DATASET_DIR / "build_report.json"
DEDUP_MAP = C.QUEUE_DIR / "dedup_map.parquet"

# ── fixed decisions ─────────────────────────────────────────────────────────
CLASSES = ("cat", "not_cat")                 # ultralytics sorts: cat=0, not_cat=1
LABEL_CLASS = {"cat": "cat", "dog": "not_cat", "not_animal": "not_cat",
               "other_animal": "not_cat"}
DROP_LABELS = frozenset({"unsure"})
# gate_store.py (dog repo tools/detect) lines 117-118:
#   PAD_FRAC, PAD_PX = 0.12, 4 / MIN_SIDE = 8 ; cut_crops() at line 556
PAD_FRAC, PAD_PX = 0.12, 4
MIN_SIDE = 8
# crop_sources.py line 151 `JPEG_Q = 95  # what audit.py writes its full/ crops at`,
# used by cut_frame() line 1419 `crop.save(tmp, 'JPEG', quality=JPEG_Q)`
JPEG_QUALITY = 95
# rebuild_crop_dataset.py line 2418 `--max-per-sequence ... default=3`, and
# build_dataset.py line 165 FAMILIES['dogbin']['max_per_sequence'] = 3
CAP_PER_SEQ_CLASS = 3
CAP_SOURCE = ("street_dogs_mp_crucial tools/detect/rebuild_crop_dataset.py:2418 "
              "--max-per-sequence default=3 (= build_dataset.py:165 FAMILIES['dogbin'])")
JPEG_SOURCE = ("street_dogs_mp_crucial tools/detect/crop_sources.py:151 JPEG_Q = 95, "
               "saved at :1419 crop.save(tmp, 'JPEG', quality=JPEG_Q)")
SAME_BOX_IOU = 0.5           # crop_sources.LS_IOU / dedup_rows step 1: one box at IoU >= 0.5
SPLIT_SEED = 0
CAP_SEED = 0
VAL_FRAC = 0.15              # of the cats AND of the not_cats of the unconstrained groups
DEDUP_SEED = 0
RECUT_SEED = 0               # order of a --recut-sample subset (full mode re-cuts every crop)
# gate-local grouping edges on top of catdet's (catdet_common is left alone so
# catdet_v1 stays as built). Each closes a train/val leak the audit found:
#   tz co-capture: one capture uploaded under two accounts whose clocks differ by
#     a whole time-zone offset (a multiple of 15 min): different creators, both
#     geotagged, <= TZ_METRES apart, |dt| <= TZ_MAX_SECONDS and dt within
#     TZ_TOL_SECONDS of a multiple of TZ_STEP_SECONDS (dt ~ 0 is the ordinary
#     co-capture). These pairs also link creators, like co-captures.
#   revisit: the same creator back at the same spot minutes later in another
#     sequence (outside catdet's 60 s twin window): both geotagged,
#     <= REVISIT_METRES and <= REVISIT_SECONDS.
#   same-creator crop near-duplicate: crop dHash-64 <= CROP_SAME_CREATOR_DHASH
#     WITHOUT the 256-bit confirmation when both crops' frames share a creator
#     (a fixed camera-rig artifact recurring across sequences; the confirmation
#     was calibrated on whole frames and hides these).
TZ_STEP_SECONDS = 900
TZ_TOL_SECONDS = 2           # = catdet COCAP_SECONDS
TZ_MAX_SECONDS = 50 * 3600
TZ_METRES = 30.0             # = catdet COCAP_METRES
REVISIT_SECONDS = 600
REVISIT_METRES = 10.0
CROP_SAME_CREATOR_DHASH = 4  # = catdet TWIN_DHASH, unconfirmed
# the reservation's rule text (compared by the check)
RESERVATION_RULE = ("every human crop of a reserved catdet test creator (data/detect/catdet_test_v1.json) "
                    "that survives the crop-level rules; groups touching a reserved creator (or a creator "
                    "co-capture-linked to one) give their other creators' crops to no split; not capped")
# drop reasons decided per crop (box, label, frame, bytes) -- everything else is a split decision
CROP_LEVEL_REASONS = ("unsure", "bad_crop_box", "degenerate_box", "frame_unreadable",
                      "frame_size_mismatch", "below_min_side", "no_creator", "seq_mismatch",
                      "same_box_unsure", "same_box_label_conflict", "same_box_duplicate",
                      "same_bytes_label_conflict", "same_bytes_duplicate")
GATE_LOCAL = GATE / "catgate_local.json"     # machine paths: dog gate_store.py, cls weights + sha
# rebuild_crop_dataset.py SIZE_BANDS (crop short side, (lo, hi] px)
SIZE_BANDS = ((None, 64, "<=64"), (64, 96, "64-96"), (96, 128, "96-128"),
              (128, 192, "128-192"), (192, None, ">192"))
ULTRALYTICS_CACHE_FILES = frozenset({"train.cache", "val.cache"})   # ultralytics writes these

SPLITS = ("train", "val", "test")


def size_band(short):
    for lo, hi, name in SIZE_BANDS:
        if (lo is None or short > lo) and (hi is None or short <= hi):
            return name
    return SIZE_BANDS[-1][2]


def hkey(seed, key):
    return C.hkey(seed, key)


def parse_box(x1, y1, x2, y2, crop_box):
    """(box, source): the human-corrected crop_box when present and valid,
    else the task box. Raises ValueError on a crop_box that is not a box."""
    if crop_box:
        d = json.loads(crop_box)
        return (float(d["x1"]), float(d["y1"]), float(d["x2"]), float(d["y2"])), "crop_box"
    return (float(x1), float(y1), float(x2), float(y2)), "tasks"


def cut_rect(w, h, box):
    """gate_store.cut_crops' rectangle for one box on a w x h frame, or None
    under MIN_SIDE. The store hands cut_crops float32 boxes and it truncates
    with int(); the same float32 round trip is applied here."""
    import struct
    f32 = [struct.unpack("f", struct.pack("f", float(v)))[0] for v in box]
    x1, y1, x2, y2 = (int(v) for v in f32)
    pad = int(PAD_FRAC * max(x2 - x1, y2 - y1)) + PAD_PX
    a, b = max(0, x1 - pad), max(0, y1 - pad)
    c, d = min(w, x2 + pad), min(h, y2 + pad)
    if c - a < MIN_SIDE or d - b < MIN_SIDE:
        return None
    return (a, b, c, d)


def iou(a, b):
    return C.iou(a, b)


class UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if rb < ra:
                ra, rb = rb, ra
            self.p[rb] = ra
            return True
        return False


def labels_digest(rows):
    """sha256 over the human rows a build read (cand_id, label, source, task
    type, crop_box, box): labels.sqlite is a live WAL database, so its file
    hash says nothing; this says which labels a build saw."""
    h = hashlib.sha256()
    for r in sorted(rows, key=lambda r: r["cand_id"]):
        h.update(json.dumps([r["cand_id"], r["label"], r["label_source"], r["task_type"],
                             r["crop_box"], r["x1"], r["y1"], r["x2"], r["y2"]]).encode())
        h.update(b"\n")
    return h.hexdigest()


def cv2_python():
    return C.local_config()["cv2_python"]


def run_env_script(script, jobs_doc, workers, tag):
    """Run a tools/catgate script under the cv2/PIL interpreter (the dogdet
    env, the one the cat gate's production gate_store will run in) on a job
    file; return the parsed JSON lines."""
    import tempfile
    GATE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".%s_" % tag, dir=str(GATE)) as td:
        jobs, out = Path(td) / "jobs.json", Path(td) / "out.jsonl"
        jobs.write_text(json.dumps(jobs_doc))
        rc = subprocess.call([cv2_python(), "-I", str(HERE / script), str(jobs), str(out),
                              "--workers", str(workers)])
        rows = [json.loads(ln) for ln in out.read_text().splitlines()] if out.exists() else []
    return rc, rows


def env_pillow_version():
    try:
        return subprocess.run([cv2_python(), "-I", "-c", "import PIL; print(PIL.__version__)"],
                              capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def env_fingerprint():
    """Pillow + libjpeg of the cv2_python env (the env that cuts the crops and
    the env the cat gate's gate_store will decode with)."""
    code = ("import json, PIL, PIL.features as f; print(json.dumps({'pillow': PIL.__version__, "
            "'libjpeg': f.version('jpg'), 'libjpeg_turbo': bool(f.check_feature('libjpeg_turbo'))}))")
    try:
        out = subprocess.run([cv2_python(), "-I", "-c", code], capture_output=True, text=True,
                             timeout=120).stdout.strip()
        return json.loads(out)
    except Exception:  # noqa: BLE001
        return None


def gate_local():
    """data/gate/catgate_local.json (gitignored): dog_gate_store, cls_weights,
    cls_weights_sha256."""
    try:
        with open(GATE_LOCAL) as fh:
            d = json.load(fh)
    except (OSError, ValueError) as exc:
        raise SystemExit("%s unreadable (%s); it names dog_gate_store, cls_weights and "
                         "cls_weights_sha256 (see tools/catgate/README.md)" % (GATE_LOCAL, exc))
    for k in ("dog_gate_store", "cls_weights", "cls_weights_sha256"):
        if not d.get(k):
            raise SystemExit("%s lacks %r" % (GATE_LOCAL, k))
    return d


GATE_STORE_FUNCS = ("cut_crops", "cut_crops_rects", "_cut", "read_frame")
GATE_STORE_CONSTS = ("PAD_FRAC", "PAD_PX", "MIN_SIDE")


def gate_store_fingerprint(path):
    """What the cat gate copies from the dog repo's gate_store.py, read as TEXT
    (ast, never imported): sha256 of the source of each copied function and
    the values of the framing constants, plus a behavioural test -- the dog
    file's own cut_crops_rects, exec'd alone with its constants, must give
    cut_rect()'s rectangle on a fixed set of boxes. Returns a dict, or raises
    OSError / ValueError."""
    import ast
    src = Path(path).read_text()
    tree = ast.parse(src)
    funcs, consts = {}, {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in GATE_STORE_FUNCS:
            funcs[node.name] = hashlib.sha256(ast.get_source_segment(src, node).encode()).hexdigest()
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                names = ([tgt] if isinstance(tgt, ast.Name) else
                         list(tgt.elts) if isinstance(tgt, ast.Tuple) else [])
                vals = ([node.value] if isinstance(tgt, ast.Name) else
                        list(node.value.elts) if isinstance(node.value, ast.Tuple) else [])
                for n, v in zip(names, vals):
                    if isinstance(n, ast.Name) and n.id in GATE_STORE_CONSTS:
                        consts[n.id] = ast.literal_eval(v)
    missing = [f for f in GATE_STORE_FUNCS if f not in funcs] + [c for c in GATE_STORE_CONSTS if c not in consts]
    if missing:
        raise ValueError("gate_store.py lacks %s" % missing)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "cut_crops_rects")
    ns = dict(consts)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)  # noqa: S102
    import random
    rnd = random.Random(0)
    disagree = 0
    for k in range(2000):
        w, h = rnd.choice([(640, 480), (4000, 3000), (8000, 4000), (5760, 2880)])
        x1, y1 = rnd.uniform(-5, w), rnd.uniform(-5, h)
        box = (x1, y1, x1 + rnd.uniform(0, 600) ** rnd.choice([0.5, 1.0]), y1 + rnd.uniform(0, 600))
        f32 = [struct_f32(v) for v in box]
        got = ns["cut_crops_rects"](w, h, [(0,) + tuple(f32)])
        theirs = got[0][1] if got else None
        if theirs != cut_rect(w, h, box):
            disagree += 1
    return {"path_name": Path(path).name, "func_sha256": funcs, "consts": consts,
            "rect_rule_disagreements_of_2000": disagree}


def struct_f32(v):
    import struct
    return struct.unpack("f", struct.pack("f", float(v)))[0]


def tz_co_captures(items):
    """[(a, b)] a < b: frames of two DIFFERENT creators, both geotagged, <=
    TZ_METRES apart, |dt| <= TZ_MAX_SECONDS and dt within TZ_TOL_SECONDS of a
    multiple of TZ_STEP_SECONDS (one capture, two accounts, clocks a time-zone
    offset apart; dt ~ 0 is the ordinary co-capture). items: [(key, {creator,
    ts, lon, lat})]. Bucketed by ts mod TZ_STEP_SECONDS."""
    nb = int(TZ_STEP_SECONDS // TZ_TOL_SECONDS)
    buckets = [[] for _ in range(nb)]
    for node, cap in items:
        if not cap or cap.get("ts") is None or cap.get("lon") is None or cap.get("lat") is None \
                or not cap.get("creator"):
            continue
        t = float(cap["ts"])
        buckets[int((t % TZ_STEP_SECONDS) // TZ_TOL_SECONDS) % nb].append((node, cap, t))
    deg = TZ_METRES / 111000.0
    out = set()
    for b in range(nb):
        lst = buckets[b]
        cand = lst + buckets[(b + 1) % nb]
        for i in range(len(lst)):
            ni, ci, ti = lst[i]
            for nj, cj, tj in cand[i + 1:]:
                if ni == nj or ci["creator"] == cj["creator"]:
                    continue
                if abs(ci["lat"] - cj["lat"]) > deg:
                    continue
                dt = abs(ti - tj)
                if dt > TZ_MAX_SECONDS or abs(dt - round(dt / TZ_STEP_SECONDS) * TZ_STEP_SECONDS) > TZ_TOL_SECONDS:
                    continue
                if C._metres(ci, cj) <= TZ_METRES:
                    out.add((ni, nj) if ni < nj else (nj, ni))
    return sorted(out)


def revisits(items):
    """[(a, b)] a < b: frames of the SAME creator, both geotagged, <=
    REVISIT_METRES apart and <= REVISIT_SECONDS apart. items as tz_co_captures."""
    by = {}
    for node, cap in items:
        if not cap or cap.get("ts") is None or cap.get("lon") is None or cap.get("lat") is None \
                or not cap.get("creator"):
            continue
        by.setdefault(cap["creator"], []).append((float(cap["ts"]), node, cap))
    out = set()
    for lst in by.values():
        lst.sort(key=lambda x: (x[0], str(x[1])))
        for k in range(len(lst)):
            t, ni, ci = lst[k]
            for k2 in range(k + 1, len(lst)):
                t2, nj, cj = lst[k2]
                if t2 - t > REVISIT_SECONDS:
                    break
                if ni != nj and C._metres(ci, cj) <= REVISIT_METRES:
                    out.add((ni, nj) if ni < nj else (nj, ni))
    return sorted(out)


def frame_copy_path(iid, catdet_ok):
    """The 1280 copy a frame's dHash is taken from: catdet's own cache copy
    when catdet decoded it, else this build's FRAME_CACHE copy (same decode,
    decode_frames.py)."""
    if iid in catdet_ok:
        return C.CACHE_DIR / ("%d.jpg" % iid)
    return FRAME_CACHE / ("%d.jpg" % iid)


def catdet_decoded():
    """{image_id} catdet decoded without error (catdet_cache_v1/decode.jsonl,
    last line wins), whose copy exists. Read only."""
    ok = {}
    p = C.CACHE_DIR / "decode.jsonl"
    if p.exists():
        with open(p) as fh:
            for ln in fh:
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue
                ok[int(r["image_id"])] = "error" not in r
    return {i for i, good in ok.items() if good and (C.CACHE_DIR / ("%d.jpg" % i)).exists()}


def stat_key(p):
    st = os.stat(p)
    return (str(p), st.st_ino, st.st_mtime_ns, st.st_size)
