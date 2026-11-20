"""Shared, torch-free pieces of the cat-gate cross-validation (tools/catgate/cv).

The CV compares cat-gate classifiers (YOLO vs fine-tuned DINOv3 vs SigLIP
zero-shot vs an ensemble) on the human-labelled catbin_v1 train+val pool with
creator-grouped folds; the spent test set catbin_test_v1 is never in the pool.
Everything two cv tools must agree on lives here:

  * where things are -- every path is derived from tools/catgate/catgate_common
    (repo root from __file__, data dirs from the dashboard's committed config)
    or from the gitignored data/gate/catgate_cv_local.json (the DINOv3
    interpreter); nothing here names an absolute path;
  * the pool (catbin_v1 manifest rows with split train/val) and the box each
    crop stands for (labels.sqlite, read-only, the catgate rule);
  * the fold rule (make_folds) and the inner-val rule (inner_val), with the
    CV's own extra creator link, the NEAR-CAPTURE edge (two creators' frames
    <= NEAR_SECONDS and <= NEAR_METRES apart: a street both drove that
    minute, possibly the same animal), which catgate's manifest group lacks;
  * folds.json reading / hashing; the pre-registration file
    (preregistration.json: sha256 of the README and the analysis code);
  * the threshold rule and metrics -- imported from score_catgate (the
    pre-registered catgate scoring), never re-written;
  * OOF file reading.

Runs under mp14 (numpy, pyarrow, duckdb); never imports torch or cv2.
"""
import hashlib
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import catgate_common as G  # noqa: E402

C = G.C
NAME = "catgate_cv_v1"
OUT = C.RUNS_DIR / NAME                        # gitignored (models/)
FOLDS = OUT / "folds.json"
PAD050_DIR = OUT / "crops" / "pad050"           # pad050 crop cache (q95, leash precedent)
CV_LOCAL = G.GATE / "catgate_cv_local.json"     # machine-local: dino_python
README = HERE / "README.md"
PREREG = OUT / "preregistration.json"           # written once by preregister.py (mode 444)

K_FOLDS = 5
FOLD_SEED = 0
INNER_FRAC = 0.15
INNER_TOL = 1.10            # an inner-val component may not push a class past 1.10 x its target
ARMS = ("yolo", "dino_gate", "dino_pad050", "siglip")
DERIVED_ARMS = ("ens",)
ROLE_TRAIN, ROLE_IV, ROLE_OUT, ROLE_TEST = "train", "inner_val", "outer", "test"
INNER_TAGS = tuple(str(k) for k in range(K_FOLDS)) + ("final",)
NEAR_SECONDS = 120          # near-capture edge (CV only): different creators, |dt| <= 120 s ...
NEAR_METRES = 50.0          # ... and <= 50 m (catdet co_captures with wider limits)
# the files the pre-registration pins: ANALYSIS = what turns OOF files into the
# decision (summarize_cv refuses on a mismatch); PIPELINE = what produces the OOF
# files (run_cv refuses a real run on a mismatch; summary.json records both)
PREREG_ANALYSIS = ("tools/catgate/cv/README.md", "tools/catgate/cv/summarize_cv.py", "tools/catgate/cv/cv_common.py",
                   "tools/catgate/score_catgate.py")
PREREG_PIPELINE = ("tools/catgate/cv/make_folds.py", "tools/catgate/cv/check_cv_folds.py",
                   "tools/catgate/cv/run_cv.py", "tools/catgate/cv/dino_ft.py", "tools/catgate/cv/cut_pad050.py",
                   "tools/catgate/predict_catgate.py", "tools/catgate/cut_crops.py",
                   "tools/catgate/train_catgate.py")


def hkey(seed, key):
    return C.hkey(seed, key)


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def cv_local():
    """data/gate/catgate_cv_local.json (gitignored): dino_python (the env with
    torch + transformers + the cached DINOv3 weights)."""
    try:
        with open(CV_LOCAL) as fh:
            d = json.load(fh)
    except (OSError, ValueError) as exc:
        raise SystemExit("%s unreadable (%s); it names dino_python (see tools/catgate/cv/README.md)"
                         % (CV_LOCAL, exc))
    if not d.get("dino_python"):
        raise SystemExit("%s lacks 'dino_python'" % CV_LOCAL)
    return d


# ── the pool ────────────────────────────────────────────────────────────────
def load_manifest():
    import pyarrow.parquet as pq
    return pq.read_table(str(G.DATASET_DIR / "manifest.parquet")).to_pylist()


def load_test_manifest():
    import pyarrow.parquet as pq
    return pq.read_table(str(G.TEST_DIR / "manifest.parquet")).to_pylist()


def pool_rows(man=None):
    """catbin_v1 train+val rows (the CV pool), sorted by cand_id."""
    man = load_manifest() if man is None else man
    rows = [r for r in man if r["split"] in ("train", "val")]
    return sorted(rows, key=lambda r: r["cand_id"])


def db_boxes(cand_ids):
    """{cand_id: (box, source_pool)} from labels.sqlite (read-only), the box by
    the catgate rule (crop_box when a person redrew it, else tasks x1..y2)."""
    con = sqlite3.connect("file:%s?mode=ro" % C.LABELS_DB, uri=True)
    want = set(cand_ids)
    out = {}
    for c, cb, x1, y1, x2, y2, pool in con.execute(
            "SELECT l.cand_id, l.crop_box, t.x1, t.y1, t.x2, t.y2, t.source_pool FROM labels l "
            "JOIN tasks t ON t.cand_id = l.cand_id"):
        if c in want:
            out[c] = (G.parse_box(x1, y1, x2, y2, cb)[0], pool)
    con.close()
    return out


def siglip_scores(cand_ids):
    """{cand_id: tasks.siglip_cat} (read-only). Zero-shot SigLIP p(cat) computed
    on the REVIEW crop (tasks.crop_path framing), not the gate crop."""
    con = sqlite3.connect("file:%s?mode=ro" % C.LABELS_DB, uri=True)
    want = set(cand_ids)
    out = {c: s for c, s in con.execute("SELECT cand_id, siglip_cat FROM tasks") if c in want}
    con.close()
    return out


def item_of(r, base):
    """The fields every arm and the summary need for one manifest row."""
    return {"cand_id": r["cand_id"], "y": int(r["class"] == "cat"), "label": r["label"],
            "creator": r["creator"], "group": r["group"], "seq": r["seq"], "image_id": r["image_id"],
            "size_band": r["size_band"], "short_side": r["short_side"], "frame_path": r["frame_path"],
            "box": [r["x1"], r["y1"], r["x2"], r["y2"]],   # the frozen manifest box (never the live DB)
            "frame_w": r["frame_w"], "frame_h": r["frame_h"], "file": str(base / r["file"]),
            "gate_crop": str(G.CROP_CACHE / ("%s.jpg" % r["cand_id"])),
            "pad050_crop": str(PAD050_DIR / ("%s.jpg" % r["cand_id"]))}


# ── folds ───────────────────────────────────────────────────────────────────
def capture_items(rows):
    """[(image_id, {creator, ts, lon, lat})] once per frame, from manifest rows
    (frames without a finite ts / lon / lat are left out: they never pair)."""
    import math
    out = {}
    for r in rows:
        ts, lon, lat = r.get("ts"), r.get("lon"), r.get("lat")
        if any(v is None or not math.isfinite(float(v)) for v in (ts, lon, lat)) or not r.get("creator"):
            continue
        out.setdefault(int(r["image_id"]), {"creator": r["creator"], "ts": float(ts), "lon": float(lon),
                                            "lat": float(lat)})
    return sorted(out.items())


def near_captures(capi):
    """[(a, b)] frames of two DIFFERENT creators <= NEAR_SECONDS and <=
    NEAR_METRES apart (catdet_common.co_captures with the CV's wider limits;
    a superset of the 2 s / 30 m co-captures)."""
    return C.co_captures(capi, seconds=NEAR_SECONDS, metres=NEAR_METRES)


def components(rows):
    """Connected components of the bipartite creator <-> group graph over the
    pool, plus creator <-> creator near-capture links between pool frames.
    -> {comp_key: [rows]}; comp_key = 'c:' + the smallest creator id."""
    uf = G.UF()
    for r in rows:
        uf.union("c:" + r["creator"], "g:" + r["group"])
    cap = dict(capture_items(rows))
    for a, b in near_captures(sorted(cap.items())):
        uf.union("c:" + cap[a]["creator"], "c:" + cap[b]["creator"])
    by = defaultdict(list)
    for r in rows:
        by[uf.find("c:" + r["creator"])].append(r)
    out = {}
    for v in by.values():
        key = "c:" + min((r["creator"] for r in v), key=lambda s: (len(s), s))
        out[key] = v
    return out


def _counts(v):
    nc = sum(1 for r in v if r["class"] == "cat")
    return nc, len(v) - nc


def assign_outer(comps, k=K_FOLDS, seed=FOLD_SEED):
    """Components -> folds. Order: size descending, ties by sha256(seed:comp)
    (largest-first so the one giant component cannot land on a fold that is
    already full). Each component goes to the fold that minimises
        sum_f (cats_f/T_cat - 1/k)^2 + (not_cats_f/T_nc - 1/k)^2
    after placing it (ties -> lower fold index)."""
    tc = sum(_counts(v)[0] for v in comps.values())
    tn = sum(_counts(v)[1] for v in comps.values())
    order = sorted(comps, key=lambda c: (-len(comps[c]), hkey(seed, c)))
    cats, ncs = [0] * k, [0] * k
    fold_of = {}
    for c in order:
        a, b = _counts(comps[c])
        best = None
        for f in range(k):
            obj = 0.0
            for g in range(k):
                ca, cb = cats[g] + (a if g == f else 0), ncs[g] + (b if g == f else 0)
                obj += (ca / tc - 1 / k) ** 2 + (cb / tn - 1 / k) ** 2
            key = (round(obj, 12), f)
            if best is None or key < best[0]:
                best = (key, f)
        f = best[1]
        fold_of[c] = f
        cats[f] += a
        ncs[f] += b
    return fold_of


def inner_val(comps, members, tag, seed=FOLD_SEED, frac=INNER_FRAC, tol=INNER_TOL):
    """Carve an inner val out of the components `members` (whole components
    only). One pass over them in sha256(seed:'inner:<tag>:' + comp) order:
    take a component iff it pushes neither class past tol x frac of the
    part's cats / not_cats AND it lowers
        (cats_iv/T_cat - frac)^2 + (not_cats_iv/T_nc - frac)^2.
    -> set of comp keys."""
    tc = sum(_counts(comps[c])[0] for c in members)
    tn = sum(_counts(comps[c])[1] for c in members)
    order = sorted(members, key=lambda c: hkey(seed, "inner:%s:%s" % (tag, c)))
    got_c = got_n = 0
    out = set()

    def obj(x, y):
        return (x / tc - frac) ** 2 + (y / tn - frac) ** 2
    for c in order:
        a, b = _counts(comps[c])
        if got_c + a > tol * frac * tc or got_n + b > tol * frac * tn:
            continue
        if obj(got_c + a, got_n + b) < obj(got_c, got_n):
            out.add(c)
            got_c += a
            got_n += b
    return out


def make_folds(rows):
    """The whole fold document (deterministic in the pool rows)."""
    comps = components(rows)
    fold_of = assign_outer(comps)
    comp_of = {r["cand_id"]: c for c, v in comps.items() for r in v}
    inner = {}
    for f in range(K_FOLDS):
        members = [c for c in comps if fold_of[c] != f]
        iv = inner_val(comps, members, str(f))
        inner[str(f)] = sorted(r["cand_id"] for c in iv for r in comps[c])
    iv = inner_val(comps, list(comps), "final")
    inner["final"] = sorted(r["cand_id"] for c in iv for r in comps[c])
    items = [[r["cand_id"], fold_of[comp_of[r["cand_id"]]], comp_of[r["cand_id"]]] for r in rows]
    return {"items": items, "inner_val": inner}


def fold_stats(rows, doc):
    """Per-fold counts for the report (outer folds and inner splits)."""
    by = {r["cand_id"]: r for r in rows}
    fold = {c: f for c, f, _ in doc["items"]}
    comp = {c: k for c, _, k in doc["items"]}
    out = {"folds": {}, "inner": {}}
    for f in range(K_FOLDS):
        v = [by[c] for c in by if fold[c] == f]
        cr = Counter(r["class"] for r in v)
        out["folds"][str(f)] = {
            "crops": len(v), "cat": cr["cat"], "not_cat": cr["not_cat"],
            "dog": sum(1 for r in v if r["label"] == "dog"),
            "creators": len({r["creator"] for r in v}), "components": len({comp[r["cand_id"]] for r in v}),
            "groups": len({r["group"] for r in v}), "le64_cat": sum(1 for r in v if r["class"] == "cat"
                                                                    and r["size_band"] == "<=64")}
    for tag, ivs in doc["inner_val"].items():
        ivs = set(ivs)
        part = [r for r in rows if tag == "final" or fold[r["cand_id"]] != int(tag)]
        tr = [r for r in part if r["cand_id"] not in ivs]
        iv = [r for r in part if r["cand_id"] in ivs]
        pc = sum(1 for r in part if r["class"] == "cat")
        pn = len(part) - pc
        ic = sum(1 for r in iv if r["class"] == "cat")
        out["inner"][tag] = {"train": len(tr), "train_cat": sum(1 for r in tr if r["class"] == "cat"),
                             "inner_val": len(iv), "inner_val_cat": ic, "inner_val_not_cat": len(iv) - ic,
                             "inner_val_share_cat": round(ic / pc, 4) if pc else None,
                             "inner_val_share_not_cat": round((len(iv) - ic) / pn, 4) if pn else None,
                             "inner_val_creators": len({r["creator"] for r in iv}),
                             "inner_val_components": len({comp[r["cand_id"]] for r in iv})}
    sizes = Counter(comp.values())
    big = max(sizes.items(), key=lambda kv: kv[1])
    bigrows = [by[c] for c in by if comp[c] == big[0]]
    tc = sum(1 for r in rows if r["class"] == "cat")
    out["components"] = {"n": len(sizes), "largest": {"key": big[0], "crops": big[1],
                                                      "share_crops": round(big[1] / len(rows), 4),
                                                      "cat": sum(1 for r in bigrows if r["class"] == "cat"),
                                                      "share_cats": round(sum(1 for r in bigrows if r["class"] == "cat")
                                                                          / tc, 4),
                                                      "creators": len({r["creator"] for r in bigrows}),
                                                      "fold": fold[bigrows[0]["cand_id"]]},
                         "top10_sizes": sorted(sizes.values(), reverse=True)[:10]}
    return out


def read_folds():
    """(doc, sha256 of the file bytes)."""
    b = FOLDS.read_bytes()
    return json.loads(b), sha256_bytes(b)


def readme_folds_sha():
    """The folds.json sha256 the pre-registration (README.md) records, or None."""
    import re
    try:
        m = re.search(r"folds\.json sha256: `([0-9a-f]{64})`", README.read_text())
    except OSError:
        return None
    return m.group(1) if m else None


def partitions(doc, tag):
    """{cand_id: role} for one CV fold ('0'..'4') or 'final' (pool only)."""
    if tag not in INNER_TAGS or tag not in doc.get("inner_val", {}):
        raise ValueError("folds.json has no inner val %r" % tag)
    ivs = set(doc["inner_val"][tag])
    out = {}
    for c, f, _ in doc["items"]:
        if tag != "final" and f == int(tag):
            out[c] = ROLE_OUT
        else:
            out[c] = ROLE_IV if c in ivs else ROLE_TRAIN
    return out


# ── the pre-registration (preregistration.json) ─────────────────────────────
def prereg_hashes(files):
    return {f: C.sha256_file(G.REPO / f) for f in files}


def read_prereg():
    """(doc or None, sha256 of the file bytes or None)."""
    try:
        b = PREREG.read_bytes()
    except OSError:
        return None, None
    return json.loads(b), sha256_bytes(b)


def prereg_mismatch(kind):
    """[(file, pinned, now)] for the pinned files of kind 'analysis' /
    'pipeline' whose sha256 differs now; None when there is no
    preregistration.json."""
    doc, _ = read_prereg()
    if doc is None:
        return None
    pinned = doc[kind]
    now = prereg_hashes(sorted(pinned))
    return [(f, pinned[f], now[f]) for f in sorted(pinned) if pinned[f] != now[f]]


# ── metrics (the pre-registered catgate scoring, imported) ─────────────────
def score_module():
    import score_catgate as SC   # tools/catgate (on sys.path via catgate_common's dir)
    return SC


def choose_threshold(y, p):
    """score_catgate.choose_threshold: max BA over unique p + 0.5; ties ->
    closest to 0.5, then smaller. -> (t, ba, n_candidates)."""
    return score_module().choose_threshold(y, p)


def ecdf_rank(ref, x):
    """Mid-rank percentile of x against the reference scores `ref`:
    (#ref < x + 0.5 #ref == x) / len(ref)."""
    import numpy as np
    ref = np.sort(np.asarray(ref, dtype=float))
    x = np.asarray(x, dtype=float)
    lo = np.searchsorted(ref, x, side="left")
    hi = np.searchsorted(ref, x, side="right")
    return (lo + 0.5 * (hi - lo)) / len(ref)


def read_oof(path):
    rows = []
    with open(path) as fh:
        for ln in fh:
            rows.append(json.loads(ln))
    return rows


def code_sha(files):
    h = hashlib.sha256()
    for f in files:
        p = Path(f)
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()
