"""A random sample of a sweep store's boxes, for the Sweep sample tab.

tools/catsweep/catsample.py writes, into a sweep store,

    sample/boxes.arrow   one row per distinct box: image_id, det_idx, conf,
                         x1, y1, x2, y2, pair, iso, p_cat, verdict
    sample/boxes.json    what was indexed; the (cell, drive, region) behind
                         each `pair` and the country behind each `iso`

A store that has both is offered on /sweep/sample. The .arrow file is
uncompressed with no nulls, so it is mapped into memory rather than read:
two million boxes cost this process a few pages, not a few hundred megabytes,
and a filter is one pass over a mapped column.

verdict: 0 the gate never saw the box, 1 cat, 2 not a cat, 3 the gate could
not judge it. p_cat is NaN unless the verdict is 1 or 2. iso 0 is a photo
with no country.

The browser asks for a picture by store and row number. The row is looked up
here, so the only frames that can be asked for are the ones in the index, and
no path is ever sent out. A row number is only good for the index it was
issued from: the reply carries the index's stamp and the picture route
refuses another.

numpy and pyarrow are imported lazily, as in sweep.py.
"""
import json
import random
import threading
from pathlib import Path

from . import sweep as swmod

KINDS = ("cats", "not_cats", "judged", "all", "unjudged")
SORTS = ("random", "det_desc", "det_asc", "gate_desc", "gate_asc")
SIZES = (24, 48, 96, 192)
VERDICT = ("none", "cat", "not_cat", "error")
COLUMNS = ("image_id", "det_idx", "conf", "x1", "y1", "x2", "y2", "pair", "iso", "p_cat", "verdict")

_lock = threading.Lock()
_open = {}      # str(arrow path) -> (mtime_ns, index)


def _files(store_dir):
    d = Path(store_dir) / "sample"
    return d / "boxes.arrow", d / "boxes.json"


def _info(store_dir):
    """The store's boxes.json, or None when the store is not indexed."""
    arrow, info = _files(store_dir)
    if not arrow.is_file():
        return None
    try:
        j = json.loads(info.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    ok = isinstance(j, dict) and isinstance(j.get("pairs"), list) \
        and isinstance(j.get("countries"), list) and "boxes" in j
    return j if ok else None


def _stale(store_dir, arrow):
    """True when the sweep or the gate wrote after the index was built."""
    try:
        built = arrow.stat().st_mtime
    except OSError:
        return False
    for p in (Path(store_dir) / "status.json", Path(store_dir) / "gate" / "progress.json",
              Path(store_dir) / "gate" / "plan.json"):
        try:
            if p.stat().st_mtime > built:
                return True
        except OSError:
            continue
    return False


def sources(cfg):
    """[{key, label, title, boxes, judged, cats, built}] of the indexed
    stores, newest generation first. A sample store is not offered: its boxes
    are a slice of a full store's."""
    out = []
    for s in swmod.stores(cfg):
        if s["sample"]:
            continue
        info = _info(s["dir"])
        if not info:
            continue
        out.append({"key": s["key"], "label": s["label"], "title": s["title"],
                    "boxes": int(info.get("boxes") or 0), "judged": int(info.get("judged") or 0),
                    "cats": int(info.get("cats") or 0), "built": info.get("built")})
    out.reverse()
    return out


def _load(store_dir):
    """{cols, info, stamp} for a store's index, mapped once and again when
    the file is replaced. None when the two files do not belong together
    (the moment between a rebuild's two renames)."""
    import pyarrow as pa

    arrow, _ = _files(store_dir)
    try:
        mtime = arrow.stat().st_mtime_ns
    except OSError:
        return None
    with _lock:
        hit = _open.get(str(arrow))
        if hit and hit[0] == mtime:
            return hit[1]
    info = _info(store_dir)
    if not info:
        return None
    try:
        src = pa.memory_map(str(arrow), "r")
        t = pa.ipc.open_file(src).read_all()
    except (OSError, pa.ArrowInvalid):
        return None
    if t.num_rows != int(info["boxes"]) or any(c not in t.column_names for c in COLUMNS):
        return None
    cols = {}
    for name in COLUMNS:
        c = t.column(name)
        a = c.chunk(0) if c.num_chunks == 1 else c.combine_chunks()
        cols[name] = a.to_numpy(zero_copy_only=False)
    # the table and the map stay referenced: the arrays are views of them
    idx = {"cols": cols, "info": info, "stamp": str(mtime), "keep": (src, t)}
    with _lock:
        _open[str(arrow)] = (mtime, idx)
    return idx


def _unit(v):
    """A score typed into a filter: a number in 0..1, else None."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if f != f:
        return None
    return min(1.0, max(0.0, f))


def _store(cfg, key):
    return next((s for s in swmod.stores(cfg) if s["key"] == key and not s["sample"]), None)


def sample(cfg, key=None, kind=None, det_lo=None, det_hi=None, gate_lo=None, gate_hi=None,
           country=None, sort=None, n=None, seed=None):
    """One random sample. None when ``key`` names a store that is not
    indexed; with no key, the newest indexed store.

    The sample is drawn first and sorted second: sorting by score orders the
    boxes drawn, it does not pick the highest-scoring boxes of the store.
    The same seed and filters draw the same boxes."""
    import numpy as np

    rows = sources(cfg)
    reply = {"sources": rows, "kinds": list(KINDS), "sorts": list(SORTS), "sizes": list(SIZES)}
    row = next((r for r in rows if r["key"] == key), None)
    if row is None and key:
        return None
    if not rows:
        return dict(reply, store=None, items=[], total=0, countries=[], info=None)
    row = row or rows[0]
    store = _store(cfg, row["key"])
    idx = _load(store["dir"]) if store else None
    if idx is None:
        return dict(reply, store=row["key"], items=[], total=0, countries=[], info=None,
                    rebuilding=True)
    c, info = idx["cols"], idx["info"]

    kind = kind if kind in KINDS else "cats"
    sort = sort if sort in SORTS else "random"
    try:
        n = int(n)
    except (TypeError, ValueError):
        n = 48
    n = min(SIZES, key=lambda s: abs(s - n))
    det_lo, det_hi, gate_lo, gate_hi = _unit(det_lo), _unit(det_hi), _unit(gate_lo), _unit(gate_hi)
    if kind == "unjudged":
        gate_lo = gate_hi = None        # a box the gate never saw has no gate score
    try:
        seed = int(seed) % (2 ** 31)
    except (TypeError, ValueError):
        seed = random.randrange(2 ** 31)

    v = c["verdict"]
    if kind == "cats":
        m = v == 1
    elif kind == "not_cats":
        m = v == 2
    elif kind == "judged":
        m = (v == 1) | (v == 2)
    elif kind == "unjudged":
        m = v == 0
    else:
        m = np.ones(len(v), bool)
    in_kind = int(m.sum())
    with np.errstate(invalid="ignore"):
        if det_lo is not None:
            m &= c["conf"] >= np.float32(det_lo)
        if det_hi is not None:
            m &= c["conf"] <= np.float32(det_hi)
        if gate_lo is not None:
            m &= c["p_cat"] >= np.float32(gate_lo)
        if gate_hi is not None:
            m &= c["p_cat"] <= np.float32(gate_hi)

    # the country list counts what the other filters leave, so it never
    # offers a country the current filters have emptied
    codes = [None] + [str(x[0]) for x in info["countries"]]
    names = {str(x[0]): x[1] for x in info["countries"]}
    per = np.bincount(c["iso"][m], minlength=len(codes))
    countries = [{"iso3": codes[i], "name": names.get(codes[i]), "n": int(per[i])}
                 for i in np.argsort(-per[1:], kind="stable") + 1 if per[i]]
    no_country = int(per[0])
    country = (country or "").strip()
    if country == "none":
        m &= c["iso"] == 0
    elif country:
        m &= c["iso"] == (codes.index(country) if country in codes[1:] else len(codes))

    hits = np.flatnonzero(m)
    total = int(len(hits))
    rng = np.random.default_rng(seed)
    pick = rng.choice(hits, size=n, replace=False) if total > n else rng.permutation(hits)
    if sort in ("det_desc", "det_asc"):
        k = c["conf"][pick].astype("float64")
        pick = pick[np.argsort(-k if sort == "det_desc" else k, kind="stable")]
    elif sort in ("gate_desc", "gate_asc"):
        k = c["p_cat"][pick].astype("float64")
        k = np.where(np.isnan(k), np.inf, -k if sort == "gate_desc" else k)     # unjudged last
        pick = pick[np.argsort(k, kind="stable")]

    items = []
    for r in pick.tolist():
        p = float(c["p_cat"][r])
        pair = info["pairs"][int(c["pair"][r])]
        iso = codes[int(c["iso"][r])] if int(c["iso"][r]) < len(codes) else None
        items.append({"row": r, "image_id": str(int(c["image_id"][r])), "det_idx": int(c["det_idx"][r]),
                      "conf": round(float(c["conf"][r]), 4),
                      "p_cat": None if p != p else round(p, 4),
                      "verdict": VERDICT[int(v[r])] if 0 <= int(v[r]) < len(VERDICT) else "none",
                      "iso3": iso, "country": names.get(iso), "region": pair[2],
                      "w": int(round(float(c["x2"][r] - c["x1"][r]))),
                      "h": int(round(float(c["y2"][r] - c["y1"][r])))})
    arrow, _ = _files(store["dir"])
    return dict(
        reply, store=row["key"], v=idx["stamp"], kind=kind, sort=sort, n=n, seed=seed,
        det_lo=det_lo, det_hi=det_hi, gate_lo=gate_lo, gate_hi=gate_hi, country=country,
        total=total, in_kind=in_kind, items=items, countries=countries, no_country=no_country,
        info={"detector": info.get("detector"), "gate": info.get("gate"),
              "detector_conf_floor": info.get("detector_conf_floor"),
              "gate_conf_floor": info.get("gate_conf_floor"),
              "gate_threshold": info.get("gate_threshold"),
              "boxes": int(info.get("boxes") or 0), "photos": int(info.get("photos") or 0),
              "judged": int(info.get("judged") or 0), "cats": int(info.get("cats") or 0),
              "not_cats": int(info.get("not_cats") or 0),
              "unjudged": int(info.get("boxes") or 0) - int(info.get("judged") or 0)
              - int(info.get("gate_errors") or 0),
              "built": info.get("built"), "stale": _stale(store["dir"], arrow)})


def crop_task(cfg, key, row, stamp):
    """(task, why not). The task dict imaging.Renderer takes for one row of a
    store's index; why not is "store", "stale" or "row" when there is none."""
    store = _store(cfg, key)
    idx = _load(store["dir"]) if store else None
    if idx is None:
        return None, "store"
    if str(stamp) != idx["stamp"]:
        return None, "stale"
    try:
        r = int(row)
    except (TypeError, ValueError):
        return None, "row"
    c = idx["cols"]
    if not 0 <= r < len(c["image_id"]):
        return None, "row"
    pairs = idx["info"]["pairs"]
    p = int(c["pair"][r])
    if not 0 <= p < len(pairs):
        return None, "row"
    cell, drive = str(pairs[p][0]), str(pairs[p][1])
    iid, det = int(c["image_id"][r]), int(c["det_idx"][r])
    path = swmod.frame_path(cfg, store["dir"], cell, drive, iid)
    if not path:
        return None, "row"
    return {"cand_id": "sample:%s~%s~%s" % (key, iid, det), "frame_path": path,
            "x1": float(c["x1"][r]), "y1": float(c["y1"][r]),
            "x2": float(c["x2"][r]), "y2": float(c["y2"][r])}, None
