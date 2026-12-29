"""The detector's cats, for the map.

tools/catsweep/catmap.py writes, into a sweep store's gate folder,

    gate/map_cats.parquet   one row per cat the detector found and the cat
                            gate passed: image_id, det_idx, lon, lat, iso3,
                            conf, p_cat
    gate/map_cats.json      what it was built from, and the counts

A store that has both is a layer /map can show, beside the candidates people
review. Building the file is what puts a detector generation on the map and
deleting it takes it off: there is no second switch to forget.

The marks are binned here exactly as the candidates are in db.map_points,
and for the same reason: 76,000 marks are a smear at world zoom. No photo id
and no path leaves this module, only counts per bin and per country.

pyarrow is imported lazily, as in sweep.py.
"""
import json
import threading
from pathlib import Path

from . import sweep as swmod

_lock = threading.Lock()
_tables = {}        # str(parquet path) -> (mtime_ns, table of the placed cats)


def _info(store_dir):
    """The store's map_cats.json, or None when the store is not on the map."""
    g = Path(store_dir) / "gate"
    if not (g / "map_cats.parquet").is_file():
        return None
    try:
        info = json.loads((g / "map_cats.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return info if isinstance(info, dict) and "cats" in info else None


def layers(cfg):
    """[{key, label, title, cats, placed, without_position, photos, built}],
    one per sweep store that is on the map, newest generation first."""
    out = []
    for s in swmod.stores(cfg):
        if s["sample"]:
            continue                # a sample's cats are not where the cats are
        info = _info(s["dir"])
        if not info:
            continue
        out.append({"key": s["key"], "label": s["label"], "title": s["title"],
                    "cats": int(info.get("cats") or 0),
                    "placed": int(info.get("cats_placed") or 0),
                    "without_position": int(info.get("cats_without_position") or 0),
                    "photos": int(info.get("photos") or 0),
                    "built": info.get("built")})
    out.reverse()
    return out


def _table(store_dir):
    """The placed cats of a store (lon, lat, iso3), reread when the file changes."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    p = Path(store_dir) / "gate" / "map_cats.parquet"
    mtime = p.stat().st_mtime_ns
    with _lock:
        hit = _tables.get(str(p))
        if hit and hit[0] == mtime:
            return hit[1]
    t = pq.read_table(p, columns=["lon", "lat", "iso3"])
    t = t.filter(pc.and_(pc.is_valid(t["lon"]), pc.is_valid(t["lat"])))
    with _lock:
        _tables[str(p)] = (mtime, t)
    return t


def points(cfg, key, bin_deg=1.0, bbox=None, bins=(1.0,)):
    """One layer, binned: the same reply shape as the candidates' map, so the
    page draws both with one function. None when ``key`` is not a layer."""
    import pyarrow as pa
    import pyarrow.compute as pc

    row = next((L for L in layers(cfg) if L["key"] == key), None)
    if row is None:
        return None
    store = next(s for s in swmod.stores(cfg) if s["key"] == key)
    try:
        bin_deg = float(bin_deg)
    except (TypeError, ValueError):
        bin_deg = 1.0
    if bin_deg != bin_deg:          # nan
        bin_deg = 1.0
    bin_deg = min(bins, key=lambda b: abs(b - bin_deg))

    t = _table(store["dir"])
    by_country = t
    if bbox:
        try:
            w, s, e, n = (float(v) for v in bbox)
        except (TypeError, ValueError):
            pass
        else:
            lo, hi, bot, top = min(w, e), max(w, e), min(s, n), max(s, n)
            t = t.filter(pc.and_(
                pc.and_(pc.greater_equal(t["lon"], lo), pc.less_equal(t["lon"], hi)),
                pc.and_(pc.greater_equal(t["lat"], bot), pc.less_equal(t["lat"], top))))

    gx = pc.cast(pc.floor(pc.divide(t["lon"], bin_deg)), pa.int32())
    gy = pc.cast(pc.floor(pc.divide(t["lat"], bin_deg)), pa.int32())
    g = pa.table({"gx": gx, "gy": gy}).group_by(["gx", "gy"]).aggregate([([], "count_all")])
    cells = sorted(zip(g["count_all"].to_pylist(), g["gx"].to_pylist(), g["gy"].to_pylist()),
                   reverse=True)[:20000]
    pts = [{"lon": round((x + 0.5) * bin_deg, 6), "lat": round((y + 0.5) * bin_deg, 6),
            "n": c, "n_cat": c, "n_labelled": 0, "n_other_animal": 0, "n_not_animal": 0}
           for c, x, y in cells]

    # the table beside the map takes the layer, not the view: as for the
    # candidates, where it follows the queue and not the bounding box
    named = by_country.filter(pc.is_valid(by_country["iso3"]))
    c = named.group_by(["iso3"]).aggregate([([], "count_all")])
    countries = [{"iso3": i, "n": k, "n_cat": k, "n_labelled": 0}
                 for k, i in sorted(zip(c["count_all"].to_pylist(), c["iso3"].to_pylist()),
                                    key=lambda r: (-r[0], r[1]))[:250]]
    layer = dict(row)
    layer["without_country"] = by_country.num_rows - named.num_rows
    return {"bin_deg": bin_deg, "points": pts, "countries": countries, "layer": layer,
            "coverage": {"n_tasks": row["cats"], "n_with_coords": row["placed"]}}
