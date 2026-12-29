#!/usr/bin/env python3
"""Put a sweep store's cats on the dashboard's map.

    <dashboard python> tools/catsweep/catmap.py build [--meta ga_meta.parquet]
    <dashboard python> tools/catsweep/catmap.py status
    <dashboard python> tools/catsweep/catmap.py remove

The store is data/sweep, or CATSWEEP_STORE (absolute) for another detector's
store, as in catsweep.py and catgate_sweep.py. Needs pyarrow only.

A cat here is what the two stages agree on: a detector hit the cat gate
passed (gate-*.parquet, label "cat"). The gate files say which boxes; they do
not say where the photo was taken. `build` joins them to the harvest metadata
on image_id and writes

    <store>/gate/map_cats.parquet   one row per cat: image_id, det_idx, lon,
                                    lat, iso3, conf, p_cat
    <store>/gate/map_cats.json      what was built, from what, and how many
                                    cats have no recorded position

The dashboard's /map offers every store that has both files as a layer of
its own, binned on request like the candidates are. So building a store's
file is what puts that detector on the map, and `remove` takes it off. A
cat whose photo has no position in the metadata is kept in the file with a
null lon/lat and left off the map; the page says how many.

Refuses while the gate has boxes left to judge: a map of half the planned
boxes reads as a map of where the cats are.
"""
import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
STORE = Path(os.environ.get("CATSWEEP_STORE") or (REPO / "data" / "sweep"))
if not STORE.is_absolute():
    raise SystemExit("CATSWEEP_STORE must be an absolute path")
GATE = STORE / "gate"
OUT = GATE / "map_cats.parquet"
INFO = GATE / "map_cats.json"
META = REPO / "data" / "meta" / "ga_meta.parquet"
COUNTRY = REPO / "data" / "meta" / "pts_country.parquet"


def _json(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _replace(tmp, dst):
    with open(tmp, "rb") as fh:
        os.fsync(fh.fileno())
    os.replace(tmp, dst)


def _cats():
    """The gate's cats as a table, and how many boxes the gate judged."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    files = sorted(glob.glob(str(GATE / "gate-*.parquet")))
    if not files:
        raise SystemExit("no gate output in %s: run catgate_sweep.py first" % GATE)
    parts, judged = [], 0
    for f in files:
        t = pq.read_table(f, columns=["image_id", "det_idx", "conf", "p_cat", "label"])
        judged += t.num_rows
        parts.append(t.filter(pc.equal(t["label"], "cat")).drop_columns(["label"]))
    return pa.concat_tables(parts), judged, len(files)


def _positions(meta, want):
    """{image_id: (lon, lat)} for the wanted ids. The metadata keys photos by
    a string id and is 32M rows, so it is read a row group at a time and only
    three of its columns."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    f = pq.ParquetFile(meta)
    as_text = pa.types.is_string(f.schema_arrow.field("image_id").type) \
        or pa.types.is_large_string(f.schema_arrow.field("image_id").type)
    value_set = pa.array([str(i) for i in want] if as_text else list(want))
    out = {}
    for i in range(f.num_row_groups):
        tb = f.read_row_group(i, columns=["image_id", "lon", "lat"])
        sel = tb.filter(pc.is_in(tb["image_id"], value_set=value_set))
        for iid, lo, la in zip(sel["image_id"].to_pylist(), sel["lon"].to_pylist(),
                               sel["lat"].to_pylist()):
            if lo is not None and la is not None:
                out[int(iid)] = (float(lo), float(la))
    return out


def _countries(path):
    """{(lon, lat) rounded to 0.01: iso3}, or {} when the lookup is absent.
    The by-country table is then empty; the marks do not need it."""
    import pyarrow.parquet as pq

    if not Path(path).is_file():
        return {}
    t = pq.read_table(path, columns=["lon2", "lat2", "iso3"])
    return {(round(lo, 2), round(la, 2)): c
            for lo, la, c in zip(t["lon2"].to_pylist(), t["lat2"].to_pylist(),
                                 t["iso3"].to_pylist()) if c}


COAST_CELLS = 5     # 0.05 degrees, about 5 km


def _country(ctry, lon, lat):
    """The country of a position: its own 0.01-degree cell, else the nearest
    cell within COAST_CELLS that has one. The lookup leaves a cell empty when
    its centre falls just off the coastline polygon, which is where harbour
    fronts and seaside streets are: 2,418 of the gen-2 cats, 2,183 of them
    with a named cell within 5 km."""
    x, y = round(lon, 2), round(lat, 2)
    c = ctry.get((x, y))
    if c or not ctry:
        return c
    best = None
    for dx in range(-COAST_CELLS, COAST_CELLS + 1):
        for dy in range(-COAST_CELLS, COAST_CELLS + 1):
            c = ctry.get((round(x + dx / 100, 2), round(y + dy / 100, 2)))
            if c and (best is None or dx * dx + dy * dy < best[0]):
                best = (dx * dx + dy * dy, c)
    return best[1] if best else None


def cmd_build(a):
    import pyarrow as pa
    import pyarrow.parquet as pq

    plan = _json(GATE / "plan.json") or {}
    prov = _json(STORE / "catsweep.json") or {}
    cats, judged, n_files = _cats()
    if plan.get("partial"):
        raise SystemExit("the gate's plan is partial (the sweep had not finished): "
                         "plan and run the gate over the whole sweep first")
    if plan.get("rows") and judged < plan["rows"]:
        raise SystemExit("the gate has judged %s of %s planned boxes: let it finish first"
                         % (f"{judged:,}", f"{plan['rows']:,}"))
    meta = Path(a.meta) if a.meta else META
    if not meta.is_file():
        raise SystemExit("no metadata at %s\n  This reads image_id/lon/lat from the "
                         "harvest metadata parquet. Point --meta at it." % meta)

    ids = cats["image_id"].to_pylist()
    want = sorted(set(ids))
    print("%s cats in %s photos; reading positions ..." % (f"{len(ids):,}", f"{len(want):,}"),
          flush=True)
    pos = _positions(meta, want)
    ctry = _countries(a.countries or COUNTRY)
    lon, lat, iso = [], [], []
    for i in ids:
        p = pos.get(i)
        lon.append(p[0] if p else None)
        lat.append(p[1] if p else None)
        iso.append(_country(ctry, p[0], p[1]) if p else None)
    out = pa.table({"image_id": cats["image_id"], "det_idx": cats["det_idx"],
                    "lon": pa.array(lon, pa.float64()), "lat": pa.array(lat, pa.float64()),
                    "iso3": pa.array(iso, pa.string()),
                    "conf": cats["conf"], "p_cat": cats["p_cat"]})
    tmp = str(OUT) + ".tmp"
    pq.write_table(out, tmp, compression="zstd")
    _replace(tmp, OUT)

    placed = sum(v is not None for v in lon)
    info = {
        "built": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "detector": (prov.get("detector") or {}).get("name"),
        "detector_engine_sha256": plan.get("detector_engine_sha256"),
        "detector_conf_floor": plan.get("count_conf"),
        "gate": (prov.get("gate") or {}).get("name"),
        "gate_threshold": plan.get("threshold"),
        "gate_files": n_files,
        "boxes_judged": judged,
        "cats": len(ids),
        "photos": len(want),
        "cats_placed": placed,
        "cats_without_position": len(ids) - placed,
        "photos_placed": len(pos),
        "cats_with_country": sum(v is not None for v in iso),
        "metadata": meta.name,
    }
    tmp = str(INFO) + ".tmp"
    Path(tmp).write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    _replace(tmp, INFO)
    print(json.dumps(info, indent=1))
    if placed < len(ids):
        print("\n%s cat(s) are in photos with no recorded position. They stay in the\n"
              "file and are left off the map; the page says so." % f"{len(ids) - placed:,}")
    return 0


def cmd_status(a):
    info = _json(INFO)
    if not info or not OUT.is_file():
        print("not on the map: no %s" % OUT.name)
        return 1
    print("on the map: %s cats (%s placed, %s without a position), built %s"
          % (f"{info['cats']:,}", f"{info['cats_placed']:,}",
             f"{info['cats_without_position']:,}", info["built"]))
    return 0


def cmd_remove(a):
    gone = 0
    for p in (OUT, INFO):
        try:
            p.unlink()
            gone += 1
        except FileNotFoundError:
            pass
    print("taken off the map" if gone else "was not on the map")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write gate/map_cats.parquet from the gate's cats")
    b.add_argument("--meta", help="harvest metadata parquet with image_id, lon, lat "
                                  "(default data/meta/ga_meta.parquet)")
    b.add_argument("--countries", help="lon2/lat2/iso3 lookup "
                                       "(default data/meta/pts_country.parquet)")
    b.set_defaults(func=cmd_build)
    sub.add_parser("status", help="one line: is this store on the map").set_defaults(func=cmd_status)
    sub.add_parser("remove", help="take this store off the map").set_defaults(func=cmd_remove)
    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
