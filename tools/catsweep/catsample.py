#!/usr/bin/env python3
"""Index a sweep store's boxes for the dashboard's "Sweep sample" tab.

    <dashboard python> tools/catsweep/catsample.py build [--meta ga_meta.parquet]
    <dashboard python> tools/catsweep/catsample.py status
    <dashboard python> tools/catsweep/catsample.py remove

The store is data/sweep, or CATSWEEP_STORE (absolute) for another detector's
store, as in catsweep.py and catgate_sweep.py. Needs pyarrow and numpy.

The sweep keeps its boxes in thousands of shard parts, the gate keeps its
verdicts in files of its own, and neither says which country a photo is in.
Drawing a random sample across all of them, filtered by score and country,
needs them side by side. `build` writes

    <store>/sample/boxes.arrow   one row per distinct box (a photo listed in
                                 two cells is one photo): image_id, det_idx,
                                 conf, x1, y1, x2, y2, pair, iso, p_cat,
                                 verdict
    <store>/sample/boxes.json    what was indexed, the (cell, drive, region)
                                 each `pair` stands for, and the country
                                 each `iso` stands for

The .arrow file is uncompressed and has no nulls, so the dashboard maps it
into memory instead of loading it: p_cat is NaN and verdict 0 for a box the
gate never judged, iso is 0 for a photo with no country.

A store that has both files is offered on /sweep/sample; `remove` takes it
off. Rebuild after the sweep or the gate has written more: the page says when
the store holds parts the index was not built from.
"""
import argparse
import glob
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from catmap import COUNTRY, META, STORE, _countries, _country, _json, _replace  # noqa: E402

GEN = 1
OUT_DIR = STORE / "sample"
OUT = OUT_DIR / "boxes.arrow"
INFO = OUT_DIR / "boxes.json"
VERDICTS = {"cat": 1, "not_cat": 2}      # anything else the gate wrote is 3: it could not judge


def _boxes():
    """Every distinct box of the store, sorted by (image_id, det_idx), with
    the (cell, drive, region) of the first part it was read from."""
    import numpy as np
    import pyarrow.parquet as pq

    files = sorted(glob.glob(str(STORE / "shards" / ("gen=%04d" % GEN) / "region=*" / "cell=*"
                                 / "drive=*" / "*.det.parquet")))
    if not files:
        raise SystemExit("no detector output in %s: run the sweep first" % STORE)
    pairs, pair_of = [], {}
    cols = {k: [] for k in ("image_id", "det_idx", "conf", "x1", "y1", "x2", "y2", "pair")}
    for i, f in enumerate(files):
        p = Path(f).parts
        key = (p[-3][5:], p[-2][6:], p[-4][7:])         # cell, drive, region
        if key not in pair_of:
            pair_of[key] = len(pairs)
            pairs.append(key)
        t = pq.read_table(f, columns=["image_id", "det_idx", "conf", "x1", "y1", "x2", "y2"])
        for k in ("image_id", "det_idx", "conf", "x1", "y1", "x2", "y2"):
            cols[k].append(t.column(k).to_numpy(zero_copy_only=False))
        cols["pair"].append(np.full(t.num_rows, pair_of[key], np.uint32))
        if i % 2000 == 0:
            print("  reading det parts %d/%d" % (i, len(files)), flush=True)
    a = {k: np.concatenate(v) for k, v in cols.items()}
    rows = len(a["image_id"])
    order = np.lexsort((a["pair"], a["det_idx"], a["image_id"]))
    a = {k: v[order] for k, v in a.items()}
    first = np.ones(rows, bool)
    first[1:] = (a["image_id"][1:] != a["image_id"][:-1]) | (a["det_idx"][1:] != a["det_idx"][:-1])
    return {k: v[first] for k, v in a.items()}, pairs, len(files), rows


def _verdicts(ids, dets):
    """(p_cat, verdict, gate files) for the boxes, in their order."""
    import numpy as np
    import pyarrow.parquet as pq

    p_cat = np.full(len(ids), np.nan, np.float32)
    verdict = np.zeros(len(ids), np.int8)
    files = sorted(glob.glob(str(STORE / "gate" / "gate-*.parquet")))
    # (image_id, det_idx) as one sortable number: det_idx is a uint8
    key = ids.astype(np.uint64) * np.uint64(256) + dets.astype(np.uint64)
    if len(ids) and int(ids.max()) >= 2 ** 56:
        raise SystemExit("an image id does not fit beside its box number in 64 bits")
    stray = 0
    for f in files:
        t = pq.read_table(f, columns=["image_id", "det_idx", "p_cat", "label"])
        gk = t.column("image_id").to_numpy(zero_copy_only=False).astype(np.uint64) * np.uint64(256) \
            + t.column("det_idx").to_numpy(zero_copy_only=False).astype(np.uint64)
        at = np.searchsorted(key, gk)
        at[at >= len(key)] = 0
        ok = key[at] == gk
        stray += int((~ok).sum())
        lab = np.array([VERDICTS.get(v, 3) for v in t.column("label").to_pylist()], np.int8)
        pc = t.column("p_cat").to_numpy(zero_copy_only=False).astype(np.float32)
        p_cat[at[ok]] = pc[ok]
        verdict[at[ok]] = lab[ok]
    p_cat[verdict == 3] = np.nan
    return p_cat, verdict, len(files), stray


def _positions(meta, want):
    """(lon, lat) arrays for the sorted unique ids, NaN where the metadata
    has no position. The metadata keys photos by a string id and is 32M rows,
    so it is read a row group at a time and only three of its columns."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    lon = np.full(len(want), np.nan)
    lat = np.full(len(want), np.nan)
    f = pq.ParquetFile(meta)
    for i in range(f.num_row_groups):
        tb = f.read_row_group(i, columns=["image_id", "lon", "lat"])
        ids = pc.cast(tb["image_id"], pa.uint64()).to_numpy(zero_copy_only=False)
        at = np.searchsorted(want, ids)
        at[at >= len(want)] = 0
        ok = want[at] == ids
        lon[at[ok]] = tb["lon"].to_numpy(zero_copy_only=False)[ok]
        lat[at[ok]] = tb["lat"].to_numpy(zero_copy_only=False)[ok]
        if i % 60 == 0:
            print("  reading positions %d/%d" % (i, f.num_row_groups), flush=True)
    return lon, lat


def _names(path):
    """{iso3: country name} from the lookup, {} when it carries none."""
    import pyarrow.parquet as pq

    try:
        t = pq.read_table(path, columns=["iso3", "ctry_name"])
    except Exception:  # noqa: BLE001 -- no lookup, or one without names
        return {}
    return {c: n for c, n in zip(t["iso3"].to_pylist(), t["ctry_name"].to_pylist()) if c and n}


def cmd_build(a):
    import numpy as np
    import pyarrow as pa

    prov = _json(STORE / "catsweep.json") or {}
    plan = _json(STORE / "gate" / "plan.json") or {}
    meta = Path(a.meta) if a.meta else META
    if not meta.is_file():
        raise SystemExit("no metadata at %s\n  This reads image_id/lon/lat from the "
                         "harvest metadata parquet. Point --meta at it." % meta)
    lookup = a.countries or COUNTRY

    box, pairs, det_parts, det_rows = _boxes()
    n = len(box["image_id"])
    print("%s distinct boxes (%s rows in %s parts)" % (f"{n:,}", f"{det_rows:,}", f"{det_parts:,}"),
          flush=True)
    p_cat, verdict, gate_parts, stray = _verdicts(box["image_id"], box["det_idx"])

    want = np.unique(box["image_id"])
    lon, lat = _positions(meta, want)
    ctry = _countries(lookup)
    codes, code_of = [None], {}
    iso_photo = np.zeros(len(want), np.uint16)
    placed = 0
    for i in np.flatnonzero(np.isfinite(lon) & np.isfinite(lat)):
        placed += 1
        c = _country(ctry, float(lon[i]), float(lat[i]))
        if c:
            k = code_of.get(c)
            if k is None:
                k = code_of[c] = len(codes)
                codes.append(c)
            iso_photo[i] = k
    iso = iso_photo[np.searchsorted(want, box["image_id"])]
    names = _names(lookup)

    out = pa.table({
        "image_id": pa.array(box["image_id"].astype(np.uint64)),
        "det_idx": pa.array(box["det_idx"].astype(np.uint8)),
        "conf": pa.array(box["conf"].astype(np.float32)),
        "x1": pa.array(box["x1"].astype(np.float32)), "y1": pa.array(box["y1"].astype(np.float32)),
        "x2": pa.array(box["x2"].astype(np.float32)), "y2": pa.array(box["y2"].astype(np.float32)),
        "pair": pa.array(box["pair"].astype(np.uint32)),
        "iso": pa.array(iso), "p_cat": pa.array(p_cat), "verdict": pa.array(verdict),
    })
    OUT_DIR.mkdir(exist_ok=True)
    tmp = str(OUT) + ".tmp"
    with pa.OSFile(tmp, "wb") as sink:
        with pa.ipc.new_file(sink, out.schema) as w:
            w.write_table(out, max_chunksize=max(n, 1))      # one batch: the board maps it whole
    _replace(tmp, OUT)

    info = {
        "built": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "detector": (prov.get("detector") or {}).get("name"),
        "detector_conf_floor": (prov.get("detector") or {}).get("store_conf"),
        "gate": (prov.get("gate") or {}).get("name"),
        "gate_threshold": plan.get("threshold"),
        "gate_conf_floor": plan.get("count_conf"),
        "det_parts": det_parts, "gate_parts": gate_parts,
        "boxes": n, "photos": int(len(want)),
        "judged": int((verdict > 0).sum()),
        "cats": int((verdict == 1).sum()), "not_cats": int((verdict == 2).sum()),
        "gate_errors": int((verdict == 3).sum()),
        "gate_rows_without_a_box": stray,
        "photos_placed": placed,
        "boxes_with_country": int((iso > 0).sum()),
        "metadata": meta.name,
        "pairs": [list(p) for p in pairs],
        "countries": [[c, names.get(c)] for c in codes[1:]],
    }
    tmp = str(INFO) + ".tmp"
    Path(tmp).write_text(json.dumps(info) + "\n", encoding="utf-8")
    _replace(tmp, INFO)
    print(json.dumps({k: v for k, v in info.items() if k not in ("pairs", "countries")}, indent=1))
    print("%d (cell, drive) pairs, %d countries, %.0f MB" % (len(pairs), len(codes) - 1,
                                                            OUT.stat().st_size / 1e6))
    return 0


def cmd_status(a):
    info = _json(INFO)
    if not info or not OUT.is_file():
        print("not indexed: no %s" % OUT)
        return 1
    print("indexed: %s boxes (%s judged by the gate, %s cats), built %s"
          % (f"{info['boxes']:,}", f"{info['judged']:,}", f"{info['cats']:,}", info["built"]))
    return 0


def cmd_remove(a):
    gone = 0
    for p in (OUT, INFO):
        try:
            p.unlink()
            gone += 1
        except FileNotFoundError:
            pass
    try:
        OUT_DIR.rmdir()
    except OSError:
        pass
    print("index removed" if gone else "was not indexed")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write sample/boxes.arrow from the store's boxes and verdicts")
    b.add_argument("--meta", help="harvest metadata parquet with image_id, lon, lat "
                                  "(default data/meta/ga_meta.parquet)")
    b.add_argument("--countries", help="lon2/lat2/iso3 lookup "
                                       "(default data/meta/pts_country.parquet)")
    b.set_defaults(func=cmd_build)
    sub.add_parser("status", help="one line: is this store indexed").set_defaults(func=cmd_status)
    sub.add_parser("remove", help="delete the index").set_defaults(func=cmd_remove)
    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
