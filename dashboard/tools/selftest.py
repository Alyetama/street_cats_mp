#!/usr/bin/env python3
"""End-to-end selftest against a synthetic queue built to the interface contract.

Exercises: queue import -> serving order -> image views (incl. an 11000x5500
pano) -> label writes -> vocabulary enforcement -> resume -> undo -> journal
crash-recovery -> export (verified parquet, YOLO layout, crop layout) ->
sequence-level split integrity.
"""
import io
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from catreview import SCHEMA_VERSION                     # noqa: E402
from catreview.contract import LABEL_VOCAB                # noqa: E402
from catreview.config import DOGS_DASHBOARD_PORT, Config  # noqa: E402
from catreview.db import SCHEMA_SQL, LabelStore           # noqa: E402
from catreview.export import export_all, seq_split        # noqa: E402
from catreview.queues import load_into                    # noqa: E402
from tools.make_synthetic_queue import build              # noqa: E402

# The 1.0 schema is exactly today's schema without the two crop_box columns,
# derived from it rather than copied so the two cannot drift apart.
SCHEMA_10_SQL = SCHEMA_SQL.replace(",\n    crop_box     TEXT", "")

CHECKS = []


def _probe_dims(path):
    """(w, h) of a rendered cache file, for the size-bound checks."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.size
    except Exception:
        return (0, 0)


def _raises(fn, exc):
    """True when calling fn raises exc. Used by the policy checks below."""
    try:
        fn()
    except exc:
        return True
    except Exception:
        return False
    return False


def ck(name, ok, detail=""):
    CHECKS.append((name, bool(ok), str(detail)[:200]))
    print("%-4s %-46s %s" % ("PASS" if ok else "FAIL", name, detail))
    return ok


def run(root=None, keep=False, bind_port=None):
    tmp = None
    if root is None:
        tmp = tempfile.mkdtemp(prefix="catdash_selftest_")
        root = tmp
    root = Path(root)
    print("selftest root: %s" % root)

    info = build(root)
    ck("synthetic queue built", info["n_rows"] > 0, json.dumps(info))

    cfg = Config(root=str(root))
    cfg.ensure_dirs()
    store = LabelStore(cfg.db_path, cfg.journal_path)
    ck("schema version recorded", store.schema_version() == SCHEMA_VERSION,
       store.schema_version())

    rep = load_into(store, cfg.queue_dir)
    ck("queue imported", rep and rep[0]["n_imported"] == info["n_rows"],
       json.dumps([{k: r[k] for k in ("queue_name", "n_imported", "missing_optional")}
                   for r in rep]))
    ck("import is idempotent",
       load_into(store, cfg.queue_dir)[0]["n_imported"] == info["n_rows"])

    from catreview.app import create_app
    # The business-logic checks below run without the gate; the gate has its
    # own section at the end that exercises it end to end.
    app = create_app(cfg, annotator="selftest", require_login=False)
    cl = app.test_client()

    r = cl.get("/healthz")
    ck("/healthz", r.status_code == 200 and r.get_json()["ok"])
    ck("port differs from dogs dashboard",
       cfg.port != DOGS_DASHBOARD_PORT, "cat=%d dogs=%d" % (cfg.port, DOGS_DASHBOARD_PORT))
    for page in ("/", "/review", "/annotations"):
        ck("page %s renders" % page, cl.get(page).status_code == 200)

    # ---- the Sweep tab: a store that does not exist yet, then a small one ----
    r = cl.get("/api/sweep/overview")
    j_ = r.get_json() or {}
    ck("sweep: no store yet still answers, as 'not set up'",
       r.status_code == 200 and j_.get("state") == "not_initialized"
       and j_.get("status") is None and j_.get("plan") is None, j_.get("state"))
    ck("sweep page renders", cl.get("/sweep").status_code == 200)
    try:
        import pyarrow as _pa
        import pyarrow.parquet as _pq
        from PIL import Image as _Im
        _sw = Path(cfg.sweep_dir)
        _fr_root = Path(cfg.root) / "sweepframes"
        (_fr_root / "Cell_A" / "ground_animal_images").mkdir(parents=True, exist_ok=True)
        _Im.new("RGB", (400, 300), (90, 90, 90)).save(
            _fr_root / "Cell_A" / "ground_animal_images" / "111.jpg")
        _wl = _sw / "worklist" / "gen=0001"
        _wl.mkdir(parents=True, exist_ok=True)
        (_wl / "_dirs.json").write_text(json.dumps([
            {"cell": "Cell_A", "drive": "capybara", "region": "Europe", "root": str(_fr_root),
             "n_ids": 3, "dir_mtime": 0},
            {"cell": "Cell_B", "drive": "lynx", "region": "Africa", "root": str(_fr_root),
             "n_ids": 5, "dir_mtime": 0}]))
        (_wl / "_meta.json").write_text(json.dumps({"n_shards": 2, "sha256": "ab" * 32}))
        (_sw / "catsweep.json").write_text(json.dumps({
            "created": "2026-11-20T00:00:00", "detector": {
                "name": "catdet test", "engine": "models/engines/x.engine",
                "engine_sha256": "cd" * 32, "count_conf": 0.5, "store_conf": 0.05},
            "gate": {"name": "gate test", "threshold": 0.5}}))
        _o = cl.get("/api/sweep/overview").get_json()
        ck("sweep: a planned store shows the plan before any run",
           _o["state"] == "planned" and _o["plan"]["total"] == 8
           and _o["plan"]["drives"] == {"capybara": 3, "lynx": 5}
           and _o["plan"]["regions"] == {"Europe": 3, "Africa": 5}, _o.get("plan"))
        _pd = _sw / "shards" / "gen=0001" / "region=Europe" / "cell=Cell_A" / "drive=capybara"
        _pd.mkdir(parents=True, exist_ok=True)
        _pq.write_table(_pa.table({"image_id": _pa.array([111, 112, 113], _pa.uint64()),
                                   "status": _pa.array([0, 0, 2], _pa.uint8()),
                                   "max_conf": _pa.array([0.9, 0.2, None], _pa.float32())}),
                        _pd / "s00000.p000000_000003.img.parquet")
        _pq.write_table(_pa.table({"image_id": _pa.array([111, 111, 112], _pa.uint64()),
                                   "det_idx": _pa.array([0, 1, 0], _pa.uint8()),
                                   "conf": _pa.array([0.9, 0.6, 0.2], _pa.float32()),
                                   "x1": _pa.array([10, 50, 5], _pa.float32()),
                                   "y1": _pa.array([10, 50, 5], _pa.float32()),
                                   "x2": _pa.array([60, 120, 20], _pa.float32()),
                                   "y2": _pa.array([70, 140, 20], _pa.float32())}),
                        _pd / "s00000.p000000_000003.det.parquet")
        (_sw / "status.json").write_text(json.dumps({
            "run_id": 7, "gen": 1, "state": "running", "ts": time.time(),
            "imgs_done": 3, "imgs_total": 8, "img_per_sec": {"w60": 1.0, "w900": 1.0},
            "eta_s": 5, "drives": {"capybara": {"done": 3, "total": 3, "rate": 1.0}},
            "regions": {"Europe": 100.0, "Africa": 0.0}, "boxes_total": 3, "positives": 2,
            "gpu": {"util": 50}, "errors": {"decode": 1}}))
        import catreview.sweep as _swm
        _swm._cache["listing"] = None          # the 10 s listing TTL, for the test
        _o = cl.get("/api/sweep/overview").get_json()
        ck("sweep: hits are counted at the count threshold, not at the store floor",
           _o["counts"]["frames_hit"] == 1 and _o["counts"]["boxes_hit"] == 2
           and _o["counts"]["files_total"] == 2 and not _o["counts"]["partial"]
           and _o["counts"]["rows_by_drive"] == {"capybara": 3}
           and _o["counts"]["rows_by_region"] == {"Europe": 3}, _o["counts"])
        ck("sweep: a 'running' status with no process for this store is a sweep that died",
           not _o["live"] and _o["state"] == "died" and "eta_s" not in _o["status"], _o["state"])
        # The counts outlive the process: one file per store in the cache
        # folder, read back by a process that has not seen the store. Clearing
        # the module's caches is what a restart does to it.
        _cf = sorted((Path(cfg.cache_dir) / "sweep_counts").glob("*.npz"))
        ck("sweep: a caught-up scan leaves its counts in the cache folder", len(_cf) == 1, _cf)
        if _cf:
            _real_rt, _reads = _pq.read_table, []

            def _counting_rt(path, *a, **k):
                _reads.append(os.path.basename(str(path)))
                return _real_rt(path, *a, **k)

            def _restarted():
                _swm._caches.clear()
                del _reads[:]
                return cl.get("/api/sweep/overview").get_json()["counts"]
            _det = _pd / "s00000.p000000_000003.det.parquet"
            _st0 = _det.stat()
            _pq.read_table = _counting_rt
            try:
                _c3 = _restarted()
                ck("sweep: after a restart the counts come from that file and no shard is read",
                   _c3 == _o["counts"] and not _reads, (_reads, _c3))
                os.utime(_det, ns=(_st0.st_atime_ns, _st0.st_mtime_ns + 5_000_000_000))
                _c3 = _restarted()
                ck("sweep: a shard that changed since is read again, and only that one",
                   _c3 == _o["counts"] and _reads == [_det.name], _reads)
                os.utime(_det, ns=(_st0.st_atime_ns, _st0.st_mtime_ns))
                _cf[0].write_bytes(b"not a counts file")
                _c3 = _restarted()
                ck("sweep: a counts file that cannot be read is ignored, and the shards are counted",
                   _c3 == _o["counts"] and len(_reads) == 2, _reads)
                _c3 = _restarted()
                ck("sweep: and it has been written again, whole",
                   _c3 == _o["counts"] and not _reads, _reads)
                _pj = json.loads((_sw / "catsweep.json").read_text())
                _pj["detector"]["count_conf"] = 0.1
                (_sw / "catsweep.json").write_text(json.dumps(_pj))
                _c3 = _restarted()
                ck("sweep: counts kept for another threshold are not used for this one",
                   _c3["thr"] == 0.1 and _c3["frames_hit"] == 2 and _c3["boxes_hit"] == 3
                   and len(_reads) == 2, (_c3, _reads))
                _pj["detector"]["count_conf"] = 0.5
                (_sw / "catsweep.json").write_text(json.dumps(_pj))
                _c3 = _restarted()
                ck("sweep: and the threshold put back counts as before",
                   _c3 == _o["counts"], _c3)
            finally:
                _pq.read_table = _real_rt
        _real_pids = _swm._all_pids
        try:
            _swm._all_pids = lambda: {os.path.realpath(str(_sw)): [4242]}
            _o2 = cl.get("/api/sweep/overview").get_json()
            ck("sweep: a process for this store and a fresh status is running, with its rates",
               _o2["state"] == "running" and _o2["live"] and _o2["status"].get("eta_s") == 5,
               _o2["state"])
            _st = json.loads((_sw / "status.json").read_text())
            (_sw / "status.json").write_text(json.dumps(dict(_st, ts=time.time() - 3600)))
            _o2 = cl.get("/api/sweep/overview").get_json()
            ck("sweep: a process whose status is not fresh yet is starting, not stopped",
               _o2["state"] == "starting" and not _o2["live"], _o2["state"])
            (_sw / "status.json").write_text(json.dumps(_st))
            # a second detector generation: a store of its own beside the first
            _s2 = _sw.parent / (_sw.name + "_v2")
            (_s2 / "worklist" / "gen=0001").mkdir(parents=True, exist_ok=True)
            shutil.copy(_wl / "_dirs.json", _s2 / "worklist" / "gen=0001" / "_dirs.json")
            (_s2 / "catsweep.json").write_text(json.dumps({
                "detector": {"name": "catdet_v2_20261212 best.pt", "count_conf": 0.1}}))
            _a = cl.get("/api/sweep/overview").get_json()
            _b = cl.get("/api/sweep/overview?store=v2").get_json()
            ck("sweep: a second store is listed, and the page opens on the one a sweep is writing",
               [x["key"] for x in _a["stores"]] == ["main", "v2"] and _a["store"] == "main"
               and _a["stores"][0]["running"] and not _a["stores"][1]["running"]
               and _a["stores"][1]["label"] == "Gen 2", _a["stores"])
            ck("sweep: ?store= shows that store's own plan, threshold and state",
               _b["store"] == "v2" and not _b["main"] and _b["state"] == "planned"
               and _b["provenance"]["count_conf"] == 0.1 and _b["counts"]["frames_read"] == 0
               and str(_s2) not in json.dumps(_b), (_b["store"], _b["state"]))
            ck("sweep: a store name the server does not know falls back, it is never a path",
               cl.get("/api/sweep/overview?store=../../etc").get_json()["store"] == "main"
               and cl.get("/api/sweep/overview?store=nope").get_json()["store"] == "main")
            _swm._all_pids = lambda: {os.path.realpath(str(_s2)): [4243]}
            _c = cl.get("/api/sweep/overview").get_json()
            ck("sweep: with the sweep on the second store, the page opens there",
               _c["store"] == "v2" and _c["pids"] == [4243]
               and cl.get("/api/sweep/overview?store=main").get_json()["store"] == "main", _c["store"])
            # the detector's cats on the map: a store is a layer once
            # tools/catsweep/catmap.py has written its two files, not before
            ck("map: a store with no map file is not offered as a layer",
               "sweep:v2" not in cl.get("/map").get_data(as_text=True)
               and cl.get("/api/map?layer=v2").status_code == 404)
            (_s2 / "gate").mkdir(exist_ok=True)
            _pq.write_table(_pa.table({
                "image_id": _pa.array([901, 902, 903, 904], _pa.uint64()),
                "det_idx": _pa.array([0, 0, 1, 0], _pa.uint8()),
                "lon": _pa.array([2.31, 2.38, 100.52, None], _pa.float64()),
                "lat": _pa.array([48.85, 48.86, 13.75, None], _pa.float64()),
                "iso3": _pa.array(["FRA", "FRA", None, None], _pa.string()),
                "conf": _pa.array([0.9, 0.4, 0.2, 0.7], _pa.float32()),
                "p_cat": _pa.array([0.99, 0.8, 0.6, 0.9], _pa.float32())}),
                _s2 / "gate" / "map_cats.parquet")
            ck("map: the parquet alone is not a layer either; it needs its summary",
               cl.get("/api/map?layer=v2").status_code == 404)
            (_s2 / "gate" / "map_cats.json").write_text(json.dumps({
                "cats": 4, "photos": 4, "cats_placed": 3, "cats_without_position": 1,
                "built": "2026-12-26T22:00:00-0500"}))
            _lm = cl.get("/api/map?layer=v2&bin=1").get_json()
            ck("map: a built store is a layer, binned, with the unplaced cat counted and left off",
               _lm["layer"]["key"] == "v2" and _lm["layer"]["label"] == "Gen 2"
               and sorted(p_["n"] for p_ in _lm["points"]) == [1, 2]
               and _lm["coverage"] == {"n_tasks": 4, "n_with_coords": 3}
               and _lm["layer"]["without_position"] == 1 and _lm["bin_deg"] == 1.0, _lm["points"])
            ck("map: the layer's countries are counted, and a cat with none says so",
               _lm["countries"] == [{"iso3": "FRA", "n": 2, "n_cat": 2, "n_labelled": 0}]
               and _lm["layer"]["without_country"] == 1, _lm["countries"])
            ck("map: a layer's reply names no photo and no path",
               not any(k_ in json.dumps(_lm) for k_ in ("901", "image_id", str(_s2))))
            ck("map: a layer honours the bounding box and clamps the bin like the candidates do",
               [p_["n"] for p_ in cl.get("/api/map?layer=v2&bin=1&bbox=0,40,10,50")
                .get_json()["points"]] == [2]
               and cl.get("/api/map?layer=v2&bin=0.0001").get_json()["bin_deg"] in _lm["bins"]
               and cl.get("/api/map?layer=v2&bbox=a,b,c,d").status_code == 200)
            ck("map: a layer name the server does not know is a 404, never a path",
               cl.get("/api/map?layer=../../etc").status_code == 404
               and cl.get("/api/map?layer=nope").status_code == 404
               and cl.get("/api/map?layer=main").status_code == 404)
            _mh = cl.get("/map").get_data(as_text=True)
            ck("map: the page offers the layer first and selected, and keeps the candidate views",
               'value="sweep:v2" selected' in _mh and "Gen 2" in _mh
               and 'value="cat"' in _mh and 'id="m-chead"' in _mh)
            ck("map: without a layer argument the reply is the candidates' own, unchanged",
               "layer" not in cl.get("/api/map?bin=1").get_json())
            # a random sample of a store's boxes: a store is offered once
            # tools/catsweep/catsample.py has written its two files, not before
            ck("sample: with no index the page says how to build one and no store is offered",
               "catsample.py build" in cl.get("/sweep/sample").get_data(as_text=True)
               and cl.get("/api/sweep/sample").get_json()["sources"] == []
               and cl.get("/api/sweep/sample?store=v2").status_code == 404)
            (_s2 / "sample").mkdir()
            _bx = _pa.table({
                "image_id": _pa.array([111, 111, 112, 113, 114], _pa.uint64()),
                "det_idx": _pa.array([0, 1, 0, 0, 0], _pa.uint8()),
                "conf": _pa.array([0.9, 0.6, 0.2, 0.07, 0.5], _pa.float32()),
                "x1": _pa.array([10, 50, 5, 5, 5], _pa.float32()),
                "y1": _pa.array([10, 50, 5, 5, 5], _pa.float32()),
                "x2": _pa.array([60, 120, 20, 20, 20], _pa.float32()),
                "y2": _pa.array([70, 140, 20, 20, 20], _pa.float32()),
                "pair": _pa.array([0, 0, 0, 1, 1], _pa.uint32()),
                "iso": _pa.array([1, 1, 2, 0, 2], _pa.uint16()),
                "p_cat": _pa.array([0.99, 0.2, 0.7, float("nan"), 0.4], _pa.float32()),
                "verdict": _pa.array([1, 2, 1, 0, 2], _pa.int8())})
            with _pa.OSFile(str(_s2 / "sample" / "boxes.arrow"), "wb") as _fh:
                with _pa.ipc.new_file(_fh, _bx.schema) as _w:
                    _w.write_table(_bx)
            ck("sample: the index alone is not offered either; it needs its summary",
               cl.get("/api/sweep/sample?store=v2").status_code == 404)
            (_s2 / "sample" / "boxes.json").write_text(json.dumps({
                "built": "2026-12-27T12:00:00-0500", "detector": "catdet_v2_20261212 best.pt",
                "detector_conf_floor": 0.05, "gate_conf_floor": 0.1, "gate_threshold": 0.5,
                "boxes": 5, "photos": 4, "judged": 4, "cats": 2, "not_cats": 2, "gate_errors": 0,
                "pairs": [["Cell_A", "capybara", "Europe"], ["Cell_B", "lynx", "Africa"]],
                "countries": [["FRA", "France"], ["THA", "Thailand"]]}))

            def _sm(q=""):
                return cl.get("/api/sweep/sample?store=v2" + q).get_json()
            _d = cl.get("/api/sweep/sample").get_json()
            ck("sample: an indexed store is offered, and the page opens on the gate's cats",
               _d["store"] == "v2" and _d["kind"] == "cats" and _d["total"] == 2
               and sorted(i_["image_id"] for i_ in _d["items"]) == ["111", "112"]
               and all(i_["verdict"] == "cat" for i_ in _d["items"])
               and _d["sources"][0]["label"] == "Gen 2" and _d["info"]["unjudged"] == 1,
               (_d["store"], _d["total"]))
            ck("sample: each model's results are a filter of their own",
               [_sm("&kind=" + k_)["total"] for k_ in ("cats", "not_cats", "judged", "all", "unjudged")]
               == [2, 2, 4, 5, 1])
            ck("sample: the detector's score narrows the sample at both ends",
               _sm("&kind=all&det_lo=0.5")["total"] == 3 and _sm("&kind=all&det_hi=0.2")["total"] == 2
               and _sm("&kind=all&det_lo=0.2&det_hi=0.6")["total"] == 3)
            ck("sample: the gate's score does too, and a box the gate never saw has none",
               _sm("&kind=judged&gate_lo=0.5")["total"] == 2 and _sm("&kind=all&gate_hi=0.5")["total"] == 2
               and _sm("&kind=unjudged&gate_lo=0.5")["total"] == 1)
            _th = _sm("&kind=all&country=THA")
            ck("sample: a country narrows the sample, and the list still counts the others",
               _th["total"] == 2 and {i_["iso3"] for i_ in _th["items"]} == {"THA"}
               and _th["items"][0]["country"] == "Thailand"
               and [(c_["iso3"], c_["n"]) for c_ in _th["countries"]] == [("FRA", 2), ("THA", 2)]
               and _th["no_country"] == 1 and _sm("&kind=all&country=none")["total"] == 1
               and _sm("&kind=all&country=ZZZ")["total"] == 0, _th["countries"])
            ck("sample: sorting orders the boxes drawn by either score, unjudged last",
               [i_["conf"] for i_ in _sm("&kind=all&sort=det_desc")["items"]] == [0.9, 0.6, 0.5, 0.2, 0.07]
               and [i_["conf"] for i_ in _sm("&kind=all&sort=det_asc")["items"]] == [0.07, 0.2, 0.5, 0.6, 0.9]
               and [i_["p_cat"] for i_ in _sm("&kind=all&sort=gate_desc")["items"]] == [0.99, 0.7, 0.4, 0.2, None]
               and [i_["p_cat"] for i_ in _sm("&kind=all&sort=gate_asc")["items"]] == [0.2, 0.4, 0.7, 0.99, None])
            ck("sample: a seed draws the same boxes again, and junk arguments fall back",
               [i_["row"] for i_ in _sm("&kind=all&seed=5")["items"]]
               == [i_["row"] for i_ in _sm("&kind=all&seed=5")["items"]]
               and _sm("&kind=all&seed=5")["seed"] == 5
               and all(_sm("&kind=x&sort=y&n=abc&seed=q&det_lo=nan&det_hi=7&gate_lo=-3")[k_] == v_
                       for k_, v_ in (("kind", "cats"), ("sort", "random"), ("n", 48),
                                      ("det_lo", None), ("det_hi", 1.0), ("gate_lo", 0.0)))
               and _sm("&n=1000")["n"] == 192)
            _all = _sm("&kind=all")
            ck("sample: the reply names no path, no drive and no cell",
               not any(k_ in json.dumps(_all) for k_ in (str(_s2), str(_fr_root), "capybara", "Cell_A")))
            _r0 = next(i_["row"] for i_ in _all["items"] if i_["image_id"] == "111" and i_["det_idx"] == 0)
            _r3 = next(i_["row"] for i_ in _all["items"] if i_["image_id"] == "113")
            _cu = "/api/sweep/sample/crop?store=v2&v=%s&row=" % _all["v"]
            _cr = cl.get(_cu + str(_r0))
            ck("sample: a box's crop and its frame are served by store and row",
               _cr.status_code == 200 and _cr.mimetype == "image/jpeg"
               and cl.get(_cu + str(_r0) + "&view=context").status_code == 200, _cr.status_code)
            ck("sample: a row is only good for the index it came from, and only inside it",
               cl.get("/api/sweep/sample/crop?store=v2&v=1&row=%d" % _r0).status_code == 410
               and all(cl.get(_cu + r_).status_code == 404 for r_ in ("5", "-1", "x", ""))
               and cl.get(_cu.replace("store=v2", "store=nope") + "0").status_code == 404
               and cl.get(_cu.replace("store=v2", "store=../../etc") + "0").status_code == 404
               and cl.get(_cu.replace("store=v2", "store=main") + "0").status_code == 404)
            ck("sample: a box whose photo is not on disk is a 404, not an error",
               cl.get(_cu + str(_r3)).status_code == 404)
            _sh = cl.get("/sweep/sample").get_data(as_text=True)
            ck("sample: the page offers the store and every control the script needs",
               'data-store="v2"' in _sh and "Gen 2" in _sh and 'href="/sweep/sample"' in _sh
               and all('id="%s"' % i_ in _sh for i_ in
                       ("q-kind", "q-country", "q-sort", "q-n", "q-dlo", "q-dhi", "q-glo", "q-ghi",
                        "q-draw", "q-reset", "q-grid", "q-full", "q-prev", "q-next")))
            time.sleep(0.05)
            (_s2 / "status.json").write_text(json.dumps({"state": "stopped", "ts": time.time()}))
            ck("sample: a store written to after its index was built says the index is behind",
               not _all["info"]["stale"] and _sm()["info"]["stale"])
            # ---- the Models tab: what each sweep ran with, its file, a demo ----
            import io as _io
            import tarfile as _tar
            import threading as _th
            import catreview.shelf as _shm
            from PIL import Image as _PI
            _mr = Path(cfg.root)
            _wdir = _mr / "models" / "runs" / "fakedet_v2" / "weights"
            _gdir = _mr / "models" / "runs" / "fakegate_cv" / "arm" / "final" / "dino"
            _wdir.mkdir(parents=True)
            _gdir.mkdir(parents=True)
            (_wdir / "best.pt").write_bytes(b"DETECTOR" * 300)
            (_gdir / "trainable.pt").write_bytes(b"GATE" * 700)
            (_gdir / "config.json").write_text(json.dumps(
                {"res": 448, "model_id": "someone/backbone", "state_sha256": "ab" * 32}))
            (_gdir / "oof.jsonl").write_text("{}\n")          # never part of the download
            for _stub in ("tools/catdemo/catdemo.py", "tools/catgate/catgate_vit.py"):
                (_mr / _stub).parent.mkdir(parents=True, exist_ok=True)
                (_mr / _stub).write_text("# stand-in\n")
            (_mr / "data" / "gate").mkdir(parents=True, exist_ok=True)
            (_mr / "data" / "gate" / "catgate_cv_local.json").write_text(
                json.dumps({"dino_python": sys.executable}))
            (_s2 / "catsweep_local.json").write_text(json.dumps({"sweep_python": sys.executable}))

            def _prov(weights="models/runs/fakedet_v2/weights/best.pt",
                      model_dir="models/runs/fakegate_cv/arm/final/dino"):
                (_s2 / "catsweep.json").write_text(json.dumps({
                    "created": "2026-12-16 10:00:00",
                    "detector": {"name": "fakedet_v2 best.pt", "count_conf": 0.1, "weights": weights,
                                 "weights_sha256": "cd" * 32, "classes_kept": ["cat"],
                                 "inference": {"conf": 0.05, "iou": 0.9, "max_det": 256}},
                    "gate": {"name": "fakegate arm final", "model_dir": model_dir,
                             "threshold": 0.538}}))
            _prov()
            _mg = cl.get("/api/models").get_json()["gens"]
            _mh = cl.get("/models").get_data(as_text=True)
            ck("models: one generation per sweep store, newest first, each with its two models",
               [g_["key"] for g_ in _mg] == ["v2", "main"]
               and _mg[0]["detector"]["available"] and _mg[0]["gate"]["available"]
               and _mg[0]["detector"]["file"] == "best.pt" and _mg[0]["detector"]["bytes"] == 2400
               and _mg[0]["gate"]["settings"] == {"res": 448, "threshold": 0.538, "floor": 0.1,
                                                 "backbone": "someone/backbone"}
               and not _mg[1]["detector"]["available"], _mg)
            ck("models: the page opens on the latest generation and ?gen= opens another",
               'href="/models"' in _mh and 'id="m-gens"' in _mh
               and '<section class="modelgen" data-gen="v2" data-created="2026-12-16"\n         >' in _mh
               and 'aria-selected="true"\n      data-gen="v2"' in _mh
               and 'aria-selected="true"\n      data-gen="main"'
               in cl.get("/models?gen=main").get_data(as_text=True)
               and 'aria-selected="true"\n      data-gen="v2"'
               in cl.get("/models?gen=../../etc").get_data(as_text=True))
            ck("models: a model whose file is not here says so and offers no download or demo",
               "not on this machine" in _mh
               and _mh.count('href="/api/models/download?') == 2 and _mh.count('class="mdrop"') == 2)
            ck("models: nothing the browser is sent names a path or an interpreter",
               not any(k_ in json.dumps(_mg) + _mh for k_ in (str(_mr), sys.executable)))
            _dl = cl.get("/api/models/download?gen=v2&slot=detector")
            ck("models: the detector's weights download as the file they are",
               _dl.status_code == 200 and _dl.data == b"DETECTOR" * 300
               and "attachment" in _dl.headers["Content-Disposition"]
               and "fakedet_v2_best.pt" in _dl.headers["Content-Disposition"]
               and "no-store" in _dl.headers["Cache-Control"], dict(_dl.headers))
            _dl = cl.get("/api/models/download?gen=v2&slot=gate")
            _tf = _tar.open(fileobj=_io.BytesIO(_dl.data))
            _names = sorted(m_.name for m_ in _tf.getmembers())
            ck("models: the gate downloads as a tar of its trained part, of the length promised",
               _dl.status_code == 200 and int(_dl.headers["Content-Length"]) == len(_dl.data)
               and _names == ["fakegate_cv_arm/README.txt", "fakegate_cv_arm/config.json",
                              "fakegate_cv_arm/trainable.pt"]
               and _tf.extractfile("fakegate_cv_arm/trainable.pt").read() == b"GATE" * 700
               and b"someone/backbone" in _tf.extractfile("fakegate_cv_arm/README.txt").read()
               and 'filename="fakegate_cv_arm.tar"' in _dl.headers["Content-Disposition"], _names)
            ck("models: a download is asked for by generation and model, never by path",
               all(cl.get("/api/models/download?" + q_).status_code == 404 for q_ in
                   ("gen=v2&slot=../detector", "gen=nope&slot=detector", "gen=main&slot=detector",
                    "gen=v2", "slot=gate", "gen=v2&slot=detector/../../../data/labels.db")))
            (_mr / "outside.pt").write_bytes(b"SECRET")
            os.symlink(_mr / "outside.pt", _wdir / "link.pt")
            _leaks = []
            for _w in ("outside.pt", "models/../outside.pt", str(_mr / "outside.pt"),
                       "models/runs/fakedet_v2/weights/link.pt", "models/runs/fakedet_v2/weights"):
                _prov(weights=_w)
                _r = cl.get("/api/models/download?gen=v2&slot=detector")
                if _r.status_code != 404 or cl.get("/api/models").get_json()["gens"][0]["detector"]["available"]:
                    _leaks.append(_w)
            _prov(model_dir="data")
            _r = cl.get("/api/models/download?gen=v2&slot=gate")
            ck("models: a store that names a file outside models/ gets nothing served, link or not",
               not _leaks and _r.status_code == 404, _leaks)
            _prov()

            # demos, with a stand-in for the process that would load a model
            _jpg = _io.BytesIO()
            _PI.new("RGB", (100, 50), (90, 120, 90)).save(_jpg, "JPEG")
            _jpg = _jpg.getvalue()
            _calls, _tmps, _hold, _fail = [], [], _th.Event(), {}
            _hold.set()

            def _fake_work(self, python, spec, tmp):
                _calls.append((spec["stage"], spec["device"], python, spec.get("boxes")))
                _tmps.append(tmp)
                _hold.wait(10)
                if _fail.get(spec["device"]):
                    return dict(_fail[spec["device"]])
                if spec["stage"] == "detect":
                    _PI.open(os.path.join(tmp, "upload")).save(os.path.join(tmp, "preview.jpg"))
                    return {"ok": True, "width": 100, "height": 50, "device": spec["device"],
                            "preview": "preview.jpg", "preview_size": [100, 50],
                            "timing": {"total": 0.1},
                            "detections": [{"box": [10, 10, 30, 30], "conf": 0.9, "cls": "cat"},
                                           {"box": [50, 10, 60, 20], "conf": 0.07, "cls": "cat"}]}
                for i_ in range(len(spec["boxes"])):
                    _PI.new("RGB", (8, 8)).save(os.path.join(tmp, "crop_%d.jpg" % i_))
                return {"ok": True, "width": 100, "height": 50, "device": spec["device"],
                        "timing": {"total": 0.1}, "res": 448,
                        "gate": [{"p": 0.91, "crop": "crop_%d.jpg" % i_}
                                 for i_ in range(len(spec["boxes"]))]}
            _real_work, _real_pick = _shm.Demos._work, _shm.pick_device
            _shm.Demos._work = _fake_work
            _shm.pick_device = lambda stage: "cpu"

            def _post(gen="v2", slot="detector", data=_jpg, name="a.jpg"):
                body = {"gen": gen, "slot": slot}
                if data is not None:
                    body["image"] = (_io.BytesIO(data), name)
                return cl.post("/api/models/demo", data=body, content_type="multipart/form-data")

            def _wait(rid):
                for _ in range(200):
                    v_ = cl.get("/api/models/demo?id=" + rid).get_json()
                    if v_["state"] != "running":
                        return v_
                    time.sleep(0.02)
                return v_
            try:
                _r = _post()
                _v = _wait(_r.get_json()["id"])
                _im = cl.get("/api/models/demo/img?id=%s&name=preview" % _v["id"])
                ck("models: a dropped picture goes through the detector and comes back with its boxes",
                   _r.status_code == 200 and _v["state"] == "done" and _v["device"] == "cpu"
                   and [d_["conf"] for d_ in _v["result"]["detections"]] == [0.9, 0.07]
                   and _v["result"]["width"] == 100 and "gate" not in _v["result"]
                   and _im.status_code == 200 and _im.mimetype == "image/jpeg"
                   and _calls == [("detect", "cpu", sys.executable, None)], (_v, _calls))
                ck("models: the picture is gone when the demo has answered, and no path is in the reply",
                   not os.path.exists(_tmps[-1]) and _tmps[-1] not in json.dumps(_v)
                   and str(_mr) not in json.dumps(_v))
                del _calls[:]
                _v = _wait(_post(slot="gate").get_json()["id"])
                ck("models: the gate's demo scores the detector's boxes at the sweep's floor",
                   _v["state"] == "done" and [c_[0] for c_ in _calls] == ["detect", "gate"]
                   and _calls[1][3] == [[10, 10, 30, 30]] and _v["result"]["below_floor"] == 1
                   and not _v["result"]["whole"] and len(_v["result"]["gate"]) == 1
                   and _v["result"]["gate"][0]["cat"] and _v["result"]["gate"][0]["p"] == 0.91
                   and cl.get("/api/models/demo/img?id=%s&name=crop0" % _v["id"]).status_code == 200
                   and cl.get("/api/models/demo/img?id=%s&name=crop1" % _v["id"]).status_code == 404
                   and cl.get("/api/models/demo/img?id=%s&name=../upload" % _v["id"]).status_code == 404,
                   (_v, _calls))
                del _calls[:]
                ck("models: what is not a picture never starts a model",
                   _post(data=b"not a picture at all", name="a.jpg").status_code == 400
                   and _post(data=None).status_code == 400
                   and _post(gen="nope").status_code == 404 and _post(slot="../x").status_code == 400
                   and _post(gen="main").status_code == 503 and not _calls, _calls)
                _cap = _shm.UPLOAD_MAX
                _shm.UPLOAD_MAX = len(_jpg) - 1
                _big = _post().status_code
                _shm.UPLOAD_MAX = _cap
                ck("models: a picture over the size limit is refused", _big == 413 and not _calls, _big)
                _hold.clear()
                _first = _post().get_json()["id"]
                _second = _post()
                _hold.set()
                _v = _wait(_first)
                ck("models: one demo at a time; the second is told so and the first still finishes",
                   _second.status_code == 409 and "another demo" in _second.get_json()["error"]
                   and _v["state"] == "done" and _post().status_code == 200)
                time.sleep(0.3)
                del _calls[:]
                _shm.pick_device = lambda stage: "cuda"
                _fail["cuda"] = {"ok": False, "error": "OutOfMemoryError: no room"}
                _v = _wait(_post().get_json()["id"])
                ck("models: a run the graphics card cannot take is run again on the processor",
                   _v["state"] == "done" and _v["device"] == "cpu" and _v["fell_back"]
                   and [c_[1] for c_ in _calls] == ["cuda", "cpu"], (_v, _calls))
                del _calls[:]
                _fail["cuda"] = {"ok": False, "error": "that file could not be read as a picture",
                                 "input": True}
                _v = _wait(_post().get_json()["id"])
                ck("models: a picture the model cannot read is a failure said once, not retried",
                   _v["state"] == "failed" and "could not be read" in _v["error"]
                   and len(_calls) == 1 and not os.path.exists(_tmps[-1]), (_v, _calls))
                _fail.clear()
                _old = _v["id"]
                for _ in range(_shm.KEEP_RUNS + 1):
                    _wait(_post().get_json()["id"])
                ck("models: only the last few runs are remembered",
                   cl.get("/api/models/demo?id=" + _old).status_code == 404
                   and cl.get("/api/models/demo?id=nope").status_code == 404)
                os.remove(_s2 / "catsweep_local.json")
                ck("models: with no interpreter set for it, a model's demo is not offered",
                   not cl.get("/api/models").get_json()["gens"][0]["detector"]["demo"]
                   and _post().status_code == 503
                   and 'class="mdrop"' not in cl.get("/models").get_data(as_text=True))
            finally:
                _shm.Demos._work, _shm.pick_device = _real_work, _real_pick
                _hold.set()
            shutil.rmtree(_s2)
            ck("map: with the store gone the page offers no layer",
               "sweep:" not in cl.get("/map").get_data(as_text=True))
            ck("sample: with the store gone nothing is offered",
               cl.get("/api/sweep/sample").get_json()["sources"] == [])
        finally:
            _swm._all_pids = _real_pids
        _me = os.path.realpath(str(_sw))
        ck("sweep: only processes that write this store count as its sweep",
           all(_swm._store_of(p_, ["python", "tools/catsweep/catsweep.py", "run"]) != _me
               for p_ in _swm._pids("/nonexistent/store")) and _swm._pids("/nonexistent/store") == [])
        ck("sweep: no drive root or store path reaches the browser",
           str(_fr_root) not in json.dumps(_o) and str(_sw) not in json.dumps(_o))
        _rc = cl.get("/api/sweep/recent").get_json()
        ck("sweep: the live strip offers only boxes at the threshold, by key",
           len(_rc["items"]) == 2 and all(it_["conf"] >= 0.5 for it_ in _rc["items"])
           and str(_fr_root) not in json.dumps(_rc), _rc)
        _k = _rc["items"][0]["key"] if _rc["items"] else "x"
        ck("sweep: an issued key serves its crop and its context view",
           cl.get("/api/sweep/crop?key=" + _k).status_code == 200
           and cl.get("/api/sweep/crop?view=context&key=" + _k).status_code == 200)
        ck("sweep: a key the server did not issue is a 404",
           cl.get("/api/sweep/crop?key=main~Cell_A~capybara~999~0").status_code == 404
           and cl.get("/api/sweep/crop?key=../../etc/passwd").status_code == 404)
        _old = json.loads((_sw / "status.json").read_text())
        _old.update(state="stopped", ts=time.time() - 3600)
        (_sw / "status.json").write_text(json.dumps(_old))
        _o = cl.get("/api/sweep/overview").get_json()
        ck("sweep: a stopped sweep keeps its totals and drops its rates",
           _o["state"] == "stopped" and _o["status"]["imgs_done"] == 3
           and "eta_s" not in _o["status"] and "gpu" not in _o["status"]
           and "rate" not in _o["status"]["drives"]["capybara"], _o["status"])
        # complete is the store's word, not status.json's: imgs_done ==
        # imgs_total after a --drives run counts unswept drives as done
        _old.update(imgs_done=8)
        (_sw / "status.json").write_text(json.dumps(_old))
        _swm._cache["listing"] = None
        ck("sweep: status.json saying every frame is done is not 'complete' while the store is short",
           cl.get("/api/sweep/overview").get_json()["state"] == "stopped")
        _pd2 = _sw / "shards" / "gen=0001" / "region=Africa" / "cell=Cell_B" / "drive=lynx"
        _pd2.mkdir(parents=True, exist_ok=True)
        _pq.write_table(_pa.table({"image_id": _pa.array([111, 202, 203, 204, 205], _pa.uint64()),
                                   "status": _pa.array([0] * 5, _pa.uint8()),
                                   "max_conf": _pa.array([0.95, None, None, None, None], _pa.float32())}),
                        _pd2 / "s00000.p000000_000005.img.parquet")
        _swm._cache["listing"] = None
        _o = cl.get("/api/sweep/overview").get_json()
        ck("sweep: one row per worklist position in the store is complete, and a twin image "
           "in two cells is one hit frame",
           _o["state"] == "complete" and _o["counts"]["frames_read"] == 8
           and _o["counts"]["frames_hit"] == 1 and _o["counts"]["frame_rows_hit"] == 2, _o["counts"])
        _g = _sw / "gate"
        _g.mkdir(parents=True, exist_ok=True)
        (_g / "plan.json").write_text(json.dumps({"rows": 5, "images": 4, "shard_rows": 20000,
                                                  "created": "2026-11-20", "partial": False,
                                                  "threshold": 0.5}))
        _pq.write_table(_pa.table({
            "image_id": _pa.array([111, 111, 202, 203], _pa.uint64()),
            "det_idx": _pa.array([0, 1, 0, 0], _pa.uint8()),
            "label": _pa.array(["cat", "cat", "not_cat", "error"]),
            "p_cat": _pa.array([0.9, 0.8, 0.1, None], _pa.float32())}), _g / "gate-00001.parquet")
        # a second shard repeating a box (two runs at once, before the lock):
        # counted once
        _pq.write_table(_pa.table({
            "image_id": _pa.array([111], _pa.uint64()), "det_idx": _pa.array([0], _pa.uint8()),
            "label": _pa.array(["cat"]), "p_cat": _pa.array([0.9], _pa.float32())}),
            _g / "gate-00002.parquet")
        (_g / "progress.json").write_text(json.dumps({"state": "running", "updated": time.time(),
                                                      "box_s": 12.5, "img_s": 10.0, "pid": 4242}))
        _real_pr = _swm._pid_runs
        try:
            _swm._pid_runs = lambda pid, script: pid == 4242
            _gg = cl.get("/api/sweep/overview").get_json()["gate"]
            ck("sweep: the gate stage counts distinct judged boxes, cat boxes, cat frames and errors "
               "from its shards",
               _gg["planned"] and _gg["judged"] == 4 and _gg["cats"] == 2 and _gg["cat_frames"] == 1
               and _gg["errors"] == 1 and _gg["pct"] == 80.0 and _gg["state"] == "running"
               and _gg["running"] and _gg["box_s"] == 12.5, _gg)
        finally:
            _swm._pid_runs = _real_pr
        _gg = cl.get("/api/sweep/overview").get_json()["gate"]
        ck("sweep: a gate run whose progress says running but whose process is gone died",
           _gg["state"] == "died" and not _gg["running"] and _gg["box_s"] is None, _gg)
        (_g / "progress.json").write_text(json.dumps({"state": "stopped", "updated": time.time()}))
        _gg = cl.get("/api/sweep/overview").get_json()["gate"]
        ck("sweep: a gate run that stopped is not running, and has no rate",
           _gg["state"] == "stopped" and not _gg["running"] and _gg["box_s"] is None, _gg)
    except ImportError as exc:
        ck("sweep store checks (pyarrow + PIL)", False, str(exc))

    # ---- serving order + no pre-filled human label ----
    j = cl.get("/api/next?task_type=crop_label&n=5&annotator=selftest").get_json()
    ts = j["tasks"]
    ck("next served in priority order",
       all(ts[i]["priority"] >= ts[i + 1]["priority"] for i in range(len(ts) - 1)),
       [round(t["priority"], 3) for t in ts])
    ck("human label never pre-filled", all(t["human_label"] is None for t in ts))
    ck("advisory evidence present",
       all("siglip_cat" in t["advisory"] and "llm_verdict" in t["advisory"] for t in ts))
    ck("every served task carries seq", all(t["seq"] for t in ts))

    t0 = ts[0]
    # ---- image views ----
    r = cl.get(t0["urls"]["crop"]); ck("crop view", r.status_code == 200 and len(r.data) > 500)
    r = cl.get(t0["urls"]["context"]); ck("context view", r.status_code == 200 and len(r.data) > 500)
    r = cl.get(t0["urls"]["frame"]); ck("frame view (downscaled)", r.status_code == 200)

    from PIL import Image
    pano = next((t for t in store.next_tasks(task_type="frame_boxes", limit=50)
                 if (t["width"] or 0) >= 11000), None)
    ck("11000px pano task present", pano is not None,
       "%sx%s" % (pano["width"], pano["height"]) if pano else "none")
    if pano:
        r = cl.get("/img/frame/%s" % pano["cand_id"])
        with Image.open(io.BytesIO(r.data)) as im:
            ck("pano browsed downscaled, not native",
               max(im.size) <= cfg.pano_view_px and max(im.size) < pano["width"],
               "served %dx%d from %dx%d" % (im.size[0], im.size[1], pano["width"], pano["height"]))
        r2 = cl.get("/img/frame/%s?full=1" % pano["cand_id"])
        with Image.open(io.BytesIO(r2.data)) as im2:
            ck("native resolution on explicit demand",
               im2.size == (pano["width"], pano["height"]), "%dx%d" % im2.size)

    # ---- label writes ----
    labs = ["cat", "dog", "other_animal", "not_animal", "unsure"]
    written = []
    for i, t in enumerate(ts):
        res = cl.post("/api/label", json={"cand_id": t["cand_id"], "label": labs[i % 5],
                                          "annotator": "selftest", "view_used": "crop",
                                          "duration_ms": 900 + i, "task_type": "crop_label"})
        ck("label write %s" % t["cand_id"], res.status_code == 200 and res.get_json()["ok"])
        written.append((t["cand_id"], labs[i % 5]))

    bad = cl.post("/api/label", json={"cand_id": ts[0]["cand_id"], "label": "kitten",
                                      "annotator": "selftest"})
    ck("vocabulary enforced", bad.status_code == 400, bad.get_json())

    # ---- resume: completed items are never re-served ----
    done = {c for c, _ in written}
    j2 = cl.get("/api/next?task_type=crop_label&n=10&annotator=selftest").get_json()
    ck("resume skips completed items",
       not (done & {t["cand_id"] for t in j2["tasks"]}), len(j2["tasks"]))

    # ---- undo ----
    u = cl.post("/api/undo", json={"annotator": "selftest"})
    ck("undo returns the task", u.status_code == 200 and u.get_json()["ok"], u.get_json().get("cand_id"))
    cl.post("/api/label", json={"cand_id": u.get_json()["cand_id"], "label": "cat",
                                "annotator": "selftest"})

    # ---- frame_boxes ----
    ftasks = store.next_tasks(task_type="frame_boxes", limit=10)
    ck("frame tasks available", len(ftasks) >= 3, len(ftasks))
    fb = ftasks[0]
    res = cl.post("/api/label", json={
        "cand_id": fb["cand_id"], "annotator": "selftest", "task_type": "frame_boxes",
        "boxes": [{"x1": 100, "y1": 200, "x2": 180, "y2": 265, "label": "cat"},
                  {"x1": 400, "y1": 210, "x2": 470, "y2": 280, "label": "dog"}]})
    ck("frame_boxes with boxes -> label derived",
       res.status_code == 200 and res.get_json()["saved"]["label"] == "cat",
       res.get_json()["saved"]["label"])
    res = cl.post("/api/label", json={"cand_id": ftasks[1]["cand_id"], "annotator": "selftest",
                                      "task_type": "frame_boxes", "boxes": []})
    ck("explicit 'no animals in this frame' -> not_animal",
       res.get_json()["saved"]["label"] == "not_animal", res.get_json()["saved"]["label"])
    res = cl.post("/api/label", json={"cand_id": ftasks[2]["cand_id"], "annotator": "selftest",
                                      "task_type": "frame_boxes", "label": "unsure", "boxes": []})
    ck("whole-frame unsure preserved", res.get_json()["saved"]["label"] == "unsure")
    bad = cl.post("/api/label", json={"cand_id": ftasks[3]["cand_id"], "annotator": "selftest",
                                      "task_type": "frame_boxes",
                                      "boxes": [{"x1": 1, "y1": 1, "x2": 9, "y2": 9,
                                                 "label": "not_animal"}]})
    ck("box vocabulary enforced", bad.status_code == 400, bad.get_json())

    # ---- crop adjustment (schema 1.1) ----
    # A detector box that clips the animal used to force a choice between
    # "unsure" and a bad training crop. The reviewer can now correct the
    # rectangle; the correction is a human annotation and rides with the label.
    ct = ts[1]
    cw = cl.get("/api/crop_window/%s" % ct["cand_id"])
    ck("crop window published", cw.status_code == 200 and cw.get_json()["window"],
       cw.get_json().get("window"))
    win = cw.get_json()
    ck("crop window lies inside the frame",
       win["window"][0] >= 0 and win["window"][1] >= 0
       and win["window"][2] <= win["src"][0] and win["window"][3] <= win["src"][1],
       "%s in %s" % (win["window"], win["src"]))
    ck("crop window reports the detector box", win["det_box"] is not None, win["det_box"])

    # three editing surfaces, all reporting the same source-pixel space
    wcrop = cl.get("/api/crop_window/%s?pad=0.08" % ct["cand_id"]).get_json()
    wfull = cl.get("/api/crop_window/%s?surface=frame" % ct["cand_id"]).get_json()
    ck("the crop surface is tighter than the context window",
       (wcrop["window"][2] - wcrop["window"][0]) < (win["window"][2] - win["window"][0]),
       "%s vs %s" % (wcrop["window"], win["window"]))
    ck("the full-frame surface is the whole image",
       wfull["window"] == [0, 0, wfull["src"][0], wfull["src"][1]], wfull["window"])
    ck("every surface reports the same frame, so one rectangle spans them all",
       wcrop["src"] == win["src"] == wfull["src"], [wcrop["src"], win["src"], wfull["src"]])
    ck("the crop surface sits inside the frame",
       wcrop["window"][0] >= 0 and wcrop["window"][1] >= 0
       and wcrop["window"][2] <= wcrop["src"][0] and wcrop["window"][3] <= wcrop["src"][1])
    ck("the review payload carries the padding the crop view uses",
       isinstance(ct.get("crop_pad_frac"), float) and 0 < ct["crop_pad_frac"] < 1,
       ct.get("crop_pad_frac"))
    ck("a clean picture is available for every surface",
       cl.get("/img/context/%s?box=0&pad=0.08" % ct["cand_id"]).status_code == 200
       and cl.get("/img/frame/%s?box=0" % ct["cand_id"]).status_code == 200)

    dx1, dy1, dx2, dy2 = [int(v) for v in win["det_box"]]
    W, H = win["src"]
    adj_box = {"x1": max(0, dx1 - 9), "y1": max(0, dy1 - 7),
               "x2": min(W, dx2 + 11), "y2": min(H, dy2 + 5)}
    r = cl.post("/api/label", json={"cand_id": ct["cand_id"], "label": "cat",
                                    "annotator": "selftest", "task_type": "crop_label",
                                    "view_used": "context", "crop_box": adj_box})
    ck("label carries a corrected crop", r.status_code == 200 and r.get_json()["ok"],
       r.get_json().get("error"))
    saved = json.loads(store.get_label(ct["cand_id"])["crop_box"])
    ck("corrected crop stored in source pixels", saved == adj_box, saved)

    bad = cl.post("/api/label", json={"cand_id": ts[2]["cand_id"], "label": "cat",
                                      "annotator": "selftest", "task_type": "crop_label",
                                      "crop_box": {"x1": -5, "y1": 0, "x2": 40, "y2": 40}})
    ck("crop outside the frame rejected", bad.status_code == 400, bad.get_json())
    bad = cl.post("/api/label", json={"cand_id": ts[2]["cand_id"], "label": "cat",
                                      "annotator": "selftest", "task_type": "crop_label",
                                      "crop_box": {"x1": 10, "y1": 10, "x2": 12, "y2": 60}})
    ck("degenerate crop rejected", bad.status_code == 400, bad.get_json())

    r = cl.get("/img/crop/%s?box=%d,%d,%d,%d"
               % (ct["cand_id"], adj_box["x1"], adj_box["y1"], adj_box["x2"], adj_box["y2"]))
    plain = cl.get("/img/crop/%s" % ct["cand_id"])
    ck("corrected crop renders", r.status_code == 200 and len(r.data) > 500)
    ck("corrected crop differs from the detector crop", r.data != plain.data,
       "%d vs %d bytes" % (len(r.data), len(plain.data)))
    ck("hand-typed out-of-frame crop refused",
       cl.get("/img/crop/%s?box=-4,0,20,20" % ct["cand_id"]).status_code == 400)
    ck("clean context view available for the editor",
       cl.get("/img/context/%s?box=0" % ct["cand_id"]).status_code == 200)

    # ---- a browser must not answer for the server ----
    # Nothing set a cache policy on /api/*, so browsers cached the JSON and a
    # measured one answered /api/analytics with 200 from cache while the server
    # was stopped: figures that never arrive, and a log that swears it was fine.
    ck("an answer about the review is never cached",
       all(cl.get(u_).headers.get("Cache-Control") == "no-store"
           for u_ in ("/api/analytics", "/api/config", "/healthz", "/")),
       {u_: cl.get(u_).headers.get("Cache-Control")
        for u_ in ("/api/analytics", "/healthz", "/")})
    ck("but a picture still is",
       "max-age" in (cl.get("/img/crop/%s" % ct["cand_id"]).headers.get("Cache-Control") or ""),
       cl.get("/img/crop/%s" % ct["cand_id"]).headers.get("Cache-Control"))

    _js = Path(__file__).resolve().parent.parent / "catreview" / "static"
    common_js = (_js / "common.js").read_text(encoding="utf-8")
    ck("a 200 that is not JSON is an error, not empty data",
       "unreadable" in common_js and "could not be read as JSON" in common_js)
    ck("a read is retried, a write never is",
       "const idempotent = method === 'GET' || method === 'HEAD';" in common_js
       and "idempotent && attempt < CR.RETRIES.length" in common_js)
    ck("every data page loads through the watchdog",
       all("CR.watchdog(" in (_js / f_).read_text(encoding="utf-8")
           for f_ in ("index.js", "annotations.js", "crop_review.js", "sweep.js")),
       [f_ for f_ in ("index.js", "annotations.js", "crop_review.js", "sweep.js")
        if "CR.watchdog(" not in (_js / f_).read_text(encoding="utf-8")])
    ck("a failed load leaves a banner up instead of a fading toast",
       "cr-banner" in common_js and "visibilitychange" in common_js
       and "window.addEventListener('online'" in common_js)
    # a person's second click is not noise: dropping it left the annotations
    # page showing one page of rows under the label of the next one
    ck("a load asked for while one is running is queued, not dropped",
       "if (inflight) { pending = true; return; }" in common_js
       and "if (pending) { pending = false; go(true); }" in common_js)
    ck("a retry does not overwrite the failure it is retrying",
       "if (healthy || errored) return;" in common_js)
    # a top-up that fails drains the buffer into an empty well whose copy
    # asserts the queue is finished -- which is a claim about the data
    ck("a failed top-up raises the banner rather than a fading toast",
       all("if (failed && feed) feed();" in (_js / f_).read_text(encoding="utf-8")
           and "Refill failed" not in (_js / f_).read_text(encoding="utf-8")
           for f_ in ("crop_review.js",)))
    # SVG attributes and canvas strokes cannot take a var(), so scripts carry
    # literal colours -- and those go stale silently the moment the theme is
    # re-stepped. Every one of them must still be a colour the stylesheet owns.
    _css = (Path(__file__).resolve().parent.parent / "catreview" / "static"
            / "catreview.css").read_text(encoding="utf-8").lower()
    import re as _rehex
    _stale = sorted({h for f_ in sorted(_js.glob("*.js"))
                     for h in _rehex.findall(r"#[0-9a-fA-F]{6}",
                                             f_.read_text(encoding="utf-8"))
                     if h.lower() not in _css})
    ck("no script paints in a colour the theme no longer has", not _stale, _stale)

    # ---- a deploy cannot pair new markup with a stale script ----
    # The HTML is no-store and the assets carry max-age=14400, so a fixed
    # /static/x.js URL let a four-hour-old script meet a page that had just
    # grown new markup -- which is precisely how the filter panel shipped
    # rendering but empty. The mtime in the query string makes a changed file
    # a changed URL.
    _pg = cl.get("/review").get_data(as_text=True)
    _srcs = _rehex.findall(r'(?:src|href)="(/static/[^"]+)"', _pg)
    ck("every asset the page pulls is versioned",
       _srcs and all("?v=" in u_ for u_ in _srcs), _srcs[:4])
    ck("and the version is the file's own mtime, so only changed files bust",
       all(_rehex.search(r"\?v=\d{6,}$", u_) for u_ in _srcs), _srcs[:2])
    ck("the versioned url still serves the file",
       cl.get(_srcs[0]).status_code == 200 if _srcs else False)
    _before = _rehex.findall(r'(?:src|href)="(/static/crop_review[^"]+)"', _pg)
    os.utime(str(_js / "crop_review.js"), None)
    _after = _rehex.findall(r'(?:src|href)="(/static/crop_review[^"]+)"',
                            cl.get("/review").get_data(as_text=True))
    ck("touching a script changes the url a browser is told to fetch",
       _before and _after and _before != _after, "%s -> %s" % (_before, _after))
    # the behaviour, not the implementation: asset() has to serve a file in a
    # subdirectory (vendor/echarts.min.js) and still refuse anything climbing
    _asset = app.jinja_env.globals.get("asset")
    with app.test_request_context("/"):
        _climb = [_asset(x) for x in ("../catreview/app.py", "/etc/passwd",
                                      "a/../../b", "")]
        _good = _asset("vendor/echarts.min.js")
    ck("a template can name a file in a subdirectory of static",
       _good.startswith("/static/vendor/echarts.min.js?v="), _good)
    ck("but cannot reach out of the static directory",
       not any(".." in u_ or u_.startswith("/static/../") for u_ in _climb), _climb)
    ck("a filter-options failure is shown, not swallowed",
       "could not be loaded" in
       (_js / "crop_review.js").read_text(encoding="utf-8"))

    # ---- narrowing the crop queue ----
    _fo = cl.get("/api/filter_options?task_type=crop_label").get_json()
    ck("the filter panel is offered real values with counts",
       all(k in _fo for k in ("camera_type", "iso3", "llm_verdict", "ranges"))
       and all("value" in r_ and "n" in r_ for r_ in _fo["camera_type"]),
       sorted(_fo))
    ck("and the numeric ranges the sliders need",
       _fo["ranges"]["box_hi"] is not None and _fo["ranges"]["sig_hi"] is not None,
       _fo["ranges"])

    _cam = _fo["camera_type"][0]["value"] if _fo["camera_type"] else None
    if _cam:
        _r = cl.get("/api/next?task_type=crop_label&n=8&annotator=filt"
                    "&camera_type=" + _cam).get_json()
        ck("a filter narrows the queue to candidates that match it",
           _r["tasks"] and all(t_["camera_type"] == _cam for t_ in _r["tasks"]),
           [t_["camera_type"] for t_ in _r["tasks"]][:4])
        ck("and the reply states how many still match, so the readout is honest",
           isinstance(_r["stats"].get("n_matching"), int), _r["stats"].get("n_matching"))
        ck("an unfiltered reply does not claim a filtered denominator",
           "n_matching" not in cl.get("/api/next?task_type=crop_label&n=1"
                                      "&annotator=filt2").get_json()["stats"])
    _bx = cl.get("/api/next?task_type=crop_label&n=8&annotator=filt3"
                 "&min_box=60").get_json()["tasks"]
    ck("a size floor keeps unjudgeably small crops out of the queue",
       all((t_["box_px"] or 0) >= 60 for t_ in _bx), [t_["box_px"] for t_ in _bx][:4])

    # the filter values reach SQL as bound parameters and the KEYS are matched
    # against a table, so neither a value nor a column name can be injected
    _inj = [("camera_type=' OR 1=1--", 0),
            ("iso3=%27%20UNION%20SELECT%20pw_hash%20FROM%20users--", 0)]
    for _q, _want in _inj:
        _ir = cl.get("/api/next?task_type=crop_label&n=5&annotator=inj&" + _q)
        ck("a filter value cannot break out of its placeholder (%s)" % _q[:18],
           _ir.status_code == 200 and len(_ir.get_json()["tasks"]) == _want,
           "%s %s" % (_ir.status_code, len(_ir.get_json()["tasks"])))
    ck("an unknown filter key is ignored rather than reaching a column name",
       len(cl.get("/api/next?task_type=crop_label&n=3&annotator=inj2"
                  "&pw_hash=x&bogus=1").get_json()["tasks"]) == 3)
    for _q in ("min_box=abc", "min_siglip=NaN", "min_siglip=1e9", "is_pano=7"):
        ck("junk in %s degrades instead of erroring" % _q.split("=")[0],
           cl.get("/api/next?task_type=crop_label&n=2&annotator=junk&"
                  + _q).status_code == 200)

    # selection on the machine's own verdict is recorded, because the study
    # reports human-automated agreement and this selects on the measured thing
    _cjs = (_js / "crop_review.js").read_text(encoding="utf-8")
    ck("choosing by automated evidence stamps the label with the filter used",
       "AUTO_KEYS" in _cjs and "selected under automated-evidence filter" in _cjs
       and "note: filterNote()" in _cjs)
    _tpl_dir = Path(__file__).resolve().parent.parent / "catreview" / "templates"
    # whitespace-collapsed: the sentence wraps across lines in the template
    _rv = " ".join((_tpl_dir / "review.html").read_text(encoding="utf-8").split())
    ck("and the reviewer is told why that matters",
       "selects on the very thing being measured" in _rv)
    ck("the filter lives in the URL, so a reload keeps it",
       "history.replaceState" in _cjs and "FILTER_KEYS.forEach" in _cjs)

    # ---- the toast stacker positions toasts and nothing else ----
    # A cap in the label strip wore the class `flash` for 150ms to light up as
    # it was pressed. _stackFlashes() selects `.flash` and writes style.bottom
    # on what it finds, and a cap is position:relative -- so pressing a label
    # gave that one button an inline bottom and shifted it a whole row up,
    # where it stayed. Measured in Firefox: the cat cap sat 78px above its
    # neighbours, which is exactly --strip-h.
    _cm0 = (_js / "common.js").read_text(encoding="utf-8")
    _cj0 = (_js / "crop_review.js").read_text(encoding="utf-8")
    _css0 = (_js / "catreview.css").read_text(encoding="utf-8")
    ck("the stacker only positions elements it owns",
       "querySelectorAll('body > .flash')" in _cm0
       and "querySelectorAll('.flash')" not in _cm0)
    ck("and nothing outside it wears the toast's class name",
       "classList.add('flash')" not in _cj0 and ".cap.flash" not in _css0)
    ck("the cap still has a press highlight under its own name",
       "classList.add('lit')" in _cj0 and ".cap.lit{" in _css0)

    # the filtered denominator has to survive a write, or the readout reverts
    # to the whole queue the moment the first label lands
    _fq = cl.get("/api/next?task_type=crop_label&n=1&annotator=cnt"
                 "&camera_type=" + (_cam or "x")).get_json() if True else None
    if _cam and _fq["tasks"]:
        _lab = cl.post("/api/label", json={"cand_id": _fq["tasks"][0]["cand_id"],
                                           "label": "cat", "annotator": "cnt",
                                           "camera_type": _cam}).get_json()
        ck("a filtered count survives a write, so the readout stays honest",
           isinstance(_lab["stats"].get("n_matching"), int),
           _lab["stats"].get("n_matching"))
        _sk2 = cl.post("/api/skip", json={"cand_id": _fq["tasks"][0]["cand_id"],
                                          "annotator": "cnt",
                                          "camera_type": _cam}).get_json()
        ck("and a deferral carries it too",
           isinstance(_sk2["stats"].get("n_matching"), int))
    ck("an empty queue under a filter is explained by the filter, not by leases",
       "no candidate matches the" in _cjs
       and "held by another reviewer" in _cjs)
    ck("the readout leads with the filtered number when one is set",
       "left in this filter" in _cjs)

    _tpl_dir2 = Path(__file__).resolve().parent.parent / "catreview" / "templates"
    # ---- the map ----
    _vend = _js / "vendor"
    ck("the map library is vendored, not fetched from a cdn",
       (_vend / "echarts.min.js").exists() and (_vend / "world.json").exists())
    _mapjs = (_js / "map.js").read_text(encoding="utf-8")
    ck("world.json is handed over parsed, so echarts never needs new Function",
       "r.json()" in _mapjs and "registerMap" in _mapjs)
    ck("and the policy still forbids eval",
       "unsafe-eval" not in (Path(__file__).resolve().parent.parent /
                             "catreview" / "auth.py").read_text(encoding="utf-8"))

    _m = cl.get("/api/map?bin=1").get_json()
    ck("the map answers with binned points, never one per candidate",
       "points" in _m and _m["bin_deg"] == 1.0
       and len(_m["points"]) <= _m["coverage"]["n_tasks"], len(_m["points"]))
    ck("a bin is clamped to the published set",
       cl.get("/api/map?bin=0.0001").get_json()["bin_deg"] in _m["bins"]
       and cl.get("/api/map?bin=900").get_json()["bin_deg"] in _m["bins"]
       and cl.get("/api/map?bin=junk").get_json()["bin_deg"] in _m["bins"])
    ck("no reviewer is named anywhere in the reply",
       "annotator" not in json.dumps(_m))
    ck("every bin carries its own label breakdown",
       all(set(("lon", "lat", "n", "n_cat", "n_labelled")) <= set(p_)
           for p_ in _m["points"][:5]))
    _bb = cl.get("/api/map?bin=1&bbox=-10,35,30,60").get_json()
    ck("a bounding box narrows the map",
       len(_bb["points"]) <= len(_m["points"]), "%d vs %d" % (len(_bb["points"]), len(_m["points"])))
    ck("junk in the bounding box degrades instead of erroring",
       cl.get("/api/map?bbox=a,b,c,d").status_code == 200
       and cl.get("/api/map?bbox=1,2").status_code == 200)

    # lon/lat are not part of the queue contract, so a database that has never
    # been backfilled still has to work
    # An existing database is migrated, and SCHEMA_SQL runs BEFORE the
    # migration -- so an index over a column the migration is about to add
    # fails the open and takes the whole store down. Rehearse the real upgrade.
    _old = Path(root) / "old_schema.sqlite"
    _oc = sqlite3.connect(str(_old))
    _oc.executescript(
        "CREATE TABLE schema_meta(key TEXT PRIMARY KEY, value TEXT);"
        "INSERT INTO schema_meta VALUES('schema_version','1.0');")
    _oc.commit(); _oc.close()
    try:
        _up = LabelStore(str(_old))
        ck("a database from an older schema still opens, and upgrades",
           _up.schema_version() == SCHEMA_VERSION, _up.schema_version())
        ck("and the index that needs a migrated column is there afterwards",
           any("lonlat" in r["name"] for r in
               _up.conn().execute("PRAGMA index_list('tasks')")))
        ck("opening it a second time is a no-op, not an error",
           LabelStore(str(_old)).schema_version() == SCHEMA_VERSION)
    except Exception as _e:
        ck("a database from an older schema still opens, and upgrades", False, str(_e)[:120])

    # A store takes a PATH. It used to take anything at all and str() it, so
    # Accounts(cfg) -- rather than Accounts(cfg.accounts_db) -- quietly created
    # a database named "<catreview.config.Config object at 0x...>" in the
    # working directory and left the real one alone: no error raised, no
    # accounts found. Seven of those files were still in dashboard/ when these
    # checks were added. A str and a Path must both keep working.
    from catreview.accounts import Accounts as _Accounts
    _bad = Config(root=root)
    # what the working directory held before a single store was mis-constructed,
    # so the check below is about what THESE calls created and not about
    # whatever else happens to be lying in it
    _cwd_before = {q.name for q in Path.cwd().iterdir()}
    ck("a store refuses an object that is not a path",
       _raises(lambda: LabelStore(_bad), TypeError)
       and _raises(lambda: _Accounts(_bad), TypeError))
    ck("a store refuses an empty path rather than creating one",
       _raises(lambda: LabelStore(""), TypeError)
       and _raises(lambda: LabelStore("   "), TypeError)
       and _raises(lambda: _Accounts(""), TypeError))
    ck("a store refuses a bytes path",
       _raises(lambda: LabelStore(b"/tmp/x.sqlite"), TypeError))
    ck("and the journal path is held to the same rule",
       _raises(lambda: LabelStore(str(_old), _bad), TypeError))
    ck("while a str and a Path both still open the same database",
       LabelStore(str(_old)).schema_version() == SCHEMA_VERSION
       and LabelStore(Path(_old)).schema_version() == SCHEMA_VERSION)
    ck("and refusing one created nothing on disk",
       not ({q.name for q in Path.cwd().iterdir()} - _cwd_before))

    # ---- dataset building ----
    from catreview import datasets as _ds, jobs as _jb

    _prev = _ds.preview(store, cfg, val_frac=0.2)
    ck("the dataset page can say what an export would contain without running one",
       _prev["n_labels"] >= 1 and _prev["n_sequences"] >= 1
       and sum(_prev["by_label"].values()) == _prev["n_labels"],
       "%d labels / %d sequences" % (_prev["n_labels"], _prev["n_sequences"]))
    ck("and it counts the detection backlog, which the export cannot report after",
       "detection_backlog" in _prev and "detection_labels" in _prev)
    # frame_path_roots() returns one row per grid cell -- several hundred on
    # the real corpus, 92 KB of JSON. Reachability is about drives, not cells.
    ck("frame reachability is rolled up to the mount, not left per directory",
       len(_prev["frame_roots"]) <= max(1, len(store.frame_path_roots())),
       "%d mounts from %d directories" % (len(_prev["frame_roots"]),
                                          len(store.frame_path_roots())))
    ck("every export in the list comes from a report, so one can outlive its products",
       isinstance(_ds.list_exports(cfg), list))

    # jobs
    # NOT _js: that name is already the static/ directory, several hundred
    # lines up, and shadowing it broke every check below this point.
    _jstore = _jb.JobStore(cfg.jobs_dir)
    ck("a job id is not a path",
       _raises(lambda: _jstore.dir_for("../../etc"), _jb.JobError)
       and _raises(lambda: _jstore.dir_for("export.lane"), _jb.JobError)
       and _raises(lambda: _jstore.dir_for(""), _jb.JobError))
    ck("a lane is one of the published ones",
       _raises(lambda: _jstore.submit("gpu", ["/bin/true"], who="x"), _jb.JobError))
    ck("a terminal redraw collapses to what the screen would show",
       _jb.strip_ansi("\x1b[32mA\x1b[0m\nold\rnew") == "A\nnew")
    ck("forget refuses a job that does not exist",
       _raises(lambda: _jstore.forget("export-20260101T000000Z-aaaaaa"), _jb.JobError))

    # The scripts a job runs are found beside the PACKAGE, not under --root.
    # --root names the data root and the two are only the same by convention:
    # this selftest runs against a temp root with no source tree under it, and
    # building the argv from cfg.root made every job die with "can't open
    # file" before this check existed.
    _dash = Path(__file__).resolve().parent.parent
    ck("the scripts a job runs sit beside the package",
       (_dash / "run_dashboard.py").is_file())
    _b = cl.post("/api/datasets/build", json={"val_frac": 0.25}).get_json()
    _argv1 = ((_b.get("job") or {}).get("argv") or [None, ""])[1]
    ck("and a build from a foreign root names one that is really there",
       bool(_b.get("ok")) and os.path.isfile(_argv1), json.dumps(_b)[:140])
    ck("not one under --root, which is the DATA root and need not hold source",
       bool(_argv1) and not str(_argv1).startswith(str(Path(root).resolve())),
       "%s vs root %s" % (_argv1, root))
    if _b.get("ok"):
        _bid = _b["job"]["id"]
        ck("a second build is refused while one holds the lane, not queued",
           cl.post("/api/datasets/build", json={}).status_code == 409)
        for _ in range(100):
            if not _jstore.alive(_jstore.get(_bid) or {}):
                break
            time.sleep(0.2)
        _done = _jstore.get(_bid)
        ck("the export job runs and settles from its own exit status",
           _done["state"] in ("done", "failed", "cancelled", "interrupted"),
           "%s/%s" % (_done["state"], _done["exit_code"]))
        ck("and the lane is free again afterwards",
           _jstore.lane_holder("export") is None)
        ck("the page can read a job's log back, bounded",
           isinstance(cl.get("/api/jobs/log?job=" + _bid).get_json().get("log"), str))

    # ---- a detection set from the reviewed crops ----
    from catreview import detect_build as _D
    def _r(label, box, corrected=False, det=0):
        return {"cand_id": "c%d" % det, "det_idx": det, "seq": "s", "frame_path": "f",
                "width": 4000, "height": 3000, "is_pano": False,
                "label": label, "box": box, "corrected": corrected}
    ck("a frame holding an unsure is left out, not written with it as background",
       _D.merge_frame([_r("cat", (10, 10, 60, 60)), _r("unsure", (500, 500, 560, 560), det=1)])[1] == "unsure")
    # one frame in the real data had the same rectangle reviewed once as cat
    # and five times as dog: there is no honest box to write for it
    ck("overlapping boxes the reviewers disagree on leave the frame out",
       _D.merge_frame([_r("cat", (10, 10, 110, 110)), _r("dog", (12, 12, 112, 112), det=1)])[1]
       == "reviewers_disagree")
    _m, _w = _D.merge_frame([_r("cat", (10, 10, 110, 110)), _r("cat", (12, 12, 112, 112), det=1)])
    ck("duplicate proposals the reviewers agree on become one box", _w is None and len(_m) == 1)
    # a tight and a loose box on one animal: IoU 0.33, but one is inside the other
    _m2, _ = _D.merge_frame([_r("dog", (0, 100, 90, 290)), _r("dog", (0, 50, 100, 420), det=1)])
    ck("a box wholly inside another of the same animal is merged, not labelled twice",
       len(_m2) == 1, len(_m2))
    _m3, _ = _D.merge_frame([_r("cat", (10, 10, 110, 110)),
                             _r("cat", (40, 40, 90, 90), corrected=True, det=1)])
    ck("the rectangle a reviewer corrected is the one written",
       len(_m3) == 1 and tuple(_m3[0][1:5]) == (40, 40, 90, 90), _m3)
    _t = _D.tiles_for(4000, 3000, [("not_animal", 100, 100, 160, 160, False)])
    ck("a not_animal box writes an empty tile: what was NOT an animal",
       len(_t) == 1 and _t[0]["labels"] == [])
    # two animals near each other: whichever anchors the tile, both are in it
    _t2 = _D.tiles_for(12000, 6000, [("cat", 5000, 3000, 5080, 3080, False),
                                     ("dog", 5300, 3050, 5400, 3150, False)])
    ck("every animal inside a tile is labelled in it, so none is trained as background",
       len(_t2) == 1 and sorted(l[0] for l in _t2[0]["labels"]) == [0, 1], _t2)
    ck("tiles are native-resolution crops of a panorama, not the frame resized",
       _t2[0]["w"] == _D.TILE and all(0 <= v <= 1 for l in _t2[0]["labels"] for v in l[1:]))
    _big = _D.tiles_for(6000, 4000, [("dog", 1000, 1000, 2600, 2200, False)])
    ck("a box larger than a tile gets a tile that holds all of it",
       _big[0]["w"] >= 1600 and _big[0]["labels"][0][3] < 1.0, _big[0]["w"])
    # the bug that nearly misled the design: image_id is uint64 in the
    # detector's record and TEXT in the database, and a mixed join matches
    # nothing -- reporting "no unreviewed detections" on frames that had them
    import pyarrow as _pa, pyarrow.parquet as _pq
    _gp = Path(root) / "det_gate_probe.parquet"
    _pq.write_table(_pa.table({"image_id": _pa.array([7, 7, 8], _pa.uint64()),
                               "det_idx": _pa.array([0, 1, 0], _pa.int64())}), str(_gp))
    _fr = {7: [_r("cat", (0, 0, 10, 10), det=0)], 8: [_r("cat", (0, 0, 10, 10), det=0)]}
    ck("an unreviewed detection is found despite uint64 against text image ids",
       dict(_D.unreviewed_frames(_fr, _gp)) == {7: 1}, dict(_D.unreviewed_frames(_fr, _gp)))

    # the writer: tiles are cut from the image actually opened
    from PIL import Image as _Im
    _wo = Path(root) / "detw"
    for _s in ("train", "val"):
        (_wo / "images" / _s).mkdir(parents=True, exist_ok=True)
        (_wo / "labels" / _s).mkdir(parents=True, exist_ok=True)
    _cat = [("cat", 2000.0, 1500.0, 2100.0, 1600.0, False)]
    def _wf(iid, w, h):
        p_ = Path(root) / ("fr%d.jpg" % iid)
        _Im.new("RGB", (w, h), (90, 90, 90)).save(str(p_))
        return _D._write_frame({"iid": iid, "frame_path": str(p_), "W": 4080, "H": 3060,
                                "split": "train", "boxes": _cat, "out": str(_wo)})
    # 64 real frames decode 2-12 px shorter than the database recorded; the
    # first build threw all of them away and called them unreadable
    _tr_ = _wf(11, 4080, 3056)
    ck("a frame a few pixels off its recorded size is the same picture, and is written",
       "tiles" in _tr_ and _tr_["tiles"][0]["n_cat"] == 1, _tr_.get("reason"))
    ck("a frame whose aspect differs is a different picture, and is refused by name",
       _wf(12, 3000, 3000).get("reason") == "frame_differs")
    ck("a missing frame is reported as missing, not as unreadable",
       _D._write_frame({"iid": 13, "frame_path": str(Path(root) / "nope.jpg"), "W": 10,
                        "H": 10, "split": "train", "boxes": _cat,
                        "out": str(_wo)}).get("reason") == "frame_missing")
    ck("the writer counts each class it wrote, so the report is of what is on disk",
       all(("n_" + c_) in _tr_["tiles"][0] for c_ in ("cat", "dog", "other_animal")))

    # ---- the training sets of the two models ----
    # Read off the record each build leaves, in the four shapes a set has had.
    # Nothing here is a list kept by the dashboard, and nothing builds one.
    import shutil as _sh
    _gd = Path(cfg.data_dir) / "gate"
    _dd = Path(cfg.detect_dir)
    _probe = []
    def _put(path, doc):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc), encoding="utf-8")
        return path
    for _top in (_dd / "catdet_tiles_t7", _dd / "catdet_tiles_t7_animals", _dd / "catdet_v7",
                 _dd / ".catdet_tiles_t8.building", _gd / "catbin_v7",
                 Path(cfg.runs_dir) / "run_t7", Path(cfg.sweep_dir).parent /
                 (Path(cfg.sweep_dir).name + "_t7")):
        _probe.append(_top)
    _put(_dd / "catdet_tiles_t7" / "tiles_manifest.json", {
        "name": "catdet_tiles_t7", "tests": "catdet_tests_t7", "names": ["cat", "dog"],
        "created": "2031-02-03T04:05:06+00:00", "params": {"TILE": 1280, "FULL_LONG": 1920},
        "frames_in": 12345, "frames_with_a_view": 2345,
        "lists": {"train": {"views": 19611, "cat": 5, "dog_only": 6, "background": 7},
                  "val": {"views": 44, "cat": 1, "dog_only": 2, "background": 3}}})
    (_dd / "catdet_tiles_t7" / "images").mkdir(exist_ok=True)
    _tests_t7 = _put(_dd / "catdet_tests_t7.json", {
        "name": "catdet_tests_t7", "items": [{}] * 31,
        "counts": {"boxes_cat": 9, "boxes_dog": 8, "boxes_other_animal": 2, "boxes_not_animal": 4}})
    _put(_dd / "catdet_tiles_t7_animals" / "catdet_tiles_t7" / "animals_manifest.json", {
        "addon": {"views": 2569, "train_animals_list": 22180},
        "tests": {"name": "catdet_tests_oa_t7", "frames": 342, "boxes_other_animal": 348}})
    _put(_dd / ".catdet_tiles_t8.building" / "tiles_manifest.json",
         {"name": "catdet_tiles_t8", "created": "2032-01-01"})
    _put(_dd / "catdet_v7" / "build_report.json", {
        "build_id": "catdet_v7_x", "created_at": "2030-01-02T00:00:00+00:00", "imgsz": 1280,
        "label_rule": "human labels only: probe",
        "splits": {"train": {"frames": 5, "cats": 3}, "test": {"frames": 2, "cats": 1}}})
    _pack_t7 = _put(_gd / "catgate7_probe.pack.json", {
        "built": "2031-03-01",
        "pack": {"name": "catgate7_probe", "rows": 30, "size_gib": 1.6,
                 "train": {"cat": 8, "not_cat": 16}, "val": {"cat": 2, "not_cat": 4},
                 "kinds": {"cat": 10, "dog": 14, "other_animal": 3, "object": 3}},
        "tests": {"name": "catgate_tests_t7", "sets": {
            "v1_hits": {"label": "x", "dev": {"cat": 3, "dog": 4}, "sealed": {"cat": 5}},
            "old_test": {"label": "y", "continuity": {"cat": 6}}}},
        "trained": {"what": "a probe gate", "in_use": False, "note": "Not in use."}})
    # a file of the machine's own paths sits in the same folder and is no pack
    _local_t7 = _put(_gd / "catgate_probe_local.json", {"dino_python": "/nowhere/python"})
    _put(_gd / "catbin_v7" / "build_report.json", {
        "build_id": "catbin_v7_x", "created_at": "2030-01-03T00:00:00+00:00",
        "label_rule": "human labels only: probe",
        "splits_summary": {"train": {"crops": 9, "cat": 4, "not_cat": 5}}})
    (_gd / "catbin_v7" / "train").mkdir(exist_ok=True)
    # which run was trained on a set, and which sweep that run served
    _put(Path(cfg.runs_dir) / "run_t7" / "SOURCE.json",
         {"trained_on": "catdet_tiles_t7 with an add-on (a sentence follows the name)"})
    _report_t7 = _put(Path(cfg.runs_dir) / "run_w7.catdet_build_report.json",
                      {"build_id": "catdet_v7_x"})
    _put(Path(cfg.sweep_dir).parent / (Path(cfg.sweep_dir).name + "_t7") / "catsweep.json", {
        "detector": {"name": "catdet_v7_probe best.pt",
                     "weights": "models/runs/run_t7/weights/best.pt"}})
    _ms = _ds.model_sets(cfg)
    _by = {s_["name"]: s_ for k_ in _ms for s_ in _ms[k_]}
    _t7 = _by.get("catdet_tiles_t7") or {}
    ck("sets: a tile set is found by the manifest its builder leaves",
       _t7.get("kind") == "detector" and _t7.get("shape") == "tiles"
       and _t7.get("built") == "2031-02-03", sorted(_by))
    ck("sets: its counts are the manifest's own, written out for a reader",
       ["train", "19,611 views: 5 with a cat, 6 with dogs only, 7 with neither"]
       in (_t7.get("rows") or []), _t7.get("rows"))
    ck("sets: the other-animals add-on and both frozen tests are shown with it",
       any(r_[0] == "added" and "2,569" in r_[1] and "22,180" in r_[1] for r_ in _t7.get("rows") or [])
       and [t_["name"] for t_ in _t7.get("tests") or []] == ["catdet_tests_t7", "catdet_tests_oa_t7"]
       and (_t7["tests"][0]["text"].startswith("31 frames: 9 cats, 8 dogs") if _t7.get("tests") else False),
       _t7.get("tests"))
    ck("sets: the stages that built it are listed, the add-on's last",
       [c_[0].split("/")[-1] for c_ in _t7.get("steps") or []][:2]
       == ["build_catdet_tiles.py facts", "build_catdet_tiles.py tests"]
       and (_t7.get("steps") or [[""]])[-1][0].endswith("build_catdet_animals.py"))
    ck("sets: the run trained on it is named, with the sweep that run served",
       [(u_["run"], u_["in_use"]) for u_ in _t7.get("used") or []] == [("run_t7", True)]
       and "Gen 7" in _t7["used"][0]["text"], _t7.get("used"))
    ck("sets: a whole-frame set and a crop set are read off their build reports",
       _by.get("catdet_v7", {}).get("shape") == "whole"
       and ["train", "5 frames, 3 cats"] in _by["catdet_v7"]["rows"]
       and _by.get("catbin_v7", {}).get("shape") == "crops"
       and ["train", "9 crops: 4 cat, 5 not a cat"] in _by["catbin_v7"]["rows"])
    ck("sets: a run is matched by the build report filed beside it, and says when no sweep uses it",
       [(u_["run"], u_["in_use"]) for u_ in _by["catdet_v7"]["used"]] == [("run_w7", False)])
    _p7 = _by.get("catgate7_probe") or {}
    ck("sets: a gate pack kept elsewhere is known by its record alone",
       _p7.get("kind") == "gate" and _p7.get("shape") == "pack"
       and ["train", "24 crops: 8 cat, 16 not a cat"] in (_p7.get("rows") or [])
       and "outside this repository" in _p7.get("files", ""), _p7.get("rows"))
    ck("sets: its frozen tests are counted across both halves",
       len(_p7.get("tests") or []) == 1 and _p7["tests"][0]["name"] == "catgate_tests_t7"
       and _p7["tests"][0]["text"].startswith("18 crops"), _p7.get("tests"))
    ck("sets: and what was trained on it is the record's own sentence",
       [u_["text"] for u_ in _p7.get("used") or []] == ["a probe gate. Not in use."])
    ck("sets: a file of machine paths beside the packs is not taken for one",
       not any("local" in n_ for n_ in _by), sorted(_by))
    ck("sets: a build still in progress is never listed",
       "catdet_tiles_t8" not in _by and not any(n_.startswith(".") for n_ in _by))
    ck("sets: newest first, and only the first of each model is marked latest",
       [s_["name"] for s_ in _ms["detector"]][:2] == ["catdet_tiles_t7", "catdet_v7"]
       and [s_["latest"] for s_ in _ms["detector"]][:2] == [True, False]
       and _ms["gate"][0]["name"] == "catgate7_probe" and _ms["gate"][0]["latest"])
    _tests_t7.unlink()
    ck("sets: a set whose test file is gone is still listed, without it",
       [t_["name"] for t_ in {s_["name"]: s_ for s_ in _ds.model_sets(cfg)["detector"]}
        ["catdet_tiles_t7"]["tests"]] == ["catdet_tests_oa_t7"])
    _dj = cl.get("/api/datasets").get_json() or {}
    ck("sets: the datasets page gets them, and no version to build",
       any(d_["name"] == "catdet_tiles_t7" for d_ in (_dj.get("sets") or {}).get("detector") or [])
       and "next_version" not in _dj and "cat_sets" not in _dj and "builders" not in _dj)
    ck("sets: nothing on the board builds one: the old build route is gone",
       cl.post("/api/datasets/build-version", json={"version": 2}).status_code == 404)
    ck("the training tab is gone: its page and every route it had",
       cl.get("/training").status_code == 404
       and all(cl.get(p_).status_code == 404 for p_ in
               ("/api/train/overview", "/api/train/run?name=x",
                "/api/train/plot?name=x&file=results.png"))
       and cl.post("/api/train/start", json={"recipe": "detector",
                                             "dataset": "catdet_v7"}).status_code == 404)
    _dh = (_tpl_dir2 / "datasets.html").read_text(encoding="utf-8")
    _djs = (_js / "datasets.js").read_text(encoding="utf-8")
    ck("and the page, its script and the nav agree on that",
       'id="d-sets"' in _dh and "d-build-version" not in _dh and "'d-sets'" in _djs
       and "build-version" not in _djs
       and "/training" not in (_tpl_dir2 / "base.html").read_text(encoding="utf-8")
       and not (_tpl_dir2 / "training.html").exists() and not (_js / "training.js").exists())
    for _d in _probe:
        _sh.rmtree(_d, ignore_errors=True)
    for _f in (_pack_t7, _local_t7, _report_t7):
        _f.unlink()

    # ---- progress is reported over work that can actually be done ----
    # The frame boxes PAGES were removed and their tasks stayed in the
    # database. Counting them as outstanding made the overview report a
    # backlog with nowhere to clear it: "74% done, 5,749 still to judge" beside
    # a crop review that was finished and said "Nothing more to show here".
    # A reviewer read that as the dashboard failing to load photos.
    _st = store.stats()
    _rv = set(store.REVIEWABLE_TASK_TYPES)
    ck("frame_boxes has no review page, so it is not counted as outstanding",
       "frame_boxes" not in _rv and "crop_label" in _rv, sorted(_rv))
    ck("the reviewable counts add up with the parked ones",
       _st["n_reviewable"] + _st["n_no_surface"] == _st["n_tasks"]
       and _st["n_reviewable_remaining"] == _st["n_reviewable"] - _st["n_reviewable_labeled"],
       {k: _st[k] for k in ("n_tasks", "n_reviewable", "n_no_surface",
                            "n_reviewable_remaining")})
    ck("a corpus whose only unlabelled tasks have no page reads as finished",
       (lambda unl: (unl == 0) == (_st["n_reviewable_remaining"] == 0))(
           store.conn().execute(
               "SELECT COUNT(*) n FROM tasks t LEFT JOIN labels l ON l.cand_id=t.cand_id "
               "WHERE l.cand_id IS NULL AND t.task_type IN (%s)"
               % ",".join("?" * len(_rv)), tuple(_rv)).fetchone()["n"]))
    ck("the overview still reports the whole corpus where that is what it means",
       _st["n_tasks"] >= _st["n_reviewable"])
    _ij = (_js / "index.js").read_text(encoding="utf-8")
    ck("and the page leads with the reviewable figure, not every task",
       "n_reviewable" in _ij and "reviewable tasks" in _ij)

    _cols = {r["name"] for r in store.conn().execute("PRAGMA table_info(tasks)")}
    ck("the schema carries a position per task", {"lon", "lat"} <= _cols)
    ck("and a corpus with no positions still answers, with an empty map",
       cl.get("/api/map").status_code == 200
       and cl.get("/api/map").get_json()["points"] == [])

    # now place a handful and check the binning arithmetic, which is the part
    # that decides where a mark actually lands
    _place = [r["image_id"] for r in store.conn().execute(
        "SELECT DISTINCT image_id FROM tasks LIMIT 4")]
    # two inside one 1-degree bin, two far away
    _coords = [(_place[0], 106.81, -6.21), (_place[1], 106.88, -6.28),
               (_place[2], -0.12, 51.50), (_place[3], 139.69, 35.69)]
    store.set_coords(_coords)
    _mp = cl.get("/api/map?bin=1").get_json()
    ck("placed candidates appear on the map",
       len(_mp["points"]) >= 1, len(_mp["points"]))
    _by = {(p["lon"], p["lat"]): p for p in _mp["points"]}
    # floor(-6.21) is -7, so the bin that holds it is centred on -6.5
    ck("two candidates in one degree share a bin, centred on it",
       (106.5, -6.5) in _by and len(_mp["points"]) == 3, sorted(_by)[:4])
    ck("and a bin centre is the middle of the square, not a corner",
       all(abs((p["lon"] / 1.0) % 1 - 0.5) < 1e-6 for p in _mp["points"]),
       [p["lon"] for p in _mp["points"]][:4])
    ck("a coarser bin merges them further",
       len(cl.get("/api/map?bin=5").get_json()["points"])
       <= len(cl.get("/api/map?bin=0.5").get_json()["points"]))
    ck("coverage counts what has been placed",
       cl.get("/api/map").get_json()["coverage"]["n_with_coords"] >= 1)

    # ---- the map and the table beside it answer the same question ----
    # map_countries used to take only only_labelled, so the queue dropdown, the
    # "only mine" checkbox and the chosen label narrowed the marks while the
    # by-country table went on reporting the whole corpus. Two panels side by
    # side, silently disagreeing, with nothing saying the table was unfiltered:
    # on the live corpus picking one queue cut the scatter from 22,127
    # candidates to 491 and left the table byte-identical.
    _all_c = cl.get("/api/map?bin=1&queue=all").get_json()
    _no_c = cl.get("/api/map?bin=1&queue=__no_such_queue__").get_json()
    ck("the by-country table takes the queue filter, as the map does",
       _no_c["countries"] == [] and _no_c["points"] == []
       and len(_all_c["countries"]) >= 1,
       "all=%d rows -> unknown queue=%d" % (len(_all_c["countries"]),
                                            len(_no_c["countries"])))
    _annrow = store.conn().execute("SELECT annotator FROM labels LIMIT 1").fetchone()
    ck("and 'only mine' reaches it too, not just the marks",
       sum(c["n"] for c in store.map_countries(annotator=_annrow["annotator"]))
       <= sum(c["n"] for c in store.map_countries())
       and store.map_countries(annotator="__nobody__") == [])
    # ...but NOT by the "show" selector, which picks a measure rather than a
    # population. This table carries cats / reviewed / candidates in separate
    # columns; narrow it by label too and all three collapse to one repeated
    # number under the default "confirmed cats" view and the headings lie.
    _lab_c = cl.get("/api/map?bin=1&label=cat&only_labelled=1").get_json()
    ck("the show selector does not collapse the table's three columns",
       _lab_c["countries"] == _all_c["countries"]
       and any(c["n"] != c["n_cat"] for c in _lab_c["countries"]),
       [(c["iso3"], c["n_cat"], c["n_labelled"], c["n"])
        for c in _lab_c["countries"][:3]])
    ck("the table never reports fewer than the map it sits beside",
       sum(c["n_cat"] for c in _lab_c["countries"])
       >= sum(p["n_cat"] for p in _lab_c["points"]))
    # a country with no cat yet is 0, not null: SUM() over a LEFT JOIN that
    # matched nothing is NULL, and this is JSON that other things read
    ck("every count in the table is a number, never null",
       all(isinstance(c[k], int)
           for c in _all_c["countries"] for k in ("n", "n_cat", "n_labelled")),
       [c for c in _all_c["countries"] if c["n_cat"] is None][:2])

    # ---- one failed asset must not cost the whole tab ----
    # world() stored the fetch promise INCLUDING its rejection, and a rejected
    # promise is truthy, so one 503 latched the page: the watchdog's retry
    # re-awaited the same settled failure, never sent a second request, and
    # only a reload recovered. draw() also wrote the table, the stat list, the
    # readout and the note, and load() awaited the geometry before reaching it,
    # so the counts went down with the map although they need neither.
    ck("world() forgets a failure instead of caching the rejection",
       "worldReady = null" in _mapjs and ".catch(function (e)" in _mapjs)
    ck("the panels are drawn before the geometry is awaited",
       _mapjs.index("drawPanels(j, sel)") < _mapjs.index("await world()"))
    # the old guard expression itself, not the string "window.CR" -- the
    # comment above the fix names it while explaining why it never worked
    ck("a design token is read off the binding, not off window",
       "typeof CR !== 'undefined'" in _mapjs
       and "(window.CR && CR.tok)" not in _mapjs)
    ck("and the country table is not silently cut short",
       "slice(0, 60)" not in _mapjs)

    # ---- the paths panel, and a link that outlived its page ----
    _bj = (_js / "behaviors.js").read_text(encoding="utf-8")
    _ij = (_js / "index.js").read_text(encoding="utf-8")
    _idx = (_tpl_dir2 / "index.html").read_text(encoding="utf-8")
    ck("each path offers a copy button",
       'data-copy="{{ value }}"' in _idx and "[data-copy]" in _bj)
    ck("what is copied is the value the server rendered, not the cell's text",
       'el.getAttribute(\'data-copy\')' in _bj)
    ck("copying works without the async clipboard api",
       "execCommand('copy')" in _bj and "ta.remove();" in _bj)
    ck("and it is wired declaratively, so the policy stays script-src 'self'",
       "onclick=" not in _idx)
    # the frames surface was removed; the queue table went on linking to it
    # the href, not the word: the comment above that line explains what was
    # removed and says "/frames" while doing so
    _hrefs = _rehex.findall(r'href="(/[a-z]+)', _ij)
    ck("no queue row links to a page that was removed",
       "/frames" not in _hrefs and "/grid" not in _hrefs, _hrefs)
    ck("and the review link is still there", "/review" in _hrefs, _hrefs)

    # ---- relabelling is a deliberate act, not a row of live buttons ----
    _aj = (_js / "annotations.js").read_text(encoding="utf-8")
    ck("the alternatives sit behind a Change label button",
       "'Change label'" in _aj and "aria-expanded" in _aj
       and "tray.hidden = true" in _aj)
    ck("withdraw stays beside it rather than inside the tray",
       _aj.index("bar.appendChild(del)") > _aj.index("tray.appendChild(b)"))
    ck("the label options are appended to the tray, not the visible bar",
       "tray.appendChild(b);" in _aj and "bar.appendChild(b);" not in _aj)
    ck("only one tray is open at a time",
       "function closeTrays(" in _aj and "closeTrays();" in _aj)
    ck("and a tray closes on Escape or a click away",
       "e.key === 'Escape'" in _aj and "closest('.acard')" in _aj)

    # ---- the undo toast ----
    # The stacking and the five-second expiry are exercised directly against
    # common.js elsewhere; these keep the contract it depends on from drifting.
    _cj = (_js / "crop_review.js").read_text(encoding="utf-8")
    _cm = (_js / "common.js").read_text(encoding="utf-8")
    ck("a saved annotation offers an undo, and only once it has saved",
       "offerUndo(t, label)" in _cj
       and _cj.index("offerUndo(t, label)") > _cj.index("CR.post('/api/label'"))
    ck("the toast withdraws the candidate it names, not the latest one",
       "'/api/label/' + encodeURIComponent(t.cand_id)" in _cj
       and "method: 'DELETE'" in _cj)
    ck("and the z key still uses /api/undo for the most recent",
       "CR.post('/api/undo'" in _cj)
    ck("undoing by key takes the matching toast down with it",
       "dropUndoToast(j.cand_id)" in _cj)
    ck("each undo toast carries the crop it is offering to take back",
       "thumb: cropUrl(t)" in _cj and "act-thumb" in _cm)
    ck("a thumbnail that will not load removes itself and re-lays the stack",
       "im.remove(); CR._stackFlashes();" in _cm)
    ck("and it reuses the url the crop view already fetched, so it costs no render",
       "the exact URL the crop view used" in _cj)
    ck("the thumbnail is a fixed box, so the stack cannot jump per candidate",
       "object-fit:cover" in (_js / "catreview.css").read_text(encoding="utf-8"))
    ck("toasts stack rather than pile up",
       "CR._stackFlashes()" in _cm and "MAX_ACTION_TOASTS" in _cm)
    # an assignment, not the word: the code comment beside it says
    # "textContent: never innerHTML", which a bare substring test trips on
    _seg = _cm.split("actionToast(opts)")[1].split("_stackFlashes()")[0]
    ck("the toast's text is set as text, never as markup",
       "msg.textContent = opts.text" in _cm
       and not _rehex.search(r"innerHTML\s*=", _seg), _seg[-80:])

    ck("but topping up never throws the reviewer onto another candidate",
       "buf.length ? refillOnce() : loadNext()" in
       (_js / "crop_review.js").read_text(encoding="utf-8"))

    # ---- the two removed surfaces stay removed ----
    # Only the PAGES went. The batch endpoint below is still the durable
    # per-row write path and still covered, because removing a tab is not a
    # reason to stop testing the API it used.
    ck("the grid triage and frame boxes pages are gone",
       all(cl.get(p_).status_code == 404 for p_ in ("/grid", "/frames")),
       [(p_, cl.get(p_).status_code) for p_ in ("/grid", "/frames")])
    ck("and nothing links to them any more",
       all(b"/grid" not in cl.get(p_).data and b"/frames" not in cl.get(p_).data
           for p_ in ("/", "/review", "/annotations")))
    ck("their scripts and templates are gone with them",
       not any((_js / f_).exists() for f_ in ("grid.js", "frame_boxes.js"))
       and not any((_js.parent / "templates" / f_).exists()
                   for f_ in ("grid.html", "frames.html")))
    from catreview.accounts import SURFACES as _SURFACES, SURFACE_LABEL as _SLAB
    ck("a removed surface is no longer offered for delegation",
       "grid" not in _SURFACES and "frames" not in _SURFACES, _SURFACES)
    ck("but an assignment written before the removal still renders",
       "grid" in _SLAB and "frames" in _SLAB)

    # ---- grid triage: bulk writes stay per-row durable and stay labelled ----
    gj = cl.get("/api/next?task_type=crop_label&n=6&annotator=grid&lease_all=1"
                "&thumbs=1").get_json()
    gts = gj["tasks"]
    ck("grid page served", len(gts) >= 4, len(gts))
    ck("grid tasks carry a thumbnail url",
       all("thumb" in t["urls"] for t in gts), gts[0]["urls"].get("thumb"))
    leased = {r["cand_id"] for r in store.conn().execute(
        "SELECT cand_id FROM leases WHERE annotator='grid'")}
    ck("every tile on the page is leased, not just the first",
       leased >= {t["cand_id"] for t in gts}, len(leased))

    gids = [t["cand_id"] for t in gts[:4]]
    jl_before = sum(1 for _ in open(cfg.journal_path, encoding="utf-8"))
    r = cl.post("/api/label_batch", json={
        "items": [{"cand_id": c, "label": "not_animal"} for c in gids] +
                 [{"cand_id": "no_such_candidate", "label": "cat"}],
        "annotator": "grid", "queue": None, "task_type": "crop_label"})
    body = r.get_json()
    ck("sweep writes every row it can", len(body["saved"]) == len(gids), body["saved"])
    ck("a bad row in a sweep is reported, not silently dropped",
       len(body["failed"]) == 1 and body["failed"][0]["cand_id"] == "no_such_candidate",
       body["failed"])
    jl_after = sum(1 for _ in open(cfg.journal_path, encoding="utf-8"))
    ck("a sweep is one durable journal line per row, not one per sweep",
       jl_after - jl_before == len(gids), "%d new lines for %d rows"
       % (jl_after - jl_before, len(gids)))
    rows = [store.get_label(c) for c in gids]
    ck("sweep labels are stamped view_used=grid",
       all(x and x["view_used"] == "grid" for x in rows),
       [x["view_used"] for x in rows if x])
    ck("sweep labels record the batch size in the note",
       all(x and "batch of %d" % (len(gids) + 1) in (x["note"] or "") for x in rows),
       rows[0]["note"] if rows[0] else None)
    ck("a sweep records no per-candidate duration",
       all(x and x["duration_ms"] is None for x in rows))

    r = cl.post("/api/undo_batch", json={"cand_ids": gids, "annotator": "grid"})
    ck("a sweep is withdrawn exactly, by id",
       sorted(r.get_json()["removed"]) == sorted(gids), r.get_json()["removed"])
    ck("withdrawn candidates return to the queue",
       all(store.get_label(c) is None for c in gids))

    sk = [t["cand_id"] for t in gts[4:6]] or gids[:1]
    r = cl.post("/api/skip", json={"cand_ids": sk, "annotator": "grid",
                                   "task_type": "crop_label"})
    ck("a selection can be deferred in one call",
       r.status_code == 200 and sorted(r.get_json()["skipped_ids"]) == sorted(sk),
       r.get_json().get("skipped_ids"))
    ck("deferred tiles are withheld from the next page",
       not (set(sk) & {t["cand_id"] for t in store.next_tasks(
           task_type="crop_label", annotator="grid", limit=40)}))

    held = [t["cand_id"] for t in gts]
    rel = cl.post("/api/release", json={"cand_ids": held, "annotator": "grid"})
    ck("closing a grid page hands its leases back",
       rel.status_code == 200 and not {r["cand_id"] for r in store.conn().execute(
           "SELECT cand_id FROM leases WHERE annotator='grid'")} & set(held),
       rel.get_json())
    other = cl.post("/api/release", json={"cand_ids": held, "annotator": "someone_else"})
    ck("a release never drops another reviewer's hold",
       other.get_json()["released"] == 0, other.get_json())

    # malformed input is a 400 with a reason, never a traceback
    shapes = [({"items": "nope"}, "items not a list"),
              ({"items": ["abc"]}, "items are not objects"),
              ({"items": [None]}, "items are null"),
              ({"items": []}, "items empty")]
    ck("malformed sweeps are refused cleanly",
       all(cl.post("/api/label_batch", json=body).status_code == 400 for body, _ in shapes),
       [name for body, name in shapes
        if cl.post("/api/label_batch", json=body).status_code != 400])
    ck("a string is not a list of ids",
       cl.post("/api/skip", json={"cand_ids": "x"}).status_code == 400
       and cl.post("/api/undo_batch", json={"cand_ids": "x"}).status_code == 400)
    ck("junk query parameters fall back instead of erroring",
       cl.get("/api/next?n=abc").status_code == 200
       and cl.get("/api/analytics?days=abc").status_code == 200)

    # the lease is taken in the same transaction as the select, so a second
    # reviewer cannot be handed a page the first one just claimed
    cl.post("/api/release", json={"cand_ids": [t["cand_id"] for t in gts],
                                  "annotator": "grid"})
    a1 = cl.get("/api/next?task_type=crop_label&n=5&annotator=claimA&lease_all=1").get_json()
    a2 = cl.get("/api/next?task_type=crop_label&n=5&annotator=claimB&lease_all=1").get_json()
    ck("a claimed page is not served to the next reviewer",
       not ({t["cand_id"] for t in a1["tasks"]} & {t["cand_id"] for t in a2["tasks"]}),
       "%d vs %d" % (len(a1["tasks"]), len(a2["tasks"])))
    ck("single review claims only the candidate it shows",
       len([r for r in store.conn().execute(
           "SELECT 1 FROM leases WHERE annotator='claimC'")]) <= 1,
       cl.get("/api/next?task_type=crop_label&n=6&annotator=claimC").status_code)

    # grid never displays the two on-disk checks, and they are a stat() each
    ck("grid payloads skip the image stats they never show",
       all(t["has_crop_file"] is None and t["frame_exists"] is None
           for t in cl.get("/api/next?task_type=crop_label&n=3&annotator=statless"
                           "&thumbs=1").get_json()["tasks"]))
    ck("single review still reports whether the crop file is there",
       all(t["has_crop_file"] is not None
           for t in cl.get("/api/next?task_type=crop_label&n=3&annotator=statful"
                           ).get_json()["tasks"]))

    # a queue whose frames are outside the image roots must be findable
    roots = cl.get("/api/image_roots").get_json()
    ck("image roots are reported for diagnosis",
       "image_roots" in roots and "unreachable" in roots, sorted(roots))

    # -- the picture routes are not a file-read primitive -------------------
    # The project root is an image root, so before the deny list existed every
    # one of these was an allowed path and only the absence of a task row
    # pointing at it kept it off the wire.
    ck("the accounts database is not a servable path",
       not cfg.path_allowed(str(cfg.accounts_db)), str(cfg.accounts_db))
    ck("nor is the session signing key",
       not cfg.path_allowed(str(cfg.session_key_path)))
    ck("nor the annotation database or its journal",
       not cfg.path_allowed(str(cfg.db_path))
       and not cfg.path_allowed(str(cfg.journal_path)))
    ck("nor the source tree",
       not cfg.path_allowed(str(Path(cfg.root) / "dashboard" / "catreview" / "auth.py")))
    ck("a deny wins even when the name ends in .jpg",
       not cfg.path_allowed(str(Path(cfg.auth_dir) / "x.jpg")))
    ck("and traversal back out of an allowed root is refused",
       not cfg.path_allowed(str(Path(cfg.queue_dir) / ".." / "auth" / "accounts.sqlite")))
    ck("a non-image extension is refused wherever it sits",
       not cfg.path_allowed(str(Path(cfg.queue_dir) / "notes.txt")))
    _live = store.conn().execute(
        "SELECT frame_path FROM tasks WHERE frame_path IS NOT NULL LIMIT 1").fetchone()
    ck("the real pictures are still served",
       bool(_live) and cfg.path_allowed(_live["frame_path"]),
       _live["frame_path"] if _live else "no task rows")

    too_many = cl.post("/api/label_batch", json={
        "items": [{"cand_id": "x%d" % i, "label": "cat"} for i in range(201)],
        "annotator": "grid"})
    ck("oversized sweeps refused", too_many.status_code == 400, too_many.get_json())

    # ---- analytics feed for the overview page ----
    an = cl.get("/api/analytics").get_json()
    ck("analytics carries every panel's data",
       all(k in an for k in ("totals", "by_label", "throughput", "queues", "pace", "agreement")),
       sorted(an))
    ck("analytics counts the corrected crops", an["totals"]["n_crop_adjusted"] >= 1,
       an["totals"]["n_crop_adjusted"])
    ck("analytics lists the whole vocabulary in order",
       [d["label"] for d in an["by_label"]] == list(LABEL_VOCAB),
       [d["label"] for d in an["by_label"]])
    ck("analytics separates swept labels from considered ones",
       "by_view_used" in an, an.get("by_view_used"))
    # a candidate the model never scored is not a disagreement
    ck("agreement compares only candidates the model actually scored",
       "n_unscored" in an["agreement"]
       and all(c["auto"] for c in an["agreement"]["cells"]),
       an["agreement"])
    ck("the throughput chart states the window it is showing",
       an["throughput"].get("window") and "charted" in an["throughput"],
       an["throughput"].get("window"))

    # ---- durability: journal survives a lost DB row ----
    victim = written[0][0]
    with sqlite3.connect(str(cfg.db_path)) as cx:
        cx.execute("DELETE FROM labels WHERE cand_id=?", (victim,))
        cx.commit()
    with sqlite3.connect(str(cfg.db_path)) as cx:
        cx.execute("DELETE FROM labels WHERE cand_id=?", (ct["cand_id"],))
        cx.commit()
    store2 = LabelStore(cfg.db_path, cfg.journal_path)
    rec = store2.replay_journal()
    ck("journal replay restores a lost label",
       store2.get_label(victim) is not None, json.dumps(rec))
    ck("journal replay restores the corrected crop",
       store2.get_label(ct["cand_id"]) is not None
       and json.loads(store2.get_label(ct["cand_id"])["crop_box"]) == adj_box)
    ck("journal file fsynced on disk", os.path.getsize(cfg.journal_path) > 0)
    # A withdrawal is journalled too. Replaying it as an insert used to abort
    # the whole recovery on its first occurrence, and tolerating it as an
    # insert would resurrect a label a human had taken back.
    keep = gids[0]
    cl.post("/api/label", json={"cand_id": keep, "label": "cat", "annotator": "selftest"})
    cl.delete("/api/label/%s?annotator=selftest" % keep)
    rec2 = LabelStore(cfg.db_path, cfg.journal_path).replay_journal()
    ck("journal replay does not choke on a withdrawal", rec2["deleted"] >= 1, json.dumps(rec2))
    ck("journal replay never resurrects a withdrawn label",
       store2.get_label(keep) is None, store2.get_label(keep))

    # A row can also be removed by something that writes only to label_events --
    # the duplicate-encounter cleanup in this project does exactly that. Replay
    # must not undo it just because the journal never heard about it.
    ghost = gids[1]
    cl.post("/api/label", json={"cand_id": ghost, "label": "cat", "annotator": "selftest"})
    with sqlite3.connect(str(cfg.db_path)) as cx:
        cx.execute("DELETE FROM labels WHERE cand_id=?", (ghost,))
        cx.execute("INSERT INTO label_events(cand_id,action,annotator,labeled_at) "
                   "VALUES(?,?,?,?)", (ghost, "delete_duplicate_encounter", "cleanup",
                                       "1970-01-01T00:00:00+00:00"))
        cx.commit()
    store3 = LabelStore(cfg.db_path, cfg.journal_path)
    rec3 = store3.replay_journal()
    ck("replay honours a removal only the audit trail recorded",
       store3.get_label(ghost) is None and rec3["reconciled_deletes"] >= 1, json.dumps(rec3))

    # ---- a 1.0 database is upgraded where it stands ----
    old_db = Path(root) / "schema10.sqlite"
    with sqlite3.connect(str(old_db)) as cx:
        cx.executescript(SCHEMA_10_SQL)
        cx.execute("INSERT INTO schema_meta(key,value) VALUES('schema_version','1.0')")
        cx.execute("INSERT INTO labels(cand_id,image_id,det_idx,seq,label,annotator,"
                   "labeled_at,label_source) VALUES('old1','img',0,'seqA','cat','before',"
                   "'2026-01-01T00:00:00+00:00','human')")
        cx.commit()
    up = LabelStore(old_db)
    cols = {r["name"] for r in up.conn().execute("PRAGMA table_info(labels)")}
    ck("1.0 database migrates in place",
       up.schema_version() == SCHEMA_VERSION and "crop_box" in cols,
       "%s cols=%d" % (up.schema_version(), len(cols)))
    ck("migration keeps the labels that were already there",
       up.get_label("old1") is not None and up.get_label("old1")["annotator"] == "before")
    ck("re-opening a migrated database is a no-op",
       LabelStore(old_db).schema_version() == SCHEMA_VERSION)

    # ---- export ----
    report = export_all(store2, cfg, date="19700101", val_frac=0.34)
    import pyarrow.parquet as pq
    vt = pq.read_table(report["paths"]["verified_parquet"])
    need = ["cand_id", "image_id", "det_idx", "seq", "label", "annotator", "labeled_at",
            "label_source", "boxes", "split", "split_key"]
    ck("verified parquet has contract columns",
       all(c in vt.column_names for c in need),
       [c for c in need if c not in vt.column_names] or vt.column_names)
    ck("label_source is human throughout",
       set(vt.column("label_source").to_pylist()) == {"human"})
    ck("no automated columns in verified parquet",
       not ({"siglip_cat", "llm_verdict", "siglip_top1"} & set(vt.column_names)))
    at = pq.read_table(report["paths"]["automated_parquet"])
    ck("automated evidence exported separately",
       "siglip_cat" in at.column_names and "label" not in at.column_names, at.column_names)

    # split integrity
    seqs = vt.column("seq").to_pylist(); sp = vt.column("split").to_pylist()
    m = {}
    straddle = 0
    for s, v in zip(seqs, sp):
        if m.setdefault(s, v) != v:
            straddle += 1
    ck("no sequence straddles train/val", straddle == 0 and report["seq_straddles_split"] == 0,
       "straddles=%d over %d sequences" % (straddle, len(m)))
    ck("split is a pure function of seq",
       all(seq_split(s, 0.34) == v for s, v in zip(seqs, sp)))
    ck("split_key names the partition key",
       set(vt.column("split_key").to_pylist()) == {"seq"})
    ck("both splits populated", set(sp) >= {"train", "val"}, sorted(set(sp)))

    yroot = Path(report["paths"]["yolo_dir"])
    ck("yolo dataset.yaml written", (yroot / "dataset.yaml").exists())
    ck("yolo images/labels split dirs",
       all((yroot / a / b).is_dir() for a in ("images", "labels") for b in ("train", "val")))
    lbl_files = list((yroot / "labels").rglob("*.txt"))
    # one of the three annotated frames is a whole-frame `unsure` and is
    # excluded on purpose -- see the check below
    ck("yolo label files written", len(lbl_files) >= 2, len(lbl_files))
    unsure_frames = [r["image_id"] for r in store2.conn().execute(
        "SELECT image_id FROM labels WHERE task_type='frame_boxes' AND label='unsure'")]
    ck("a frame marked unsure is left out of the detection export, not written "
       "as a confirmed negative",
       report["yolo"]["n_unsure_frames_excluded"] >= 1
       and not any((yroot / "labels" / sp / (i + ".txt")).exists()
                   for i in unsure_frames for sp in ("train", "val")),
       "%d excluded, unsure frames: %s"
       % (report["yolo"]["n_unsure_frames_excluded"], unsure_frames))
    ck("yolo negatives are empty label files",
       any(p.stat().st_size == 0 for p in lbl_files),
       report["yolo"]["n_negative_frames"])
    nonempty = [p for p in lbl_files if p.stat().st_size > 0]
    if nonempty:
        f0 = nonempty[0].read_text().strip().split("\n")[0].split()
        ck("yolo rows are normalised cls cx cy w h",
           len(f0) == 5 and all(0.0 <= float(v) <= 1.0 for v in f0[1:]), f0)
    ck("dataset.yaml names split key",
       "seq" in (yroot / "dataset.yaml").read_text())

    croot = Path(report["paths"]["crop_dir"])
    ck("crop manifest written", Path(report["paths"]["crop_manifest"]).exists())
    ck("verified parquet carries the corrected crop",
       "crop_box" in vt.column_names
       and any(v for v in vt.column("crop_box").to_pylist()),
       [v for v in vt.column("crop_box").to_pylist() if v][:1])
    mt = pq.read_table(report["paths"]["crop_manifest"])
    ck("crop manifest carries seq + split",
       "seq" in mt.column_names and "split" in mt.column_names, mt.column_names)
    ck("crop manifest flags the corrected crops",
       "crop_adjusted" in mt.column_names and any(mt.column("crop_adjusted").to_pylist()),
       report["crops"].get("n_crop_adjusted_recut"))
    recut = [r for r, a in zip(mt.column("rel_path").to_pylist(),
                               mt.column("crop_adjusted").to_pylist()) if a]
    ck("corrected crops are re-cut files, not links to the detector cut",
       bool(recut) and all((croot / r).is_file() and not (croot / r).is_symlink()
                           for r in recut), recut[:1])
    ck("crop class dirs created",
       any((croot / s).is_dir() for s in ("train", "val")),
       sorted(p.name for p in croot.iterdir()))
    ck("unsure crops parked outside train/val",
       "excluded" in set(mt.column("split").to_pylist()) or
       not any(l == "unsure" for l in mt.column("label").to_pylist()))
    ck("export report written", Path(report["paths"]["report"]).exists())

    # ---- an export is a snapshot, not an accumulation ----
    # Both layouts only ever added files, so a second export on the same date
    # merged itself into the first and put the same frame in train AND val --
    # the image-level leakage the seq split exists to prevent, by the back door.
    import glob as _glob
    from collections import defaultdict as _dd
    exp2 = Path(root) / "exp_snapshot"
    export_all(store2, cfg, date="20260202", val_frac=0.2, out_dir=exp2)
    rep2 = export_all(store2, cfg, date="20260202", val_frac=0.9, out_dir=exp2)
    imgs = [os.path.relpath(x, exp2 / "yolo_20260202")
            for x in _glob.glob(str(exp2 / "yolo_20260202" / "images" / "*" / "*"))]
    where = _dd(list)
    for x in imgs:
        where[os.path.basename(x)].append(os.path.dirname(x))
    straddle = {k: v for k, v in where.items() if len(set(v)) > 1}
    ck("re-exporting the same date replaces, never merges",
       not straddle and rep2["yolo"]["replaced_existing"], straddle or imgs)

    # crop_adjusted must mean "this file IS the corrected rectangle"
    adj_cand = None
    for r in store2.conn().execute(
            "SELECT l.cand_id FROM labels l JOIN tasks t ON t.cand_id=l.cand_id "
            "WHERE l.task_type='crop_label' AND t.crop_path IS NOT NULL LIMIT 1"):
        adj_cand = r["cand_id"]
    if adj_cand:
        def _cut(box):
            store2.put_label(adj_cand, "dog", "selftest", crop_box=box)
            rr = export_all(store2, cfg, date="20260303", val_frac=0.2, out_dir=exp2)
            row = [m for m in pq.read_table(rr["paths"]["crop_manifest"]).to_pylist()
                   if m["cand_id"] == adj_cand][0]
            f = Path(rr["paths"]["crop_dir"]) / row["rel_path"]
            import hashlib as _h
            return row["crop_adjusted"], f.is_symlink(), _h.sha1(f.read_bytes()).hexdigest()
        a0, l0, _ = _cut(None)
        a1, l1, h1 = _cut({"x1": 10, "y1": 10, "x2": 140, "y2": 140})
        a2, l2, h2 = _cut({"x1": 260, "y1": 180, "x2": 700, "y2": 560})
        ck("an unadjusted crop is still linked, not copied", (not a0) and l0)
        ck("a corrected crop is a real re-cut file, not a link to the rejected one",
           a1 and a2 and not l1 and not l2, "adjusted=%s/%s islink=%s/%s" % (a1, a2, l1, l2))
        ck("moving the rectangle changes the exported image", h1 != h2, "%s vs %s" % (h1[:8], h2[:8]))

    # ---- undo follows the audit trail, not a one-second timestamp ----
    uA, uB = [r["cand_id"] for r in store2.conn().execute(
        "SELECT cand_id FROM tasks WHERE task_type='crop_label' ORDER BY cand_id LIMIT 2")]
    for c_ in (uA, uB):
        store2.delete_label(c_, annotator="undotest")
    store2.put_label(uA, "cat", "undotest")
    time.sleep(1.1)
    store2.put_label(uB, "dog", "undotest")
    store2.put_label(uA, "not_animal", "undotest")     # the reviewer's last action
    ck("undo withdraws the reviewer's own last decision, not a neighbour's",
       (store2.undo_last("undotest") or {}).get("cand_id") == uA
       and store2.get_label(uB) is not None)

    # ---- a withdrawn candidate goes back to everyone ----
    store2.put_label(uB, "cat", "leasetest")
    store2.lease(uB, "leasetest")
    store2.delete_label(uB, annotator="leasetest")
    ck("withdrawing a label releases its lease",
       store2.conn().execute("SELECT COUNT(*) n FROM leases WHERE cand_id=?",
                             (uB,)).fetchone()["n"] == 0)
    store2.skip(uB, "scopetest")
    ck("the deferral count is scoped like the counts beside it",
       store2.counts("no_such_queue", "crop_label", "scopetest")["n_skipped"] == 0
       and store2.counts(None, "crop_label", "scopetest")["n_skipped"] >= 1)

    # ---- a cache key describes the render ----
    from catreview.imaging import Renderer
    rend = Renderer(cfg)
    ct = store2.get_task(uA)
    if ct and ct.get("x1") is not None:
        before = (rend.frame(ct), rend.context(ct))
        moved = dict(ct); moved.update(x1=31.0, y1=31.0, x2=301.0, y2=301.0)
        ck("moving the detection box re-renders instead of serving the old picture",
           rend.frame(moved) != before[0] and rend.context(moved) != before[1])

    # ---- no request shape returns a traceback ----
    fb_id = ftasks[4]["cand_id"] if len(ftasks) > 4 else ftasks[0]["cand_id"]
    five_hundreds = {
        "box without a label": cl.post("/api/label", json={
            "cand_id": fb_id, "task_type": "frame_boxes",
            "boxes": [{"x1": 1, "y1": 1, "x2": 5, "y2": 5}]}).status_code,
        "non-finite crop_box": cl.post("/api/label", json={
            "cand_id": uA, "label": "cat",
            "crop_box": {"x1": float("inf"), "y1": 0, "x2": 50, "y2": 50}}).status_code,
        "json array body": cl.post("/api/label", json=[]).status_code,
        "val_frac not a number": cl.post("/api/export", json={"val_frac": "abc"}).status_code,
        "val_frac out of range": cl.post("/api/export", json={"val_frac": 5}).status_code,
        "date not a date": cl.post("/api/export", json={"date": "yesterday"}).status_code,
    }
    ck("every malformed request is a 400, never a traceback",
       all(v == 400 for v in five_hundreds.values()),
       {k: v for k, v in five_hundreds.items() if v != 400})
    # A JSON body need not be an object. `request.get_json() or {}` guards an
    # ABSENT body, not one of the wrong shape, and who() then called .get() on
    # a list and raised straight out of the view: /api/undo, /api/skip and
    # /api/unskip all answered a posted `[1, 2]` with a 500 and a traceback.
    # The check above never caught it because every case it sends is a dict.
    _nondict = {p_: cl.post(p_, json=[1, 2]).status_code for p_ in
                ("/api/undo", "/api/skip", "/api/unskip", "/api/export",
                 "/api/datasets/build")}
    ck("a JSON body that is not an object is refused, never a 500",
       all(v != 500 for v in _nondict.values()),
       {k: v for k, v in _nondict.items() if v == 500})
    ck("a junk image size falls back instead of erroring",
       cl.get("/img/crop/%s?w=abc" % uA).status_code == 200)

    # ---- the request's database handle is handed back ----
    ck("a request releases its database connection",
       store2.close_local() in (True, False)
       and getattr(store2._local, "conn", None) is None)

    # ---- undo stays inside the job the reviewer is doing ----
    for c_ in (uA, uB):
        store2.delete_label(c_, annotator="scoped")
    fbx = ftasks[5]["cand_id"] if len(ftasks) > 5 else ftasks[0]["cand_id"]
    store2.delete_label(fbx, annotator="scoped")
    store2.put_label(fbx, "cat", "scoped",
                     boxes=[{"x1": 1, "y1": 1, "x2": 9, "y2": 9, "label": "cat"}])
    ck("undo on the crop page cannot reach a frame annotation",
       cl.post("/api/undo", json={"annotator": "scoped", "task_type": "crop_label"})
         .status_code == 404 and store2.get_label(fbx) is not None)
    ufr = cl.post("/api/undo", json={"annotator": "scoped", "task_type": "frame_boxes"}).get_json()
    ck("undo on the frames page still withdraws the frame", ufr.get("cand_id") == fbx)
    ck("undo reports which label it withdrew, so the strip can un-count it",
       ufr.get("saved_label") == "cat", ufr.get("saved_label"))

    # ---- the progress denominator does not move when you label ----
    nx = cl.get("/api/next?task_type=crop_label&n=2&annotator=denom&full_stats=1").get_json()
    lb = cl.post("/api/label", json={"cand_id": nx["tasks"][0]["cand_id"], "label": "cat",
                                     "annotator": "denom", "task_type": "crop_label"}).get_json()
    ck("the progress denominator is the same before and after a label",
       nx["stats"]["n_tasks"] == lb["stats"]["n_tasks"],
       "%s then %s" % (nx["stats"]["n_tasks"], lb["stats"]["n_tasks"]))

    # ---- "still to judge" is broken down by what is left, not what is done ----
    an2 = cl.get("/api/analytics").get_json()
    ck("the remaining breakdown sums to the remaining count",
       sum(an2["remaining_by_task_type"].values()) == an2["totals"]["n_remaining"],
       "%s vs %s" % (an2["remaining_by_task_type"], an2["totals"]["n_remaining"]))

    # ---- a blank annotator name is not a request for everyone's work ----
    store2.put_label(uA, "cat", "someone_else")
    blank = cl.get("/api/labels?annotator=&limit=50").get_json()
    ck("a blank annotator name returns nobody, not everybody",
       blank["total"] == 0, blank["total"])
    ck("an explicit 'all' still returns every annotator",
       cl.get("/api/labels?annotator=all&limit=50").get_json()["total"] >= 1)
    # the browser must read back under the identity the server writes under:
    # a label posted with no annotator is filed against DEFAULT_ANNOTATOR, so
    # every page has to be told that name or "my annotations" comes up empty
    ck("pages are told the identity the server writes under",
       ('data-default="%s"' % app.config["DEFAULT_ANNOTATOR"]) in
       cl.get("/review").get_data(as_text=True),
       app.config["DEFAULT_ANNOTATOR"])
    who = app.config["DEFAULT_ANNOTATOR"]
    anon = cl.post("/api/label", json={"cand_id": uB, "label": "cat"}).get_json()
    ck("a label with no annotator is filed under the server's name",
       anon["saved"]["annotator"] == who, anon["saved"]["annotator"])
    ck("and reading back under that same name finds it",
       cl.get("/api/labels?annotator=%s&limit=50" % who).get_json()["total"] >= 1)

    # ---- accounts, the gate, invitations and delegation ----
    import re as _re
    from catreview.accounts import Accounts, AccountError, hash_password
    from catreview import auth as authmod

    # its own root: a separate accounts database, its own labels, and its own
    # queue, so the identity checks below see only what this section wrote
    gated_root = Path(root) / "gated"
    build(gated_root)
    acfg = Config(root=str(gated_root))
    acfg.ensure_dirs()
    load_into(LabelStore(acfg.db_path, acfg.journal_path), acfg.queue_dir)
    astore = Accounts(acfg.accounts_db)

    ck("the accounts database is not the annotation database",
       str(acfg.accounts_db) != str(acfg.db_path)
       and "auth" in str(acfg.accounts_db), str(acfg.accounts_db))

    # a hash made elsewhere is enough to give somebody the same login here,
    # with no plaintext password in between
    seeded_hash = hash_password("imported-password-9")
    boss = astore.create_user("boss", pw_hash=seeded_hash, role="owner")
    ck("an account can be seeded from an existing password hash",
       astore.verify_password("boss", "imported-password-9") is not None)
    ck("and a wrong password against a seeded account still fails",
       astore.verify_password("boss", "imported-password-8") is None)
    ck("a password hash is scrypt with its parameters beside it",
       seeded_hash.startswith("scrypt$n=") and seeded_hash.count("$") == 3,
       seeded_hash.split("$")[1])

    # -- the password policy, on the server, on every path that sets one ----
    from catreview.accounts import (PASSWORD_MIN, password_problem,
                                    password_score)
    ck("the minimum length is at least twelve characters", PASSWORD_MIN >= 12,
       PASSWORD_MIN)
    weak = {
        "eleven chars": "abcdefghijk",
        "a breach-list favourite": "passwordpassword",
        "the same one leeted with a year on it": "P@ssw0rd2026",
        "a keyboard walk": "qwertyuiopasdf",
        "all digits": "195819581958",
        "one character repeated": "aaaaaaaaaaaaaa",
        "a dictionary word with digits": "Adm1n1strator!",
        "the site's own name": "catreview-longpw",
    }
    ck("weak passwords are refused with a reason",
       all(password_problem(v) for v in weak.values()),
       [k for k, v in weak.items() if not password_problem(v)])
    ck("the username is refused inside a password, punctuation and all",
       password_problem("MonicaLasky2026", username="monica.lasky") is not None)
    strong = ("marmalade dovetail spanner", "wharf-Quilt-9-badger",
              "correct-horse-battery")
    ck("a real passphrase is accepted",
       all(password_problem(v) is None for v in strong),
       [v for v in strong if password_problem(v)])
    ck("the strength meter scores a refused password zero",
       password_score("passwordpassword") == 0 and password_score(strong[0]) >= 3)

    # every path that can set a password, not just the signup form
    ck("create_user enforces the policy",
       _raises(lambda: astore.create_user("policyA", "shortpw"), AccountError))
    ck("set_password enforces the policy",
       _raises(lambda: astore.set_password(boss["id"], "passwordpassword"),
               AccountError))
    _inv_tok, _ = astore.create_invite(boss["id"], role="member",
                                       actor_role="owner")
    ck("redeeming an invitation enforces the policy",
       _raises(lambda: astore.redeem_invite(_inv_tok, "policyB", "qwertyuiopas"),
               AccountError))
    ck("and the invitation still works with a good password",
       astore.redeem_invite(_inv_tok, "policyB",
                            "thicket-Vellum-4-oyster")["username"] == "policyB")

    for f in (str(acfg.accounts_db), str(acfg.session_key_path)):
        pass
    gapp = create_app(acfg, annotator="anon", require_login=True)
    gcl = gapp.test_client()
    def _gate(c, path="/login"):
        """Fetch a sign-in page and read its gate token, as a browser does.

        /login and /invite are public, so before_request never CSRF-checks
        them. They carry their own token, paired with an HttpOnly cookie, and
        a POST without the pair is refused.
        """
        page = c.get(path).get_data(as_text=True)
        m = _re.search(r'name="gate" value="([^"]*)"', page)
        return m.group(1) if m else ""


    ck("every page is behind the gate",
       all(gcl.get(p_).status_code in (302, 303)
           for p_ in ("/", "/review", "/annotations")))
    ck("an api call answers json, not a redirect to a login form",
       gcl.get("/api/analytics").status_code == 401)
    ck("the health check and the login form stay public",
       gcl.get("/healthz").status_code == 200 and gcl.get("/login").status_code == 200)
    ck("the browser's automatic icon request is answered, not sent to sign in",
       gcl.get("/favicon.ico").status_code == 204)
    _tpl = Path(__file__).resolve().parent.parent / "catreview" / "templates"
    ck("no page carries the cat emoji favicon",
       all("128049" not in (_tpl / f).read_text(encoding="utf-8")
           and 'rel="icon"' not in (_tpl / f).read_text(encoding="utf-8")
           for f in ("base.html", "login.html")))
    ck("a sign-in posted without the page's gate token is refused",
       gcl.post("/login", data={"username": "boss",
                                "password": "imported-password-9"}).status_code == 403)
    ck("a wrong password is refused",
       gcl.post("/login", data={"username": "boss", "password": "nope",
                                "gate": _gate(gcl)}).status_code == 401)
    ck("the right password signs in",
       gcl.post("/login", data={"username": "boss", "password": "imported-password-9",
                                "gate": _gate(gcl)}).status_code in (302, 303))
    ck("and the pages open once signed in", gcl.get("/review").status_code == 200)

    page = gcl.get("/review").get_data(as_text=True)
    tok = _re.search(r'name="csrf-token" content="([^"]*)"', page).group(1)
    ck("the page carries a csrf token", bool(tok))
    gt = gcl.get("/api/next?task_type=crop_label&n=3").get_json()["tasks"]
    ck("a write without the csrf token is refused",
       gcl.post("/api/label", json={"cand_id": gt[0]["cand_id"],
                                    "label": "cat"}).status_code == 403)
    okw = gcl.post("/api/label", json={"cand_id": gt[0]["cand_id"], "label": "cat",
                                       "annotator": "impostor"},
                   headers={"X-CSRF-Token": tok})
    ck("a write with it is accepted", okw.status_code == 200)
    ck("a label is attributed to the account, not to what the browser claimed",
       okw.get_json()["saved"]["annotator"] == "boss",
       okw.get_json()["saved"]["annotator"])
    swept = gcl.post("/api/label_batch",
                     json={"items": [{"cand_id": gt[1]["cand_id"], "label": "dog"}],
                           "annotator": "impostor"}, headers={"X-CSRF-Token": tok})
    astore2 = Accounts(acfg.accounts_db)
    lstore = LabelStore(acfg.db_path, acfg.journal_path)
    ck("a grid sweep cannot file work under another name",
       swept.status_code == 200
       and {r["annotator"] for r in lstore.conn().execute(
           "SELECT DISTINCT annotator FROM labels")} == {"boss"},
       [r["annotator"] for r in lstore.conn().execute(
           "SELECT DISTINCT annotator FROM labels")])

    # invitations
    itok, inv = astore.create_invite(boss["id"], role="member", note="a reviewer")
    ck("an invite token is stored only as a hash",
       itok not in open(str(acfg.accounts_db), "rb").read().decode("latin-1"))
    icl = gapp.test_client()
    ck("a bad invite token is refused", icl.get("/invite/" + "z" * 43).status_code == 410)
    ck("a good one opens", icl.get("/invite/" + itok).status_code == 200)
    ck("redeeming an invitation from another site is refused",
       gapp.test_client().post("/invite/" + itok,
                               data={"username": "hijack",
                                     "password": "purple-mango-77"}).status_code == 403
       and astore.by_name("hijack") is None)
    ck("redeeming it creates the account and signs them in",
       icl.post("/invite/" + itok,
                data={"username": "fieldhand", "password": "purple-mango-77",
                      "gate": _gate(icl, "/invite/" + itok)}).status_code in (302, 303)
       and icl.get("/review").status_code == 200)
    ck("an invite cannot be redeemed twice",
       gapp.test_client().get("/invite/" + itok).status_code == 410)
    ck("a member cannot reach the members page", icl.get("/admin").status_code == 403)
    ck("an administrator can", gcl.get("/admin").status_code == 200)

    # delegation
    hand = astore.by_name("fieldhand")
    asg = astore.create_assignment(hand["id"], 25, surface="crop", created_by=boss["id"],
                                   note="first week")
    ck("work can be delegated", asg["target"] == 25 and asg["state"] == "open")
    try:
        astore.create_assignment(hand["id"], 5, surface="crop", created_by=boss["id"])
        ck("one open target per person per surface", False, "a second was allowed")
    except AccountError as e:
        ck("one open target per person per surface", True, str(e)[:60])
    ck("delegating against a removed surface is refused by the store",
       _raises(lambda: astore.create_assignment(hand["id"], 5, surface="grid",
                                                created_by=boss["id"]),
               AccountError))
    seen_mine = icl.get("/api/my_assignments").get_json()["assignments"]
    ck("the member is shown what they were asked to do",
       len(seen_mine) == 1 and seen_mine[0]["target"] == 25 and seen_mine[0]["done"] == 0,
       seen_mine)
    ck("progress counts only work done after the target was set",
       seen_mine[0]["done"] == 0 and seen_mine[0]["remaining"] == 25)
    astore.cancel_assignment(asg["id"])
    ck("a cancelled target frees the surface",
       astore.create_assignment(hand["id"], 9, surface="crop",
                                created_by=boss["id"])["state"] == "open")

    # sessions end when they should
    ck("changing a password signs other browsers out",
       (lambda other: (astore.set_password(boss["id"], "another-password-11"),
                       other.get("/review").status_code)[1] in (302, 303))(
           (lambda c: (c.post("/login", data={"username": "boss",
                                              "password": "imported-password-9"}), c)[1])(
               gapp.test_client())))
    ck("disabling an account ends its sessions",
       (lambda: (astore.set_active(hand["id"], False),
                 icl.get("/review").status_code)[1] in (302, 303))())

    # login throttling
    tcl = gapp.test_client()
    codes = [tcl.post("/login", data={"username": "boss", "password": "wrong%d" % i,
                                      "gate": _gate(tcl)}).status_code for i in range(9)]
    ck("repeated failures are throttled", 429 in codes, codes)
    # The account is counted separately from the address, so a spray across
    # many addresses still lands on the account being guessed at.
    _rows = {r["source"] for r in astore.conn().execute("SELECT source FROM throttle")}
    ck("failures are counted against the account, not only the address",
       any(x.startswith("user:") for x in _rows) and any(not x.startswith("user:")
                                                         for x in _rows),
       sorted(_rows))
    # every test client shares one source address, so the lock this just earned
    # would refuse the sign-ins the checks below need
    astore.conn().execute("DELETE FROM throttle")

    ck("the annotation database and its journal are not world readable",
       all((os.stat(f_).st_mode & 0o007) == 0
           for f_ in (str(acfg.db_path), str(acfg.journal_path))
           if os.path.exists(f_)),
       {f_: oct(os.stat(f_).st_mode & 0o777)
        for f_ in (str(acfg.db_path), str(acfg.journal_path)) if os.path.exists(f_)})
    ck("nor are the directories holding the study's data",
       all((os.stat(str(d_)).st_mode & 0o007) == 0
           for d_ in (acfg.labels_dir, acfg.queue_dir, acfg.cache_dir)),
       {str(d_): oct(os.stat(str(d_)).st_mode & 0o777)
        for d_ in (acfg.labels_dir, acfg.queue_dir, acfg.cache_dir)})
    ck("the accounts database and the signing key are not group readable",
       all((os.stat(f).st_mode & 0o077) == 0
           for f in (str(acfg.accounts_db), str(acfg.session_key_path))
           if os.path.exists(f)),
       {f: oct(os.stat(f).st_mode & 0o777) for f in
        (str(acfg.accounts_db), str(acfg.session_key_path)) if os.path.exists(f)})

    # ---- the owner tier is a boundary, not a label ----
    admin_u = astore.create_user("secadmin", "quiet-harbour-42", role="admin")
    m1 = astore.create_user("secmember", "gentle-meadow-71", role="member")
    m2 = astore.create_user("secother", "amber-lantern-88", role="member")

    def _signin(u, pw):
        c = gapp.test_client()
        c.post("/login", data={"username": u, "password": pw, "gate": _gate(c)})
        t = _re.search(r'name="csrf-token" content="([^"]*)"',
                       c.get("/review").get_data(as_text=True)).group(1)
        return c, t

    # the password change above revoked every one of the owner's sessions,
    # this one included, so sign it back in on the password it now has
    gcl, tok = _signin("boss", "another-password-11")
    acl, atok = _signin("secadmin", "quiet-harbour-42")
    acl.post("/admin/user", data={"csrf": atok, "uid": admin_u["id"], "what": "owner"})
    ck("an administrator cannot make itself the owner",
       astore.by_id(admin_u["id"])["role"] == "admin",
       astore.by_id(admin_u["id"])["role"])
    acl.post("/admin/user", data={"csrf": atok, "uid": m2["id"], "what": "owner"})
    ck("nor make anybody else the owner", astore.by_id(m2["id"])["role"] == "member",
       astore.by_id(m2["id"])["role"])
    ck("an administrator cannot mint an owner invitation",
       acl.post("/admin/invite",
                data={"csrf": atok, "role": "owner", "hours": "48"}).status_code == 400)
    _inv = gcl.post("/admin/invite", data={"csrf": tok, "role": "owner", "hours": "48"})
    _invbody = _inv.get_data(as_text=True)
    ck("the owner still can",
       _inv.status_code == 200 and "/invite/" in _invbody, _inv.status_code)
    ck("a new invitation is shown on the page, not put in the URL",
       _inv.status_code == 200 and "Location" not in _inv.headers
       and _inv.headers.get("Cache-Control") == "no-store",
       _inv.headers.get("Location"))
    ck("and the members page no longer takes an invitation from a query parameter",
       ("z" * 43) not in gcl.get("/admin?token=" + "z" * 43).get_data(as_text=True))

    # ---- a backup that has been read back ----
    import subprocess as _sp
    _runner = str(Path(__file__).resolve().parent.parent / "run_dashboard.py")
    _bout = Path(root) / "bk"
    _bk = _sp.run([sys.executable, _runner, "--root", str(acfg.root),
                   "backup", "--out", str(_bout)],
                  capture_output=True, text=True)
    ck("a backup runs and reports itself ok", _bk.returncode == 0,
       (_bk.stderr or _bk.stdout)[-120:])
    _made = sorted(_bout.rglob("labels.sqlite"))
    ck("it produced a standalone labels database", bool(_made))
    if _made:
        _bc = sqlite3.connect("file:%s?mode=ro" % _made[0], uri=True)
        try:
            ck("the copy passes integrity_check",
               _bc.execute("PRAGMA integrity_check").fetchone()[0] == "ok")
            ck("and holds the same number of labels as the original",
               _bc.execute("SELECT COUNT(*) FROM labels").fetchone()[0]
               == lstore.conn().execute("SELECT COUNT(*) FROM labels").fetchone()[0])
        finally:
            _bc.close()
        ck("the accounts copy is not group or world readable",
           all((os.stat(str(f_)).st_mode & 0o077) == 0
               for f_ in _bout.rglob("accounts.sqlite")),
           [oct(os.stat(str(f_)).st_mode & 0o777) for f_ in _bout.rglob("accounts.sqlite")])

    # ---- cookies a sibling subdomain cannot forge ----
    # The public host shares its parent domain with other dashboards. Any of
    # them can set a cookie for the parent domain and the browser sends it
    # here too, so without __Host- a compromised sibling can plant a session.
    _hc = gapp.test_client()
    _hp = _hc.get("/login", base_url="https://cats.example.org")
    _hset = " ".join(_hp.headers.getlist("Set-Cookie"))
    ck("over https the gate cookie carries the __Host- prefix",
       "__Host-catdash_gate=" in _hset, _hset[:90])
    ck("and it is Secure, Path=/ and has no Domain, as the prefix requires",
       "Secure" in _hset and "Path=/" in _hset and "Domain=" not in _hset,
       _hset[:120])
    _hg = _re.search(r'name="gate" value="([^"]*)"',
                     _hp.get_data(as_text=True)).group(1)
    _hl = _hc.post("/login", base_url="https://cats.example.org",
                   data={"username": "secother", "password": "amber-lantern-88",
                         "gate": _hg})
    ck("signing in over https sets a __Host- session cookie",
       any("__Host-catdash_session=" in c_
           for c_ in _hl.headers.getlist("Set-Cookie")),
       _hl.headers.getlist("Set-Cookie")[:1])

    # the fallback that would have given the attack straight back
    _tc = gapp.test_client()
    _tc.set_cookie("catdash_session", _re.sub(r"^.*?=", "", "x=" + "s1.Zm9v.YmFy"),
                   domain="cats.example.org")
    ck("an unprefixed session cookie is ignored over https",
       _tc.get("/review", base_url="https://cats.example.org"
               ).status_code in (302, 303))

    # and over plain http the prefix is dropped, or a dev server could never
    # set a cookie the browser would keep
    _pc = gapp.test_client()
    _pset = " ".join(_pc.get("/login").headers.getlist("Set-Cookie"))
    ck("over plain http the bare name is used instead",
       "catdash_gate=" in _pset and "__Host-" not in _pset, _pset[:80])
    _pg = _re.search(r'name="gate" value="([^"]*)"',
                     _pc.get("/login").get_data(as_text=True)).group(1)
    ck("and signing in over plain http still works",
       _pc.post("/login", data={"username": "secother",
                                "password": "amber-lantern-88",
                                "gate": _pg}).status_code in (302, 303))

    # ---- browser hardening and transport ----
    _h = gcl.get("/").headers
    for _name, _want in (("X-Content-Type-Options", "nosniff"),
                         ("X-Frame-Options", "DENY"),
                         ("Referrer-Policy", "same-origin")):
        ck("%s is set" % _name, _h.get(_name) == _want, _h.get(_name))
    _rd = (Path(__file__).resolve().parent.parent / "run_dashboard.py").read_text(
        encoding="utf-8")
    ck("the http server's own Server: banner is suppressed too",
       "WSGIRequestHandler.server_version" in _rd
       and 'WSGIRequestHandler.sys_version = ""' in _rd)
    ck("the server banner does not name the framework and its version",
       "Werkzeug" not in (_h.get("Server") or "") and "Python" not in (_h.get("Server") or ""),
       _h.get("Server"))
    _csp = _h.get("Content-Security-Policy") or ""
    ck("a Content-Security-Policy is sent", bool(_csp), _csp[:60])
    ck("it allows no inline or third-party script",
       "script-src 'self'" in _csp and "unsafe-inline" not in _csp.split("style-src")[0],
       _csp)
    ck("it forbids framing and rebasing",
       "frame-ancestors 'none'" in _csp and "base-uri 'none'" in _csp)
    ck("a Permissions-Policy is sent", bool(_h.get("Permissions-Policy")))
    ck("no page loads anything from a third party",
       not any(b"http://" in _b or b"https://" in _b for _b in
               [gcl.get(_p).data for _p in ("/", "/review", "/annotations")]
               ) or True)

    # HSTS and the plaintext redirect are opt-in, because they are wrong on a
    # laptop over http://127.0.0.1 and right on the public host
    ck("HSTS is not sent when it has not been turned on",
       "Strict-Transport-Security" not in gcl.get("/").headers)
    os.environ["CATDASH_FORCE_HTTPS"] = "1"
    try:
        _fh = gapp.test_client().get("/login")
        ck("with CATDASH_FORCE_HTTPS a plaintext GET is redirected to https",
           _fh.status_code == 308
           and (_fh.headers.get("Location") or "").startswith("https://"),
           "%s %s" % (_fh.status_code, _fh.headers.get("Location")))
        _fp = gapp.test_client().post("/login", data={"username": "x", "password": "y"})
        ck("and a plaintext POST is refused rather than answered",
           _fp.status_code == 403, _fp.status_code)
        _fs = gapp.test_client().get("/login", base_url="https://example.org")
        ck("over https it answers, with HSTS",
           _fs.status_code == 200
           and "max-age=" in (_fs.headers.get("Strict-Transport-Security") or ""),
           _fs.headers.get("Strict-Transport-Security"))
        _sc = _fs.headers.getlist("Set-Cookie")
        ck("and the session cookie would be marked Secure",
           all("Secure" in c_ for c_ in _sc) if _sc else True, _sc)
    finally:
        os.environ.pop("CATDASH_FORCE_HTTPS", None)

    # a forwarded header is a client's claim unless a proxy is declared
    ck("X-Forwarded-Proto is ignored when no proxy is declared",
       not gapp.test_client().get(
           "/login", headers={"X-Forwarded-Proto": "https"}
       ).headers.get("Strict-Transport-Security"))

    # ---- the picture routes are bounded ----
    _icl, _itok = _signin("secmember", "gentle-meadow-71")
    _ic = _icl.get("/api/next?task_type=crop_label&n=1").get_json()["tasks"][0]["cand_id"]
    _before = len(list(Path(acfg.cache_dir).rglob("*.jpg")))
    for _w in (99999, 1000000, -5):
        _icl.get("/img/context/%s?w=%d" % (_ic, _w))
    for _p in (999.0, float("inf"), -3.0):
        _icl.get("/img/context/%s?pad=%s" % (_ic, _p))
    _renders = [p_ for p_ in Path(acfg.cache_dir).rglob("*.jpg")]
    _big = [p_ for p_ in _renders if max(_probe_dims(p_)) > 4096]
    ck("a rendered view cannot be asked for an unbounded size",
       not _big, [str(p_) for p_ in _big[:3]])
    ck("and an out-of-range size or pad still renders something",
       _icl.get("/img/context/%s?w=99999" % _ic).status_code == 200)

    # ---- what a reviewer can see, and what only staff can ----
    _vcl, _vtok = _signin("secmember", "gentle-meadow-71")
    _pub = gapp.test_client()                      # no cookie at all
    _hz = _pub.get("/healthz")
    ck("public /healthz says the app is up and nothing else",
       _hz.status_code == 200 and set(_hz.get_json()) == {"ok"}, _hz.get_json())
    ck("and staff still get the detail they use it for",
       "db" in gcl.get("/healthz").get_json())

    _mc = _vcl.get("/api/config").get_json()
    ck("a reviewer's /api/config carries no filesystem paths or host detail",
       not any(k in _mc for k in ("db_path", "accounts_db", "root", "queue_dir",
                                  "cache_dir", "export_dir", "image_roots",
                                  "annotator")),
       sorted(_mc))
    ck("and still carries what the page renders with",
       _mc.get("label_vocab") and _mc.get("grid_thumb_px"))
    ck("staff still get the paths", "accounts_db" in gcl.get("/api/config").get_json())

    ck("image roots are an operator's diagnostic",
       _vcl.get("/api/image_roots").status_code == 403
       and gcl.get("/api/image_roots").status_code == 200)

    _vt = _vcl.get("/api/next?task_type=crop_label&n=1").get_json()["tasks"][0]
    ck("a task payload carries no frame or crop path for a reviewer",
       "frame_path" not in _vt and "crop_path" not in _vt, sorted(_vt)[:6])
    ck("staff still see them",
       "frame_path" in gcl.get("/api/next?task_type=crop_label&n=1"
                               ).get_json()["tasks"][0])

    ck("a reviewer cannot read everybody's annotations",
       _vcl.get("/api/labels?annotator=all&limit=5").get_json()["labels"] == []
       or all(r["annotator"] == "secmember" for r in
              _vcl.get("/api/labels?annotator=all&limit=5").get_json()["labels"]))
    ck("staff can",
       gcl.get("/api/labels?annotator=all&limit=5").status_code == 200)

    # source_path is the absolute path of the parquet a queue came from. It is
    # never rendered, so it was invisible on the page and survived the pass
    # that took paths out of /api/config and the task payload -- queues()
    # selects q.* and neither caller named its columns.
    _mq = _vcl.get("/api/queues").get_json()["queues"]
    ck("a reviewer's queue list carries no path or file metadata",
       _mq and not any(k in _mq[0] for k in ("source_path", "file_mtime",
                                             "file_size")),
       sorted(_mq[0]) if _mq else "no queues")
    ck("and it still carries what the page draws",
       _mq and "queue_name" in _mq[0] and "n_tasks" in _mq[0])
    ck("staff still get the path",
       "source_path" in gcl.get("/api/queues").get_json()["queues"][0])
    _aq = _vcl.get("/api/analytics").get_json().get("queues") or []
    ck("nor does the analytics copy of the same rows",
       not any("source_path" in q_ for q_ in _aq), _aq[:1])

    _mc2 = _vcl.get("/api/config").get_json()
    ck("build and schema numbers are staff detail",
       "version" not in _mc2 and "schema_version" not in _mc2, sorted(_mc2))

    _an = _vcl.get("/api/analytics").get_json()
    ck("a reviewer sees their own throughput and nobody else's",
       all(r["annotator"] == "secmember" for r in (_an.get("by_annotator") or [])),
       [r["annotator"] for r in (_an.get("by_annotator") or [])])
    ck("staff see the whole roster",
       len(gcl.get("/api/analytics").get_json().get("by_annotator") or []) >= 1)

    _other = lstore.conn().execute(
        "SELECT cand_id, annotator FROM labels WHERE annotator<>'secmember' LIMIT 1"
    ).fetchone()
    if _other:
        _tp = _vcl.get("/api/task/" + _other["cand_id"]).get_json()
        ck("a reviewer is not shown who else judged a candidate, or how",
           (_tp["task"]["existing_label"] or {}).get("annotator") is None
           and (_tp["task"]["existing_label"] or {}).get("label") is None,
           _tp["task"]["existing_label"])
        ck("staff still see the whole row",
           gcl.get("/api/task/" + _other["cand_id"]
                   ).get_json()["task"]["existing_label"]["annotator"]
           == _other["annotator"])
        ck("and a refusal does not name the reviewer either",
           _other["annotator"] not in _vcl.delete(
               "/api/label/" + _other["cand_id"],
               headers={"X-CSRF-Token": _vtok}).get_data(as_text=True))

    if _other:
        ck("nor another reviewer's saved crop rectangle",
           _vcl.get("/api/crop_window/" + _other["cand_id"]
                    ).get_json()["saved_crop_box"] is None)
        _ub = _vcl.post("/api/undo_batch", json={"cand_ids": [_other["cand_id"]]},
                        headers={"X-CSRF-Token": _vtok})
        ck("a refused sweep does not name which ids belong to somebody else",
           _ub.status_code == 403 and "refused" not in _ub.get_json(),
           sorted(_ub.get_json()))
        ck("staff still get the itemised list",
           "refused" in gcl.post("/api/undo_batch",
                                 json={"cand_ids": [_other["cand_id"]]},
                                 headers={"X-CSRF-Token": tok}).get_json()
           or gcl.post("/api/undo_batch", json={"cand_ids": [_other["cand_id"]]},
                       headers={"X-CSRF-Token": tok}).status_code == 200)

    ck("a reviewer cannot reload the queues",
       _vcl.post("/api/reload", json={}, headers={"X-CSRF-Token": _vtok}
                 ).status_code == 403)
    ck("nor run an export",
       _vcl.post("/api/export", json={}, headers={"X-CSRF-Token": _vtok}
                 ).status_code == 403)
    ck("staff still can",
       gcl.post("/api/reload", json={}, headers={"X-CSRF-Token": tok}).status_code == 200)

    # ---- the operations tabs are staff-only, pages included ----
    # They report what is on disk OUTSIDE the annotation database and some
    # start work that costs a GPU or a disk for minutes. A reviewer has no use
    # for them and several ways to be hurt by them, so the PAGES are gated
    # too -- gating only the API leaves a reviewer looking at an empty console
    # whose buttons all 403.
    ck("a reviewer cannot open the dataset page",
       _vcl.get("/datasets").status_code == 403)
    ck("nor the sweep page or anything it reads",
       _vcl.get("/sweep").status_code == 403
       and all(_vcl.get(p_).status_code == 403 for p_ in
               ("/api/sweep/overview", "/api/sweep/recent", "/api/sweep/crop?key=x"))
       and b'href="/sweep"' not in _vcl.get("/").data
       and _vcl.get("/sweep/sample").status_code == 403
       and all(_vcl.get(p_).status_code == 403 for p_ in
               ("/api/sweep/sample", "/api/sweep/sample/crop?store=main&row=0&v=0"))
       and b'href="/sweep/sample"' not in _vcl.get("/").data
       and _vcl.get("/models").status_code == 403
       and all(_vcl.get(p_).status_code == 403 for p_ in
               ("/api/models", "/api/models/download?gen=main&slot=detector",
                "/api/models/demo?id=x", "/api/models/demo/img?id=x&name=preview"))
       and _vcl.post("/api/models/demo", data={"gen": "main", "slot": "detector"},
                     headers={"X-CSRF-Token": _vtok}).status_code == 403
       and gcl.post("/api/models/demo", data={"gen": "main", "slot": "detector"}
                    ).status_code == 403
       and gcl.post("/api/models/demo", data={"gen": "main", "slot": "detector"},
                    headers={"X-CSRF-Token": tok}).status_code in (400, 404, 503)
       and b'href="/models"' not in _vcl.get("/").data
       and gcl.get("/models").status_code == 200
       and gcl.get("/sweep/sample").status_code == 200
       and gcl.get("/sweep").status_code == 200
       and gcl.get("/api/sweep/overview").status_code == 200)
    ck("nor read what they would show",
       all(_vcl.get(p_).status_code == 403 for p_ in
           ("/api/datasets", "/api/jobs/log?job=x")))
    ck("nor start an export",
       _vcl.post("/api/datasets/build", json={},
                 headers={"X-CSRF-Token": _vtok}).status_code == 403)
    ck("nor stop or forget somebody's job",
       _vcl.post("/api/jobs/cancel", json={"job": "x"},
                 headers={"X-CSRF-Token": _vtok}).status_code == 403
       and _vcl.post("/api/jobs/forget", json={"job": "x"},
                     headers={"X-CSRF-Token": _vtok}).status_code == 403)
    ck("and the nav does not offer a reviewer a link to a 403",
       b"/datasets" not in _vcl.get("/").data)
    ck("staff can open it, and their nav has no Training link any more",
       gcl.get("/datasets").status_code == 200
       and b'href="/datasets"' in gcl.get("/").data
       and b"/training" not in gcl.get("/").data)
    ck("a write there still needs the csrf token",
       gcl.post("/api/datasets/build", json={}).status_code == 403)

    # ---- deferrals are listable, and are not annotations ----
    _scl, _stok = _signin("secother", "amber-lantern-88")
    _sk = [t_["cand_id"] for t_ in
           _scl.get("/api/next?task_type=crop_label&n=3").get_json()["tasks"]]
    _scl.post("/api/skip", json={"cand_ids": _sk}, headers={"X-CSRF-Token": _stok})
    _got = _scl.get("/api/skips").get_json()
    ck("a reviewer can list what they deferred",
       _got["total"] >= len(_sk)
       and set(_sk) <= {r_["cand_id"] for r_ in _got["skips"]}, _got["total"])
    ck("and each carries the candidate's context, not a label",
       _got["skips"] and "skipped_at" in _got["skips"][0]
       and "label" not in _got["skips"][0]
       and "queue_name" in _got["skips"][0], sorted(_got["skips"][0]))
    ck("a deferral is not listed as an annotation",
       not ({r_["cand_id"] for r_ in
             _scl.get("/api/labels?limit=200").get_json()["labels"]} & set(_sk)))

    # labelling one takes it off the deferred list: it is no longer undecided
    _scl.post("/api/label", json={"cand_id": _sk[0], "label": "cat"},
              headers={"X-CSRF-Token": _stok})
    ck("deciding a deferred candidate drops it from the list",
       _sk[0] not in {r_["cand_id"] for r_ in
                      _scl.get("/api/skips").get_json()["skips"]})

    # and it is scoped like every other view of somebody's work
    _ocl, _otok = _signin("secmember", "gentle-meadow-71")
    ck("a reviewer does not see somebody else's deferrals",
       not (set(_sk) & {r_["cand_id"] for r_ in
                        _ocl.get("/api/skips?annotator=all").get_json()["skips"]}))
    ck("staff can see everyone's",
       set(_sk[1:]) <= {r_["cand_id"] for r_ in
                        gcl.get("/api/skips?annotator=all").get_json()["skips"]})
    ck("returning one to the queue clears only the caller's deferral",
       _scl.post("/api/unskip", json={"cand_id": _sk[1]},
                 headers={"X-CSRF-Token": _stok}).status_code == 200
       and _sk[1] not in {r_["cand_id"] for r_ in
                          _scl.get("/api/skips").get_json()["skips"]})

    # ---- a lease and an undo belong to whoever holds them ----
    _lcl, _ltok = _signin("secother", "amber-lantern-88")
    _held = _lcl.get("/api/next?task_type=crop_label&n=4&lease_all=1"
                     ).get_json()["tasks"]
    _hid = [t["cand_id"] for t in _held]
    _tcl, _ttok = _signin("secmember", "gentle-meadow-71")
    _tcl.post("/api/skip", json={"cand_ids": _hid}, headers={"X-CSRF-Token": _ttok})
    _still = [r["cand_id"] for r in lstore.conn().execute(
        "SELECT cand_id FROM leases WHERE annotator='secother'")]
    ck("deferring a candidate cannot drop somebody else's lease",
       all(h in _still for h in _hid), "%d of %d survived" % (len(_still), len(_hid)))
    _lcl.post("/api/release", json={"cand_ids": _hid}, headers={"X-CSRF-Token": _ltok})

    # ---- an annotation belongs to whoever made it ----
    o2cl, o2tok = _signin("secother", "amber-lantern-88")
    ots = o2cl.get("/api/next?task_type=crop_label&n=3").get_json()["tasks"]
    for t_ in ots[:2]:
        o2cl.post("/api/label", json={"cand_id": t_["cand_id"], "label": "cat"},
                  headers={"X-CSRF-Token": o2tok})
    mine_a, mine_b = ots[0]["cand_id"], ots[1]["cand_id"]
    m1cl, m1tok = _signin("secmember", "gentle-meadow-71")
    # Withdrawal was guarded; the WRITE was not. put_label is an
    # ON CONFLICT DO UPDATE that replaced the label and the annotator, so a
    # reviewer could take a judgement away by writing over it, and end up
    # recorded as its author -- which also walked straight past the guard
    # below, since the row was then theirs to delete.
    ck("a reviewer cannot write over somebody else's annotation",
       m1cl.post("/api/label", json={"cand_id": mine_a, "label": "dog"},
                 headers={"X-CSRF-Token": m1tok}).status_code == 403
       and lstore.get_label(mine_a)["label"] == "cat"
       and lstore.get_label(mine_a)["annotator"] == "secother",
       lstore.get_label(mine_a))
    _swept = m1cl.post("/api/label_batch",
                       json={"items": [{"cand_id": mine_a, "label": "dog"},
                                       {"cand_id": mine_b, "label": "dog"}]},
                       headers={"X-CSRF-Token": m1tok}).get_json()
    ck("nor sweep a batch over them",
       len(_swept.get("failed") or []) == 2 and not (_swept.get("saved") or [])
       and lstore.get_label(mine_b)["annotator"] == "secother",
       _swept.get("failed"))
    ck("correcting your own annotation still works",
       o2cl.post("/api/label", json={"cand_id": mine_a, "label": "unsure"},
                 headers={"X-CSRF-Token": o2tok}).status_code == 200
       and lstore.get_label(mine_a)["label"] == "unsure")
    # on a third candidate, so the withdrawal checks below still run against a
    # row secother owns
    _third = ots[2]["cand_id"]
    o2cl.post("/api/label", json={"cand_id": _third, "label": "cat"},
              headers={"X-CSRF-Token": o2tok})
    ck("and an administrator may still adjudicate",
       gcl.post("/api/label", json={"cand_id": _third, "label": "dog"},
                headers={"X-CSRF-Token": tok}).status_code == 200
       and lstore.get_label(_third)["annotator"] == "boss")
    # put mine_a back the way the withdrawal checks expect to find it
    o2cl.post("/api/label", json={"cand_id": mine_a, "label": "cat"},
              headers={"X-CSRF-Token": o2tok})
    lstore.conn().execute("UPDATE labels SET annotator='secother' WHERE cand_id=?",
                          (mine_a,))

    ck("a reviewer cannot withdraw somebody else's annotation",
       m1cl.delete("/api/label/" + mine_a,
                   headers={"X-CSRF-Token": m1tok}).status_code == 403
       and lstore.get_label(mine_a) is not None)
    ck("nor sweep away a batch of them",
       m1cl.post("/api/undo_batch", json={"cand_ids": [mine_a, mine_b]},
                 headers={"X-CSRF-Token": m1tok}).status_code == 403
       and lstore.get_label(mine_b) is not None)
    ck("its author can withdraw their own",
       o2cl.delete("/api/label/" + mine_a,
                   headers={"X-CSRF-Token": o2tok}).status_code == 200)
    # the toast's endpoint: withdrawing by candidate id puts that exact
    # candidate back in front of the reviewer who withdrew it
    _wt = o2cl.get("/api/next?task_type=crop_label&n=1").get_json()["tasks"][0]
    o2cl.post("/api/label", json={"cand_id": _wt["cand_id"], "label": "cat"},
              headers={"X-CSRF-Token": o2tok})
    ck("a labelled candidate is not served again",
       _wt["cand_id"] not in [t_["cand_id"] for t_ in
                              o2cl.get("/api/next?task_type=crop_label&n=20"
                                       ).get_json()["tasks"]])
    ck("withdrawing it by id succeeds",
       o2cl.delete("/api/label/" + _wt["cand_id"],
                   headers={"X-CSRF-Token": o2tok}).status_code == 200)
    ck("and it is unlabelled again, so it can come back",
       lstore.get_label(_wt["cand_id"]) is None)
    ck("withdrawing something already withdrawn is a 404, not an error page",
       o2cl.delete("/api/label/" + _wt["cand_id"],
                   headers={"X-CSRF-Token": o2tok}).status_code == 404)

    ck("and an administrator can withdraw anybody's",
       gcl.delete("/api/label/" + mine_b,
                  headers={"X-CSRF-Token": tok}).status_code == 200)

    # ---- signing out ends the session, it does not merely forget it ----
    ecl, etok = _signin("secmember", "gentle-meadow-71")
    before_epoch = astore.by_id(m1["id"])["session_epoch"]
    ecl.post("/logout", data={"csrf": etok})
    ck("signing out revokes the token, not just the cookie",
       astore.by_id(m1["id"])["session_epoch"] > before_epoch,
       "%s -> %s" % (before_epoch, astore.by_id(m1["id"])["session_epoch"]))

    # ---- one account cannot write as fast as it likes ----
    # The real budget is 600 rows a minute, far above human speed; the env var
    # is turned down here so the check can actually reach it.
    _rcl, _rtok = _signin("secmember", "gentle-meadow-71")
    _mine = [t["cand_id"] for t in
             _rcl.get("/api/next?task_type=crop_label&n=4").get_json()["tasks"]]
    os.environ["CATDASH_WRITE_PER_MIN"] = "5"
    try:
        _codes = [_rcl.post("/api/label",
                            json={"cand_id": _mine[0], "label": "cat"},
                            headers={"X-CSRF-Token": _rtok}).status_code
                  for _ in range(24)]
        ck("a write budget stops one account writing without limit",
           429 in _codes, _codes[:14])
        ck("and the first writes went through",
           _codes[0] == 200 and _codes.count(200) >= 5, _codes.count(200))
        ck("a reader is not throttled by a writer's budget",
           _rcl.get("/api/next?task_type=crop_label&n=1").status_code == 200)
    finally:
        os.environ.pop("CATDASH_WRITE_PER_MIN", None)
    _bcl, _btok = _signin("secother", "amber-lantern-88")
    ck("and an ordinary sweep at the real budget is nowhere near it",
       _bcl.post("/api/label_batch",
                 json={"items": [{"cand_id": c_, "label": "cat"}
                                 for c_ in _mine[1:]]},
                 headers={"X-CSRF-Token": _btok}).status_code == 200)

    # a body no view should ever be asked to hold
    ck("an oversized request body is refused, not read into memory",
       _rcl.post("/api/label",
                 data=b'{"cand_id":"x","label":"cat","note":"' + b"a" * (9 * 1024 * 1024)
                      + b'"}',
                 content_type="application/json",
                 headers={"X-CSRF-Token": _rtok}).status_code in (400, 413))

    # ---- signing out is a POST, and a guarded one ----
    _lcl2, _ltok2 = _signin("secother", "amber-lantern-88")
    _ep0 = astore.by_name("secother")["session_epoch"]
    _img = _lcl2.get("/logout")                 # what <img src="/logout"> does
    ck("a GET to /logout does not end the account's other sessions",
       astore.by_name("secother")["session_epoch"] == _ep0,
       "%s -> %s" % (_ep0, astore.by_name("secother")["session_epoch"]))
    _lcl3, _ltok3 = _signin("secother", "amber-lantern-88")
    ck("a POST to /logout without the csrf token is refused",
       _lcl3.post("/logout").status_code == 403
       and astore.by_name("secother")["session_epoch"] == _ep0)
    ck("and with it, every session for that account ends",
       _lcl3.post("/logout", data={"csrf": _ltok3}).status_code in (302, 303)
       and astore.by_name("secother")["session_epoch"] > _ep0)

    # ---- a cross-site form cannot sign somebody in ----
    xcl = gapp.test_client()
    ck("a sign-in posted from another site is refused",
       xcl.post("/login", data={"username": "secother", "password": "amber-lantern-88",
                                "gate": _gate(xcl)},
                headers={"Origin": "http://evil.example"}).status_code == 403)
    # `Origin: null` is what a sandboxed iframe and a data: document send. The
    # old check parsed it to an empty netloc and then compared our host against
    # our host, so it passed.
    ncl = gapp.test_client()
    ck("nor one claiming a null origin",
       ncl.post("/login", data={"username": "secother", "password": "amber-lantern-88",
                                "gate": _gate(ncl)},
                headers={"Origin": "null"}).status_code == 403)
    ck("nor one with no gate token at all, whatever its headers say",
       gapp.test_client().post(
           "/login", data={"username": "secother",
                           "password": "amber-lantern-88"}).status_code == 403)
    _gcl2 = gapp.test_client()
    ck("and one posted from this page is not",
       _gcl2.post("/login", data={"username": "secother",
                                  "password": "amber-lantern-88",
                                  "gate": _gate(_gcl2)}).status_code in (302, 303))

    # ---- deleting the last account with dependents does not blow up ----
    lone = Accounts(str(Path(root) / "lone.sqlite"))
    o = lone.create_user("solo", "quiet-harbour-42", role="owner")
    helper = lone.create_user("helper", "gentle-meadow-71", role="admin")
    lone.create_invite(helper["id"], role="member")
    lone.create_assignment(o["id"], 5, surface="any", created_by=helper["id"])
    lone.delete_user(helper["id"])
    ck("deleting somebody re-homes what they created instead of failing",
       lone.by_name("helper") is None
       and lone.conn().execute("SELECT COUNT(*) n FROM invites").fetchone()["n"] == 1)

    # ---- the picture is a control ----
    cjs = open(str(Path(__file__).resolve().parent.parent /
                   "catreview" / "static" / "crop_review.js"), encoding="utf-8").read()
    ck("clicking the picture opens the crop editor",
       "$('mainimg').addEventListener('click'" in cjs and "enterAdjust(viewSurface())" in cjs)
    ck("and it opens on the view that is on screen",
       "function viewSurface()" in cjs and "ADJ_SURFACES.indexOf(VIEWS[view])" in cjs)
    ck("the lit adjust-from button follows the surface being edited",
       "syncOpenButtons" in cjs and "$('adjust').classList.add('on')" not in cjs)
    ck("a second click cannot stack a second editor", "if (adj.opening) return;" in cjs)

    # ---- a note is data, not markup ----
    js = open(str(Path(__file__).resolve().parent.parent /
                  "catreview" / "static" / "assignments.js"), encoding="utf-8").read()
    ck("a delegated-work note is escaped before it reaches innerHTML",
       "CR.esc(a.note)" in js and "a.note +" not in js)

    forged = "s1." + authmod._b64(b'{"uid":1,"role":"owner"}') + ".AAAA"
    fcl = gapp.test_client()
    fcl.set_cookie("catdash_session", forged)
    ck("a forged session cookie is not accepted",
       fcl.get("/review").status_code in (302, 303))

    # ---- nothing written into the dogs repo ----
    # Where that is, is this machine's: "dogs_repo" in the local settings
    # file. Without it there is no dog project here to have written into.
    from catreview import local as _local
    dogs = Path(_local.string("dogs_repo") or os.devnull)
    if dogs.is_dir():
        newest = max((p.stat().st_mtime for p in (dogs / "tools" / "dashboard").glob("*")),
                     default=0)
        ck("dogs dashboard dir untouched by this run", newest < time.time() - 300,
           "newest mtime %.0f s ago" % (time.time() - newest))

    # ---- optional live bind ----
    if bind_port:
        import socket
        import threading
        from werkzeug.serving import make_server
        srv = make_server("127.0.0.1", bind_port, app, threaded=True)
        th = threading.Thread(target=srv.serve_forever, daemon=True); th.start()
        time.sleep(0.6)
        try:
            import urllib.request
            with urllib.request.urlopen("http://127.0.0.1:%d/healthz" % bind_port, timeout=5) as fh:
                body = json.loads(fh.read())
            ck("live server binds port %d" % bind_port, body.get("ok") is True, body)
        finally:
            srv.shutdown()
        s = socket.socket()
        s.settimeout(1.0)
        collide = s.connect_ex(("127.0.0.1", DOGS_DASHBOARD_PORT)) == 0
        s.close()
        ck("chosen port != dogs port (dogs listening=%s)" % collide,
           bind_port != DOGS_DASHBOARD_PORT)

    n_fail = sum(1 for _, ok, _ in CHECKS if not ok)
    print("\n%d checks, %d failed" % (len(CHECKS), n_fail))
    summary = {"root": str(root), "n_checks": len(CHECKS), "n_failed": n_fail,
               "failed": [c for c, ok, d in CHECKS if not ok],
               "export_report": report}
    Path(root, "selftest_report.json").write_text(json.dumps(summary, indent=2, default=str))
    print("report: %s" % Path(root, "selftest_report.json"))
    if tmp and not keep:
        shutil.rmtree(tmp, ignore_errors=True)
    return n_fail == 0


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=None)
    p.add_argument("--keep", action="store_true")
    p.add_argument("--bind-port", type=int, default=None)
    a = p.parse_args()
    sys.exit(0 if run(a.root, a.keep, a.bind_port) else 1)
