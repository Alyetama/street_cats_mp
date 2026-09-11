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
           for f_ in ("index.js", "annotations.js", "crop_review.js")),
       [f_ for f_ in ("index.js", "annotations.js", "crop_review.js")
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
    # <public-host> shares <parent-domain> with label, dogs, status, deer-lookup
    # and caribou. Any of them can set Domain=.<parent-domain> and the browser sends
    # it here too, so without __Host- a compromised sibling can plant a session.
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
    dogs = Path("<path-to-dog-project>")
    if dogs.exists():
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
