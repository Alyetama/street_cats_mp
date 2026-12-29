"""Flask application — standalone cat review dashboard.

Nothing is imported from, shared with, or written into the street_dogs_mp
dashboard: separate package, separate SQLite file, separate port (8611 vs
the dogs dashboard's 8050), separate asset cache.
"""
import json
import os
import sys
import time

from flask import (Flask, Response, abort, jsonify, render_template, request,
                   send_file)

from werkzeug.exceptions import RequestEntityTooLarge

from . import SCHEMA_VERSION, __version__
from .config import DOGS_DASHBOARD_PORT, Config
from .contract import (BOX_LABEL_VOCAB, LABEL_VOCAB, TASK_TYPES,
                       derive_frame_label)
from .accounts import Accounts
from .db import LabelStore
from .export import export_all
from . import datasets as dsmod
from . import jobs as jobsmod
from . import sweep as swmod
from . import catmap as cmmod
from . import sweepsample as ssmod
from . import shelf as shmod
from .imaging import CROP_PAD_FRAC, Renderer, probe_size
from .queues import load_into
from . import auth as authmod

# Advisory automated fields. Shown to the reviewer as context, NEVER used to
# pre-fill or pre-select a human label — the paper reports human-vs-automated
# agreement and a pre-filled control would destroy that comparison.
ADVISORY_FIELDS = ("siglip_cat", "siglip_top1", "siglip_top1_p", "llm_verdict",
                   "llm_conf", "priority", "source_pool", "box_px")


def create_app(cfg=None, annotator="anon", require_login=True):
    cfg = cfg or Config()
    cfg.ensure_dirs()
    app = Flask(__name__, template_folder="templates", static_folder="static")
    # A request body is read into memory before any view sees it. Unset, Flask
    # has no ceiling at all, so one signed-in reviewer posting a large JSON
    # body is an out-of-memory condition for everyone. The largest legitimate
    # body here is a 200-item label_batch, which is a few hundred kilobytes.
    app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
    app.config["CATDASH"] = cfg
    store = LabelStore(cfg.db_path, cfg.journal_path)
    rend = Renderer(cfg)
    # Work that outlives a request. Reading only -- nothing is started at
    # import time -- so constructing it costs a mkdir.
    jobstore = jobsmod.JobStore(cfg.jobs_dir)
    # Where this package's own command-line programs live. Derived from the
    # package, NOT from cfg.root: --root names the DATA root and the two are
    # only the same by convention. The selftest runs against a temp root with
    # no source tree under it, and so does anyone who points --db or --root
    # somewhere else, and a job assembled from cfg.root would run a script
    # that is not there.
    dashboard_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    app.config["STORE"] = store
    app.config["RENDERER"] = rend
    app.config["DEFAULT_ANNOTATOR"] = annotator
    app.config["REQUIRE_LOGIN"] = bool(require_login)
    # `require_login=False` exists for the selftest's business-logic checks,
    # which have their own dedicated coverage of the gate. Serving always
    # turns it on.
    accounts = Accounts(cfg.accounts_db) if require_login else None
    app.config["ACCOUNTS"] = accounts

    # ---- per-account write budget ----------------------------------------
    # Nothing bounded how fast one account could write. put_label is a durable
    # write each (BEGIN IMMEDIATE, fsync, a journal line), and label_batch does
    # 200 per request, so a signed-in reviewer could stamp a fabricated label
    # on every candidate in the corpus in well under a minute -- the ownership
    # check added elsewhere stops them destroying ANOTHER reviewer's work, but
    # not filling the unlabelled remainder with noise.
    #
    # A token bucket per account, in process. Deliberately far above human
    # speed: grid triage is a real tool for sweeping 48 crops at a time and a
    # fast reviewer doing sweeps back to back must never meet this. It bounds
    # the damage a script can do in a minute, which is the point.
    # CATDASH_WRITE_PER_MIN raises or lowers it; the burst is twice a minute's
    # worth, so a reviewer who has been reading for a while can still empty a
    # held page in one go.
    WRITE_PER_MIN_DEFAULT = 600.0
    ENV_WRITE_PER_MIN = "CATDASH_WRITE_PER_MIN"
    _buckets = {}
    _bucket_lock = __import__("threading").Lock()

    def _write_per_min():
        try:
            v = float(os.environ.get(ENV_WRITE_PER_MIN, "") or WRITE_PER_MIN_DEFAULT)
        except (TypeError, ValueError):
            return WRITE_PER_MIN_DEFAULT
        return max(1.0, v)

    def _spend(actor, n=1):
        """Take n tokens for `actor`. False when the bucket is empty."""
        per_min = _write_per_min()
        WRITE_BURST = 2.0 * per_min
        WRITE_REFILL = per_min / 60.0
        now = time.time()
        with _bucket_lock:
            have, when = _buckets.get(actor, (WRITE_BURST, now))
            have = min(WRITE_BURST, have + (now - when) * WRITE_REFILL)
            if have < n:
                _buckets[actor] = (have, now)
                return False
            if len(_buckets) > 10000:
                _buckets.clear()
            _buckets[actor] = (have - n, now)
            return True

    def _too_fast(n=1):
        """A 429, or None. Staff are metered too: a runaway script is a
        runaway script whoever is signed in to it."""
        if _spend(who(), n):
            return None
        return jsonify(
            ok=False,
            error="That is more writes than this account is allowed in a "
                  "minute. Wait a moment and try again."), 429

    def _body():
        """The posted JSON object, or an empty one.

        `_body()` guards an ABSENT body, not one of
        the wrong shape: `[1, 2]` is truthy, so every caller that went on to
        do .get() on it raised AttributeError straight out of the view and
        answered 500 with a traceback. /api/undo, /api/skip and /api/unskip all
        did, from the first commit in this repository.
        """
        b = request.get_json(silent=True)
        return b if isinstance(b, dict) else {}

    def _int(value, default, lo=None, hi=None):
        """A query parameter is whatever the caller typed. int('abc') raised
        straight out of the view and became a 500 with a traceback."""
        try:
            n = int(value)
        except (TypeError, ValueError):
            return default
        if lo is not None:
            n = max(lo, n)
        if hi is not None:
            n = min(hi, n)
        return n

    # Filters a reviewer may narrow the crop queue with.
    #
    # Keys are matched against LabelStore.FILTERS, so a request cannot name a
    # column; values are bound, never interpolated. The numeric ones are
    # clamped rather than rejected, the same way every other query parameter
    # here is, so a hand-typed URL degrades instead of 500ing.
    TEXT_FILTERS = ("camera_type", "iso3", "stratum", "llm_verdict", "siglip_top1")
    NUM_FILTERS = {"min_box": (0.0, 1e6), "max_box": (0.0, 1e6),
                   "min_siglip": (0.0, 1.0), "max_siglip": (0.0, 1.0),
                   "min_llm_conf": (0.0, 1.0)}

    def _filters(src=None):
        """The active filters, from the query string or a JSON body."""
        get = (src.get if isinstance(src, dict)
               else lambda k, d=None: request.args.get(k, d))
        out = {}
        for k in TEXT_FILTERS:
            v = get(k)
            if isinstance(v, str) and v and v != "all":
                out[k] = v[:64]
        v = get("is_pano")
        if v in ("0", "1", 0, 1):
            out["is_pano"] = int(v)
        for k, (lo, hi) in NUM_FILTERS.items():
            v = get(k)
            if v is None or v == "":
                continue
            try:
                f = float(v)
            except (TypeError, ValueError):
                continue
            if f != f:                      # NaN never compares true anyway
                continue
            out[k] = max(lo, min(hi, f))
        return out

    def _id_list(value, field="cand_ids"):
        """A list of candidate ids, or a 400.

        A bare string used to be accepted and iterated character by character,
        so {"cand_ids": "x"} quietly deferred a candidate called 'x'.
        """
        if value is None:
            return []
        if isinstance(value, str) or not isinstance(value, (list, tuple)):
            abort(400, "%s must be a list of candidate ids" % field)
        return [c for c in value if isinstance(c, str) and c]

    @app.teardown_appcontext
    def _release_db(_exc=None):
        # the dev server is a thread per request; without this each one leaks
        # its SQLite handle and the WAL descriptor alongside it
        store.close_local()

    # Static assets are served with a long max-age and, until now, at a URL
    # that never changed. A browser that had the old crop_review.js therefore
    # kept it for four hours while the HTML -- which is no-store -- arrived
    # fresh on every load, so a deploy could hand somebody a new page wired to
    # a stale script. That is exactly what happened to the filter panel: the
    # markup rendered and the script that fills it was four hours old.
    #
    # The mtime goes in the query string, so a changed file is a changed URL
    # and the cache is bypassed for that file only. Read per render: a stat()
    # is cheap next to the template, and it means editing a script during
    # development does not need a restart to be picked up.
    def asset(name):
        # A template may name a file in a subdirectory (vendor/echarts.min.js),
        # so this cannot simply basename. It normalises instead and refuses
        # anything that climbs, is absolute, or is not a plain relative path --
        # a Jinja global is not somewhere to be able to reach out of static/.
        name = str(name).replace("\\", "/").lstrip("/")
        parts = [p for p in name.split("/") if p not in ("", ".")]
        if not parts or any(p == ".." for p in parts):
            return "/static/"
        name = "/".join(parts)
        try:
            v = int(os.path.getmtime(os.path.join(app.static_folder, name)))
        except OSError:
            v = 0
        return "/static/%s?v=%d" % (name, v)

    app.jinja_env.globals["asset"] = asset

    @app.context_processor
    def _identity():
        # Every page needs to know who the server will attribute a label to,
        # or the browser writes under one name and reads back under another.
        u = authmod.current_user() if app.config["REQUIRE_LOGIN"] else None
        return {"default_annotator": u["username"] if u
                                     else app.config["DEFAULT_ANNOTATOR"],
                "require_login": app.config["REQUIRE_LOGIN"]}

    def staff():
        """Whether this caller may see operational detail and run operations.

        With accounts off (the selftest's business-logic mode, never serving)
        there is nobody to check, so the answer is yes; with the gate on it is
        the owner or an administrator and nobody else.
        """
        return (not app.config["REQUIRE_LOGIN"]) or authmod.is_admin()

    def staff_only():
        """403 unless the caller is staff. Returns a response, or None."""
        if staff():
            return None
        return jsonify(ok=False, error="administrators only"), 403

    def who():
        """Whose work this is.

        With the gate on, that is the signed-in account and nothing else: a
        label's `annotator` is provenance, and letting the browser name itself
        would make it a claim rather than a fact. The free-text box only
        applies when the dashboard is running without accounts.
        """
        if app.config["REQUIRE_LOGIN"]:
            u = authmod.current_user()
            if u:
                return u["username"]
        a = request.args.get("annotator")
        if not a:
            # A JSON body is whatever was posted, and `[1, 2]` is truthy: the
            # `or {}` guards an absent body, not a body of the wrong shape, so
            # .get() raised straight out of here and became a 500 with a
            # traceback. Reachable from every write route that meters before it
            # validates -- /api/undo, /api/skip and /api/unskip among them.
            body = request.get_json(silent=True)
            a = body.get("annotator") if isinstance(body, dict) else None
        return a or app.config["DEFAULT_ANNOTATOR"]

    # os.path.exists on the four image drives is a spinning-disk stat(); doing
    # it per task per batch on every label was a large part of the review lag.
    # Source frames never vanish mid-session, so the answer is cacheable.
    _EXISTS = {}
    _EXISTS_TTL = 600.0

    def _exists(path):
        if not path:
            return False
        hit = _EXISTS.get(path)
        now = time.time()
        if hit is not None and now - hit[1] < _EXISTS_TTL:
            return hit[0]
        ok = os.path.exists(path)
        if len(_EXISTS) > 60000:
            _EXISTS.clear()
        _EXISTS[path] = (ok, now)
        return ok

    # Columns on a queue row that describe this machine rather than the queue.
    # source_path is the absolute path of the parquet the queue was loaded
    # from -- the project root, the data layout and every queue filename --
    # and it reached members through two routes that the earlier "paths stop
    # being public" pass missed, because `queues()` selects q.* and neither
    # caller named its columns. It is invisible on the page, which is exactly
    # why it survived: it only ever showed up in the JSON.
    OPERATIONAL_QUEUE_FIELDS = ("source_path", "file_mtime", "file_size")

    def public_queues(rows=None):
        """Queue rows as a reviewer may see them."""
        rows = store.queues() if rows is None else rows
        if staff():
            return rows
        out = []
        for r in rows:
            d = dict(r)
            for k in OPERATIONAL_QUEUE_FIELDS:
                d.pop(k, None)
            out.append(d)
        return out

    # Columns a reviewer never needs and that describe this picture's machine
    # rather than the picture. The browser reaches every image through /img/<view>/
    # <cand_id>; it has never read a path out of the payload.
    OPERATIONAL_FIELDS = ("frame_path", "crop_path")

    def task_payload(t, cheap=False, stat=True):
        if not t:
            return None
        d = {k: t[k] for k in t}
        if not staff():
            for k in OPERATIONAL_FIELDS:
                d.pop(k, None)
        d["advisory"] = {k: t.get(k) for k in ADVISORY_FIELDS}
        d["has_crop_file"] = _exists(t.get("crop_path")) if stat else None
        d["frame_exists"] = _exists(t.get("frame_path")) if stat else None
        d["urls"] = {
            "crop": "/img/crop/%s" % t["cand_id"],
            "context": "/img/context/%s" % t["cand_id"],
            "frame": "/img/frame/%s" % t["cand_id"],
            "frame_full": "/img/frame/%s?full=1" % t["cand_id"],
        }
        d["view_maxdim"] = rend.frame_maxdim(t)
        d["urls"]["thumb"] = "/img/crop/%s?w=%d" % (t["cand_id"], cfg.grid_thumb_px)
        b = [t.get("x1"), t.get("y1"), t.get("x2"), t.get("y2")]
        d["det_box"] = None if any(v is None for v in b) else [float(v) for v in b]
        d["context_pad_frac"] = cfg.context_pad_frac
        d["crop_pad_frac"] = CROP_PAD_FRAC
        w, h = t.get("width"), t.get("height")
        # probe_size reads the JPEG header only, and caches per path+mtime.
        # Worth it when the queue lacks the dimensions and either we are off the
        # hot path, or this is a frame_boxes task -- those are annotated in
        # SOURCE pixels, and a client that does not know the source size falls
        # back to the downscaled view, silently storing view-pixel boxes.
        needs_size = (not cheap) or t.get("task_type") == "frame_boxes"
        if not (w and h) and needs_size and _exists(t.get("frame_path")):
            w, h = probe_size(t["frame_path"])
        d["src_width"], d["src_height"] = w, h
        # explicit: no human label is ever suggested
        d["human_label"] = None
        return d

    # ---------------- pages ----------------
    @app.route("/")
    def index():
        return render_template("index.html", cfg=cfg, stats=store.stats(),
                               queues=public_queues(), version=__version__,
                               schema_version=SCHEMA_VERSION,
                               dogs_port=DOGS_DASHBOARD_PORT)

    @app.route("/review")
    def review():
        return render_template("review.html", cfg=cfg, vocab=LABEL_VOCAB,
                               queues=public_queues(), version=__version__)

    # /grid (grid triage) and /frames (frame boxes) were removed: neither
    # surface was used, and between them they had produced no annotations at
    # all -- every one of the labels on this dashboard came from crop review.
    #
    # Only the PAGES are gone. frame_boxes tasks stay in the database, the
    # contract still names the task type, and export still handles it, because
    # contract.py is a frozen interface shared with the candidate-mining track
    # and the 5,749 frame tasks are real rows somebody may want later.

    @app.route("/annotations")
    def annotations():
        return render_template("annotations.html", cfg=cfg, vocab=LABEL_VOCAB,
                               queues=public_queues(), version=__version__)

    @app.after_request
    def _no_store(resp):
        """Pictures may be cached; answers about the state of the review may not.

        Nothing set a cache policy on /api/*, so browsers applied their own
        heuristic and cached the JSON. A page could then be handed a stale
        payload -- and, measured here, a browser answered /api/analytics with
        `200` from cache while the server was **stopped**, which is precisely
        how a dashboard ends up showing figures that never arrive and a log
        that swears everything returned 200.
        """
        p = request.path
        if not (p.startswith("/static/") or p.startswith("/img/")):
            resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.route("/favicon.ico")
    def favicon():
        # there is no icon: answer the browser's automatic request rather than
        # writing a 404 into the log on every page load
        return ("", 204)

    # ---------------- api ----------------
    @app.route("/healthz")
    def healthz():
        """Reachable without a session, so it answers the one question a
        health check asks and nothing else.

        It used to return the absolute path of the annotation database and the
        port, to anybody on the internet. A liveness probe does not need the
        filesystem layout of the host, and an attacker choosing where to aim
        does."""
        ok = True
        try:
            store.schema_version()
        except Exception:
            ok = False
        if staff():
            return jsonify(ok=ok, app="catreview", version=__version__,
                           schema_version=store.schema_version(), port=cfg.port,
                           db=str(cfg.db_path))
        return jsonify(ok=ok), (200 if ok else 503)

    @app.route("/api/config")
    def api_config():
        """What the page needs to render, plus — for staff — where things live.

        cfg.as_dict() is the database path, the accounts database path, the
        export directory and the project root. A reviewer needs the label
        vocabulary and the thumbnail size; the layout of the server's disks is
        reconnaissance, and accounts_db names the file holding every password
        hash."""
        d = {"label_vocab": list(LABEL_VOCAB),
             "box_label_vocab": list(BOX_LABEL_VOCAB),
             "task_types": list(TASK_TYPES),
             "grid_thumb_px": cfg.grid_thumb_px,
             }
        # The build and schema numbers tell a reviewer nothing and tell a
        # scanner which advisories to try. Staff get them; the page does not
        # render them for anyone else.
        if staff():
            d["version"] = __version__
            d["schema_version"] = store.schema_version()
        # DEFAULT_ANNOTATOR is $USER on the server -- the operating-system
        # account the dashboard runs as. Nothing in the browser reads it (the
        # pages take the reviewer's name from the session, through the context
        # processor), and with accounts on it is never used for a write.
        if staff():
            d["annotator"] = app.config["DEFAULT_ANNOTATOR"]
        if staff():
            d.update(cfg.as_dict())
            d.update(image_roots=[str(x) for x in cfg.image_roots],
                     dogs_dashboard_port=DOGS_DASHBOARD_PORT)
        return jsonify(d)

    @app.route("/api/map")
    def api_map():
        """Where the candidates are, in bins.

        Aggregated, never one mark per candidate: 22,374 marks is a smear at
        world zoom, and the question the map answers is "where are we finding
        cats", not "which doorway was this one". No annotator name appears in
        the reply -- the counts are the corpus's, not a person's -- except when
        the caller asks for their own with mine=1.
        """
        bbox = None
        raw = request.args.get("bbox")
        if raw:
            parts = raw.split(",")
            if len(parts) == 4:
                bbox = parts
        layer = request.args.get("layer")
        if layer:
            # the detector's cats (catmap.py), not the candidates: a store's
            # own file, binned the same way. Nobody labelled these, so the
            # queue, label and "only mine" filters have nothing to narrow.
            res = cmmod.points(cfg, layer, request.args.get("bin", 1.0), bbox,
                               store.MAP_BINS)
            if res is None:
                abort(404)
            res["bins"] = list(store.MAP_BINS)
            res["label_vocab"] = list(LABEL_VOCAB)
            return jsonify(res)
        mine = request.args.get("mine") in ("1", "true")
        res = store.map_points(
            bin_deg=request.args.get("bin", 1.0),
            queue=request.args.get("queue"),
            annotator=who() if mine else None,
            label=request.args.get("label"),
            only_labelled=request.args.get("only_labelled") in ("1", "true"),
            bbox=bbox)
        # the filters that pick which candidates, not which measure: this
        # table carries cats / reviewed / candidates in its own columns, so
        # narrowing it by label would collapse all three into one number
        res["countries"] = store.map_countries(
            queue=request.args.get("queue"),
            annotator=who() if mine else None)
        res["coverage"] = store.coord_coverage()
        res["bins"] = list(store.MAP_BINS)
        res["label_vocab"] = list(LABEL_VOCAB)
        return jsonify(res)

    @app.route("/map")
    def map_page():
        return render_template("map.html", cfg=cfg, vocab=LABEL_VOCAB,
                               queues=public_queues(), version=__version__,
                               layers=cmmod.layers(cfg))

    @app.route("/api/filter_options")
    def api_filter_options():
        """Values the reviewer can narrow by, with how many candidates each
        still has waiting. The counts are the point: an option that would leave
        the page blank is better shown as empty than discovered by picking it."""
        return jsonify(store.filter_options(
            task_type=request.args.get("task_type", "crop_label"),
            queue=request.args.get("queue")))

    @app.route("/api/queues")
    def api_queues():
        return jsonify(queues=public_queues())

    @app.route("/api/stats")
    def api_stats():
        return jsonify(store.stats(request.args.get("queue")))

    @app.route("/api/analytics")
    def api_analytics():
        a = store.analytics(queue=request.args.get("queue"),
                            annotator=who(),
                            days=_int(request.args.get("days"), 30, lo=1, hi=365),
                            agreement_for=request.args.get("agreement_for", "all"))
        a["queues"] = public_queues(a.get("queues") or [])
        # by_annotator is the reviewer roster with a count and a last-active
        # time per person: who is working, how much, and when they last were.
        # That is staff reporting, and on a study with student annotators it
        # is also everyone's productivity visible to their peers. A reviewer
        # gets their own row and nobody else's.
        if not staff():
            me = who()
            a["by_annotator"] = [r for r in (a.get("by_annotator") or [])
                                 if r.get("annotator") == me]
        # the report names absolute directories, so reviewers get the count
        # (their pictures ARE broken and they should be told) without the paths
        bad = image_root_report()
        a["unreachable_image_roots"] = bad if staff() else []
        a["n_unreachable_tasks"] = sum(r["n_tasks"] for r in bad)
        return jsonify(a)

    def image_root_report():
        """Queues whose frames sit outside the configured image roots.

        Those tasks answer 403 on every picture, which on its own looks like a
        broken dashboard rather than a configuration that has not caught up
        with a new queue. Cheap: one grouped query over distinct directories.
        """
        out = []
        for r in store.frame_path_roots():
            if cfg.path_allowed(r["example"]):
                continue
            out.append({"queue_name": r["queue_name"], "prefix": r["prefix"],
                        "n_tasks": r["n"], "example": r["example"]})
        return out

    app.config["IMAGE_ROOT_REPORT"] = image_root_report

    @app.route("/api/image_roots")
    def api_image_roots():
        # a list of absolute directories on the server, and the queues whose
        # frames are not in them: an operator's diagnostic, not a reviewer's
        refusal = staff_only()
        if refusal:
            return refusal
        return jsonify(image_roots=[str(p) for p in cfg.image_roots],
                       unreachable=image_root_report(),
                       env_var="CATDASH_IMAGE_ROOTS")

    @app.route("/api/crop_window/<cand_id>")
    def api_crop_window(cand_id):
        """Where the context view sits in the source frame.

        The crop editor draws its handles on the context image and has to turn
        them back into source-frame pixels. It gets the arithmetic from here
        rather than repeating it, so the two can never drift apart.
        """
        t = _task_or_404(cand_id)
        pad = request.args.get("pad", type=float)
        if request.args.get("surface") == "frame":
            # editing against the whole image: the window IS the frame
            W, H = rend._src_size(t)
            win, src = (0, 0, int(W), int(H)), (int(W), int(H))
        else:
            win, src = rend.context_window(t, pad)
        # Same rule as existing_label on /api/task: a rectangle somebody else
        # drew is their judgement about the picture, and handing it over both
        # names their work and nudges the next reviewer toward it.
        label = store.get_label(cand_id)
        if label and not staff() and label.get("annotator") != who():
            label = None
        saved = None
        if label and label.get("crop_box"):
            try:
                saved = json.loads(label["crop_box"])
            except (TypeError, ValueError):
                saved = None
        b = [t.get("x1"), t.get("y1"), t.get("x2"), t.get("y2")]
        return jsonify(cand_id=cand_id, window=list(win), src=list(src),
                       det_box=None if any(v is None for v in b) else [float(v) for v in b],
                       saved_crop_box=saved,
                       pad_frac=float(cfg.context_pad_frac if pad is None else pad))

    @app.route("/api/reload", methods=["POST"])
    def api_reload():
        """Re-read the queue files. Staff only.

        load_into() prunes: task rows the queue file no longer contains are
        DELETEd, and a label whose task is gone drops out of every view that
        joins the two. Dropping a queue file in is an operator's act, and so
        is deciding the server should pick it up."""
        refusal = staff_only()
        if refusal:
            return refusal
        body = _body()
        rep = load_into(store, cfg.queue_dir, only=body.get("queue"))
        return jsonify(loaded=rep, queues=public_queues())

    def _counts(queue, task_type, annotator, source_pool=None, filters=None):
        """The counts a client draws its readout from.

        n_matching rides along whenever a filter is active, on every route that
        returns stats -- not just /api/next. Without it the panel's "1,904
        candidates match" froze at page load while the reviewer worked through
        them, and the progress readout went back to quoting the whole queue the
        moment the first label was saved.
        """
        st = dict(store.counts(queue, task_type, annotator))
        if filters:
            st["n_matching"] = store.match_count(
                queue=queue, task_type=task_type, annotator=annotator,
                source_pool=source_pool, filters=filters)
        return st

    def _batch(queue, task_type, source_pool, annotator, n, exclude=None,
               include_skipped=False, lease_head=True, lease_all=False,
               thumbs=False, filters=None):
        # grid triage shows neither has_crop_file nor frame_exists, and those
        # two fields are a stat() each on a spinning image drive -- 120 of them
        # for a sixty-tile page, none of which is displayed
        stat = not thumbs
        # Claiming takes the lease inside the same transaction as the select.
        # Two statements meant several reviewers asking at the same moment all
        # read the same unleased rows and were all handed them.
        ts = store.claim_tasks(annotator, lease=bool(lease_all or lease_head),
                               lease_n=None if lease_all else 1, queue=queue,
                               task_type=task_type, source_pool=source_pool,
                               limit=n, exclude=exclude,
                               include_skipped=include_skipped,
                               filters=filters)
        if ts:
            if thumbs:
                rend.prefetch(ts, crop_size=cfg.grid_thumb_px, context=False)
            else:
                rend.prefetch(ts[1:])
        return [task_payload(t, cheap=True, stat=stat) for t in ts]

    @app.route("/api/next")
    def api_next():
        n = _int(request.args.get("n"), 1, lo=1, hi=200)
        a = who()
        q = request.args.get("queue")
        ex = [c for c in (request.args.get("exclude") or "").split(",") if c]
        f = _filters()
        tasks = _batch(q, request.args.get("task_type"),
                       request.args.get("source_pool"), a, n, exclude=ex,
                       include_skipped=request.args.get("include_skipped") in ("1", "true"),
                       lease_all=request.args.get("lease_all") in ("1", "true"),
                       thumbs=request.args.get("thumbs") in ("1", "true"),
                       filters=f)
        # full stats only when asked: the five aggregates are the slow part
        # same scope as the counts every later request returns, or the review
        # page's denominator changes the moment the first label is written
        tt = request.args.get("task_type")
        st = (store.stats(q, tt) if request.args.get("full_stats") in ("1", "true")
              else store.counts(q, tt, a))
        # the denominator for the queue the reviewer is actually looking at:
        # "16,253 remaining" beside a filter that matches nine is a lie
        if f:
            st = dict(st)
            st["n_matching"] = store.match_count(
                queue=q, task_type=tt, annotator=a,
                source_pool=request.args.get("source_pool"), filters=f)
        return jsonify(tasks=tasks, stats=st, filters=f)


    @app.route("/api/task/<cand_id>")
    def api_task(cand_id):
        t = store.get_task(cand_id)
        if not t:
            abort(404)
        p = task_payload(t)
        # Another reviewer's verdict, and their name, handed over one cand_id
        # at a time. That is the same disclosure /api/labels?annotator=all was
        # closed for, and on a study where the paper reports inter-annotator
        # agreement, showing a reviewer what somebody else decided is also a
        # way to contaminate the measurement.
        existing = store.get_label(cand_id)
        if existing and not staff() and existing.get("annotator") != who():
            existing = {"cand_id": cand_id, "labelled_by_someone_else": True}
        p["existing_label"] = existing
        return jsonify(task=p)

    @app.route("/api/label", methods=["POST"])
    def api_label():
        b = request.get_json(force=True, silent=True)
        if not isinstance(b, dict):
            return jsonify(ok=False, error="a JSON object is required"), 400
        slow = _too_fast()
        if slow:
            return slow
        task = store.get_task(b.get("cand_id", ""))
        clash = _may_overwrite(b.get("cand_id", ""), who())
        if clash:
            return jsonify(ok=False, error=clash), 403
        try:
            label = b.get("label")
            if task and task["task_type"] == "frame_boxes":
                # Derived server-side so `label` can never disagree with the
                # boxes. Inside the guard: a box without a label used to raise
                # a KeyError out here, past the clean 400 that validate() would
                # have produced.
                if not isinstance(b.get("boxes") or [], list):
                    return jsonify(ok=False, error="boxes must be a list"), 400
                for box in (b.get("boxes") or []):
                    if not isinstance(box, dict) or "label" not in box:
                        return jsonify(ok=False,
                                       error="every box needs x1, y1, x2, y2 and label"), 400
                label = derive_frame_label(b.get("boxes") or [], label)
            rec = store.put_label(
                cand_id=b["cand_id"], label=label,
                annotator=who(),
                boxes=b.get("boxes"), duration_ms=b.get("duration_ms"),
                view_used=b.get("view_used"), note=b.get("note"),
                crop_box=b.get("crop_box"))
        except (ValueError, KeyError, OverflowError, TypeError) as e:
            return jsonify(ok=False, error=str(e)), 400
        # The client advances optimistically and holds its own buffer, so it
        # asks for a refill only when running low, and tells us what it already
        # holds so we never hand back a row it is currently showing.
        want = _int(b.get("refill"), 0, lo=0, hi=BATCH_MAX)
        ex = _id_list(b.get("exclude"), "exclude")
        nxt = _batch(b.get("queue"), b.get("task_type"), b.get("source_pool"),
                     rec["annotator"], want, exclude=ex,
                     filters=_filters(b)) if want > 0 else []
        return jsonify(ok=True, saved=rec, tasks=nxt,
                       stats=_counts(b.get("queue"), b.get("task_type"),
                                     rec["annotator"], b.get("source_pool"),
                                     _filters(b)))

    # ---------------- bulk review (grid triage) ----------------
    # Grid triage is a throughput tool for a pool of 16k candidates: a page of
    # crops, sweep-select, one keystroke for the lot. Two properties are not
    # negotiable and are enforced here rather than in the browser.
    #
    #  1. Every row still gets its own transaction and its own fsynced journal
    #     line. `put_label` is called once per item, exactly as a single
    #     decision is, so a 48-item sweep is 48 durable writes and a failure
    #     part-way through loses nothing that was already accepted.
    #  2. Every row is stamped `view_used='grid'` with the batch size in its
    #     note. A 48-at-once sweep is not the same evidence as a considered
    #     single-crop judgement, and the analysis has to be able to tell them
    #     apart. The grid page shows no automated evidence at all, so a sweep
    #     can never become the machine's verdict with a human rubber stamp.
    BATCH_MAX = 200

    @app.route("/api/label_batch", methods=["POST"])
    def api_label_batch():
        b = request.get_json(force=True, silent=True)
        if not isinstance(b, dict):
            return jsonify(ok=False, error="a JSON object is required"), 400
        items = b.get("items")
        if not isinstance(items, list) or not items:
            return jsonify(ok=False, error="items must be a non-empty list"), 400
        if len(items) > BATCH_MAX:
            return jsonify(ok=False, error="at most %d items per batch" % BATCH_MAX), 400
        if not all(isinstance(it, dict) for it in items):
            return jsonify(ok=False,
                           error="every item must be an object with cand_id and label"), 400
        slow = _too_fast(len(items))
        if slow:
            return slow
        a = who()
        note = b.get("note") or ("grid triage, batch of %d" % len(items))
        saved, failed = [], []
        for it in items:
            try:
                clash = _may_overwrite(it.get("cand_id", ""), a)
                if clash:
                    failed.append({"cand_id": it.get("cand_id"), "error": clash})
                    continue
                rec = store.put_label(
                    cand_id=it["cand_id"], label=it.get("label") or b.get("label"),
                    annotator=a, view_used=b.get("view_used") or "grid",
                    # deliberately no duration_ms: the time a sweep took is not
                    # the time any one of its candidates was considered for
                    duration_ms=None, note=note)
                saved.append({"cand_id": rec["cand_id"], "label": rec["label"]})
            except (ValueError, KeyError) as e:
                failed.append({"cand_id": it.get("cand_id"), "error": str(e)})
        want = _int(b.get("refill"), 0, lo=0, hi=BATCH_MAX)
        nxt = _batch(b.get("queue"), b.get("task_type"), b.get("source_pool"), a, want,
                     exclude=_id_list(b.get("exclude"), "exclude"), lease_all=True,
                     thumbs=True) if want > 0 else []
        return jsonify(ok=not failed, saved=saved, failed=failed, tasks=nxt,
                       stats=store.counts(b.get("queue"), b.get("task_type"), a))

    @app.route("/api/undo_batch", methods=["POST"])
    def api_undo_batch():
        """Withdraw exactly the rows a sweep wrote, by id.

        Not `undo_last` repeated: that walks back by timestamp and a bulk write
        shares one second with everything else in it, so it could take rows
        from a neighbouring batch. Each withdrawal is the audited delete path.
        """
        b = _body()
        ids = _id_list(b.get("cand_ids"))[:BATCH_MAX]
        slow = _too_fast(len(ids) or 1)
        if slow:
            return slow
        a = who()
        # same rule as a single withdrawal: a sweep may only take back its own
        refused = []
        keep = []
        for c in ids:
            prev = store.get_label(c)
            if prev is None:
                continue
            if (app.config["REQUIRE_LOGIN"] and not authmod.is_admin()
                    and prev.get("annotator") != a):
                refused.append(c)
            else:
                keep.append(c)
        if refused:
            # The ids are echoed back only to staff. To a member the list is an
            # oracle: post 200 candidate ids, read off exactly which ones carry
            # somebody else's label, and repeat -- a map of who has annotated
            # what, 200 at a time, from an endpoint that refuses the write.
            body = {"ok": False,
                    "error": "%d of those annotations were made by somebody "
                             "else" % len(refused)}
            if staff():
                body["refused"] = refused
            return jsonify(body), 403
        removed = [c for c in keep if store.delete_label(c, annotator=a) is not None]
        return jsonify(ok=True, removed=removed,
                       stats=store.counts(b.get("queue"), b.get("task_type"), a))

    @app.route("/api/skip", methods=["POST"])
    def api_skip():
        """Persist a deferral.

        Previously skip existed only in the browser: the item stayed unlabelled
        with the highest priority, so the next server round-trip returned it
        immediately and the reviewer saw the same picture again.
        """
        b = _body()
        cands = _id_list(b.get("cand_ids"))
        if not cands and isinstance(b.get("cand_id"), str) and b["cand_id"]:
            cands = [b["cand_id"]]
        if not cands:
            return jsonify(ok=False, error="cand_id or cand_ids required"), 400
        if len(cands) > BATCH_MAX:
            return jsonify(ok=False, error="at most %d deferrals at once" % BATCH_MAX), 400
        slow = _too_fast(len(cands))
        if slow:
            return slow
        a = who()
        for c in cands:
            store.skip(c, a)
        want = _int(b.get("refill"), 0, lo=0, hi=BATCH_MAX)
        ex = _id_list(b.get("exclude"), "exclude")
        nxt = _batch(b.get("queue"), b.get("task_type"), b.get("source_pool"),
                     a, want, exclude=ex,
                     lease_all=bool(b.get("lease_all")),
                     thumbs=bool(b.get("lease_all")),
                     filters=_filters(b)) if want > 0 else []
        return jsonify(ok=True, skipped=cands[0], skipped_ids=cands, tasks=nxt,
                       stats=_counts(b.get("queue"), b.get("task_type"), a,
                                     b.get("source_pool"), _filters(b)))

    @app.route("/api/release", methods=["POST"])
    def api_release():
        """Give back a page of leases -- sent when a grid page is closed."""
        b = _body()
        a = who()
        n = store.release_many(_id_list(b.get("cand_ids"))[:BATCH_MAX], a)
        return jsonify(ok=True, released=n)

    @app.route("/api/unskip", methods=["POST"])
    def api_unskip():
        b = _body()
        # metered like every other write: with no cand_id this deletes every
        # deferral the reviewer holds, which is the bulk path of the two
        slow = _too_fast()
        if slow:
            return slow
        a = who()
        store.unskip(a, b.get("cand_id"))
        return jsonify(ok=True, n_skipped=store.n_skipped(a))

    @app.route("/api/labels")
    def api_labels():
        # "mine" is the signed-in account; "all" is every reviewer's work and
        # so is a staff view. A student asking for it got the whole corpus:
        # every cand_id, every verdict, and the username beside each one --
        # which is also the list of ids to aim the write endpoints at.
        a = request.args.get("annotator")
        if a is None or (app.config["REQUIRE_LOGIN"] and a != "all"):
            a = who()
        if a == "all" and not staff():
            a = who()
        res = store.list_labels(annotator=a, label=request.args.get("label"),
                                queue=request.args.get("queue"),
                                task_type=request.args.get("task_type"),
                                limit=_int(request.args.get("limit"), 100, lo=1, hi=500),
                                offset=_int(request.args.get("offset"), 0, lo=0),
                                order=request.args.get("order", "recent"))
        for r in res["labels"]:
            # a corrected crop is shown as the reviewer corrected it, not as
            # the detector cut it
            cb = None
            if r.get("crop_box"):
                try:
                    cb = json.loads(r["crop_box"])
                except (TypeError, ValueError):
                    cb = None
            r["crop_box"] = cb
            q = ("?box=%d,%d,%d,%d" % (cb["x1"], cb["y1"], cb["x2"], cb["y2"])) if cb else ""
            r["urls"] = {"crop": "/img/crop/%s%s" % (r["cand_id"], q),
                         "context": "/img/context/%s" % r["cand_id"],
                         "frame": "/img/frame/%s" % r["cand_id"],
                         "frame_full": "/img/frame/%s?full=1" % r["cand_id"]}
        res["agreement"] = store.label_agreement(a)
        res["stats"] = store.stats(request.args.get("queue"))
        return jsonify(res)

    @app.route("/api/skips")
    def api_skips():
        """Candidates this reviewer set aside and has not come back to.

        Scoped like /api/labels: your own deferrals, unless you are staff and
        ask for everyone's. A deferral names a candidate somebody found hard,
        which is the same kind of disclosure as the label they did not write.
        """
        a = request.args.get("annotator")
        if a is None or (app.config["REQUIRE_LOGIN"] and a != "all"):
            a = who()
        if a == "all" and not staff():
            a = who()
        res = store.list_skips(
            annotator=None if a == "all" else a,
            queue=request.args.get("queue"),
            task_type=request.args.get("task_type"),
            limit=_int(request.args.get("limit"), 60, lo=1, hi=500),
            offset=_int(request.args.get("offset"), 0, lo=0))
        for r in res["skips"]:
            r["urls"] = {"crop": "/img/crop/%s" % r["cand_id"],
                         "context": "/img/context/%s" % r["cand_id"],
                         "frame": "/img/frame/%s" % r["cand_id"],
                         "frame_full": "/img/frame/%s?full=1" % r["cand_id"]}
        return jsonify(res)

    def _may_overwrite(cand_id, actor):
        """Whether `actor` may write over the label already on this candidate.

        put_label is an ON CONFLICT(cand_id) DO UPDATE: it replaced the label,
        the boxes AND the annotator, whoever had written them. Withdrawal was
        already guarded, so a reviewer could not delete somebody else's
        judgement -- but they could overwrite it, which destroys the same
        judgement and leaves their own name on the row.

        Normal review never reaches this: next_tasks only serves candidates
        with no label, and the lease stops two reviewers being handed the same
        one. It is reachable from the annotations page with "only mine"
        unticked, and by anyone posting cand_ids at the endpoint.

        Correcting your own stands. An administrator may still adjudicate.
        """
        prev = store.get_label(cand_id)
        if prev is None:
            return None
        if not app.config["REQUIRE_LOGIN"] or authmod.is_admin():
            return None
        if prev.get("annotator") == actor:
            return None
        return ("%s is already annotated by somebody else; ask an "
                "administrator to adjudicate rather than writing over it"
                % cand_id)

    def _may_withdraw(cand_id):
        """A label belongs to whoever made it.

        Withdrawal destroys somebody's judgement, and it was reachable by
        candidate id alone: any signed-in reviewer could delete any other
        reviewer's annotation just by naming it. Only its author, or an
        administrator, may take it back.
        """
        prev = store.get_label(cand_id)
        if prev is None:
            return None, (jsonify(ok=False, error="no label on %s" % cand_id), 404)
        if app.config["REQUIRE_LOGIN"] and not authmod.is_admin():
            if prev.get("annotator") != who():
                # Named the other reviewer, to anyone who could guess a
                # cand_id: a way to enumerate the roster one refusal at a time.
                return None, (jsonify(
                    ok=False,
                    error="that annotation was made by somebody else; only its "
                          "author or an administrator can withdraw it"), 403)
        return prev, None

    @app.route("/api/label/<cand_id>", methods=["DELETE"])
    def api_label_delete(cand_id):
        slow = _too_fast()
        if slow:
            return slow
        _, refusal = _may_withdraw(cand_id)
        if refusal:
            return refusal
        prev = store.delete_label(cand_id, annotator=who())
        if prev is None:
            return jsonify(ok=False, error="no label on %s" % cand_id), 404
        return jsonify(ok=True, removed=cand_id,
                       stats=store.counts(request.args.get("queue"), None, who()))

    @app.route("/api/undo", methods=["POST"])
    def api_undo():
        slow = _too_fast()
        if slow:
            return slow
        b = _body()
        a = who()
        # scoped to the page the reviewer is on: `z` in crop review must not
        # reach back to a frame annotation made earlier in the session
        cand = store.undo_last(a, queue=b.get("queue"), task_type=b.get("task_type"))
        if not cand:
            return jsonify(ok=False, error="nothing to undo"), 404
        return jsonify(ok=True, cand_id=cand["cand_id"], saved_label=cand["label"],
                       task=task_payload(store.get_task(cand["cand_id"])),
                       stats=store.counts(b.get("queue"), b.get("task_type"), a))

    @app.route("/api/export", methods=["POST"])
    def api_export():
        """Write the release artefacts. Staff only.

        It is the whole study in one call: every human label to parquet, a
        YOLO layout, and a crop layout that symlinks — or with copy_images,
        copies — every labelled image. A reviewer had no reason to run it and
        several ways to abuse it, from filling the disk to producing a dump of
        the corpus in a directory they could then ask the server to serve."""
        refusal = staff_only()
        if refusal:
            return refusal
        b = _body()
        if not isinstance(b, dict):
            return jsonify(ok=False, error="a JSON object is required"), 400
        try:
            val_frac = float(b.get("val_frac", 0.2))
        except (TypeError, ValueError):
            return jsonify(ok=False, error="val_frac must be a number between 0 and 1"), 400
        if not (0.0 <= val_frac <= 1.0):
            return jsonify(ok=False, error="val_frac must be between 0 and 1"), 400
        date = b.get("date")
        if date is not None and not (isinstance(date, str) and date.isdigit() and len(date) == 8):
            return jsonify(ok=False, error="date must be YYYYMMDD"), 400
        rep = export_all(store, cfg, date=date, val_frac=val_frac,
                         queue=b.get("queue"), copy_images=bool(b.get("copy_images")))
        return jsonify(rep)


    # ---------------- datasets ----------------
    #
    # An operations surface. It reports what is on disk OUTSIDE the annotation
    # database and starts work that costs a disk for minutes, so everything
    # here is staff-only -- the page as well as the routes. A reviewer has no
    # use for it and several ways to be hurt by it, and `models/` and
    # `data/jobs/` are in cfg.denied_roots precisely so that no general
    # picture route can reach what it describes.

    def staff_page():
        """The page equivalent of staff_only(): 403 rather than a JSON body."""
        if not staff():
            abort(403)

    def _job_row(rec):
        """A job as the browser may see it.

        Deliberately narrower than job.json: never the environment, never the
        working directory, and `argv` only for staff -- which is everyone who
        can reach these routes, but the rule is written where it is enforced
        rather than assumed from the gate above.
        """
        if not rec:
            return None
        row = {k: rec.get(k) for k in
               ("id", "lane", "state", "who", "started_at", "ended_at",
                "exit_code", "detached", "note")}
        row["running"] = rec.get("state") == "running"
        row["meta"] = rec.get("meta") or {}
        row["progress"] = jobstore.progress(rec) if row["running"] else None
        row["argv"] = rec.get("argv")
        return row

    def _lanes():
        """Who holds each lane, and whether work started now would survive a
        restart of this service. The second is not decoration: it is the
        difference between `systemctl restart` being safe and costing an hour
        of GPU time, and an operator cannot know it from anywhere else."""
        return {"holders": {ln: _job_row(jobstore.lane_holder(ln))
                            for ln in jobsmod.LANES},
                "detaches": jobsmod.can_detach()}

    @app.route("/datasets")
    def datasets_page():
        staff_page()
        return render_template("datasets.html", cfg=cfg, version=__version__,
                               queues=public_queues())

    @app.route("/api/datasets")
    def api_datasets():
        refusal = staff_only()
        if refusal:
            return refusal
        try:
            val_frac = float(request.args.get("val_frac", 0.2))
        except (TypeError, ValueError):
            val_frac = 0.2
        val_frac = max(0.0, min(1.0, val_frac))
        queue = request.args.get("queue")
        return jsonify(
            exports=dsmod.list_exports(cfg),
            preview=dsmod.preview(store, cfg, val_frac=val_frac, queue=queue),
            jobs=[_job_row(j) for j in jobstore.listing(limit=12, lane="export")],
            lanes=_lanes(),
            export_dir=str(cfg.export_dir),
            sets=dsmod.model_sets(cfg),
        )

    @app.route("/api/datasets/build", methods=["POST"])
    def api_datasets_build():
        """Start an export as a detached job.

        NOT the synchronous /api/export, which is kept for the CLI and for the
        overview button: a real export is ~15,400 symlinks and ~100 crop
        re-cuts off four drives, and this site is served through a tunnel whose
        origin timeout cuts the request off long before that finishes -- the
        browser gets an error for work that is still running and still writing.
        """
        refusal = staff_only()
        if refusal:
            return refusal
        # Shape first, then the meter: _too_fast calls who(), which reads the
        # body, so a malformed one must be refused before anything touches it.
        b = _body()
        if not isinstance(b, dict):
            return jsonify(ok=False, error="a JSON object is required"), 400
        slow = _too_fast(5)
        if slow:
            return slow
        try:
            val_frac = float(b.get("val_frac", 0.2))
        except (TypeError, ValueError):
            return jsonify(ok=False, error="val_frac must be a number between 0 and 1"), 400
        if not (0.0 <= val_frac <= 1.0):
            return jsonify(ok=False, error="val_frac must be between 0 and 1"), 400
        queue = b.get("queue")
        if queue is not None and not isinstance(queue, str):
            return jsonify(ok=False, error="queue must be a name"), 400
        if queue and queue != "all" and queue not in {q["queue_name"] for q in public_queues()}:
            return jsonify(ok=False, error="no such queue"), 400

        # argv is assembled here from values this process chose or clamped --
        # never a string the browser sent. The job runner quotes each element
        # separately, so even if one slipped through it is an argument.
        argv = [sys.executable, os.path.join(dashboard_dir, "run_dashboard.py"),
                "--root", str(cfg.root), "export", "--val-frac", "%g" % val_frac]
        if queue and queue != "all":
            argv += ["--queue", queue]
        if b.get("copy_images"):
            argv += ["--copy-images"]
        try:
            res = jobstore.submit("export", argv, who=who(),
                                  meta={"kind": "export", "val_frac": val_frac,
                                        "queue": queue or "all"},
                                  cwd=cfg.root)
        except jobsmod.JobError as exc:
            return jsonify(ok=False, error=str(exc)), 400
        if not res["ok"]:
            return jsonify(ok=False, error=res["error"],
                           holder=_job_row(res.get("holder"))), 409
        return jsonify(ok=True, job=_job_row(res["job"]))

    @app.route("/sweep")
    def sweep_page():
        staff_page()
        return render_template("sweep.html", cfg=cfg, version=__version__,
                               cmds=swmod.page_commands(cfg))

    @app.route("/api/sweep/overview")
    def api_sweep_overview():
        """The cat detector sweep: its plan, its live status.json, the cat
        counts at the detector's count threshold, and the cat gate stage.
        Read-only; nothing here starts or stops a sweep."""
        refusal = staff_only()
        if refusal:
            return refusal
        return jsonify(swmod.overview(cfg, request.args.get("store")))

    @app.route("/api/sweep/recent")
    def api_sweep_recent():
        refusal = staff_only()
        if refusal:
            return refusal
        return jsonify(swmod.recent(cfg, request.args.get("store")))

    @app.route("/api/sweep/crop")
    def api_sweep_crop():
        """One detection from the live strip, by the key /api/sweep/recent
        issued. The frame path is the server's own (the worklist's drive
        root), and it still has to pass path_allowed."""
        refusal = staff_only()
        if refusal:
            return refusal
        t = swmod.crop_task(request.args.get("key", ""))
        if t is None:
            return jsonify(ok=False, error="no such detection"), 404
        if not cfg.path_allowed(t["frame_path"]):
            return jsonify(ok=False, error="frame outside the image roots"), 403
        try:
            if request.args.get("view") == "context":
                return _serve(rend.context(t, maxdim=_int(request.args.get("w"), 1400,
                                                          lo=16, hi=IMG_MAXDIM)), max_age=3600)
            return _serve(rend.crop(t, _int(request.args.get("w"), 320, lo=16, hi=1600)),
                          max_age=3600)
        except FileNotFoundError:
            return jsonify(ok=False, error="source image not on disk"), 404

    @app.route("/sweep/sample")
    def sweep_sample_page():
        staff_page()
        return render_template("sweep_sample.html", cfg=cfg, version=__version__,
                               sources=ssmod.sources(cfg), kinds=ssmod.KINDS,
                               sorts=ssmod.SORTS, sizes=ssmod.SIZES)

    @app.route("/api/sweep/sample")
    def api_sweep_sample():
        """A random sample of one store's boxes, filtered by which model's
        results (the detector's boxes, the gate's verdicts), by either score
        and by country. Read-only."""
        refusal = staff_only()
        if refusal:
            return refusal
        a = request.args
        res = ssmod.sample(cfg, a.get("store"), kind=a.get("kind"),
                           det_lo=a.get("det_lo"), det_hi=a.get("det_hi"),
                           gate_lo=a.get("gate_lo"), gate_hi=a.get("gate_hi"),
                           country=a.get("country"), sort=a.get("sort"),
                           n=a.get("n"), seed=a.get("seed"))
        if res is None:
            return jsonify(ok=False, error="no such sweep store"), 404
        return jsonify(res)

    @app.route("/api/sweep/sample/crop")
    def api_sweep_sample_crop():
        """One box of a sample, by store and row of the store's index. The
        frame path is looked up on the server and still has to pass
        path_allowed."""
        refusal = staff_only()
        if refusal:
            return refusal
        t, why = ssmod.crop_task(cfg, request.args.get("store", ""), request.args.get("row"),
                                 request.args.get("v", ""))
        if t is None:
            if why == "stale":
                return jsonify(ok=False, error="the index was rebuilt: draw a new sample"), 410
            return jsonify(ok=False, error="no such box"), 404
        if not cfg.path_allowed(t["frame_path"]):
            return jsonify(ok=False, error="frame outside the image roots"), 403
        try:
            if request.args.get("view") == "context":
                return _serve(rend.context(t, maxdim=_int(request.args.get("w"), 1400,
                                                          lo=16, hi=IMG_MAXDIM)), max_age=3600)
            return _serve(rend.crop(t, _int(request.args.get("w"), 320, lo=16, hi=1600)),
                          max_age=3600)
        except FileNotFoundError:
            return jsonify(ok=False, error="source image not on disk"), 404

    # ---------------- models ----------------
    #
    # The models each sweep ran with: their files, and a demo of each. Staff
    # only, all of it -- a download hands out weights and a demo starts a
    # process that loads one.
    demos = shmod.Demos(cfg)

    @app.route("/models")
    def models_page():
        staff_page()
        rows = shmod.gens(cfg)
        want = request.args.get("gen")
        return render_template("models.html", cfg=cfg, version=__version__, gens=rows,
                               gen=want if any(g["key"] == want for g in rows)
                               else (rows[0]["key"] if rows else None),
                               upload_mb=shmod.UPLOAD_MAX // 2 ** 20)

    @app.route("/api/models")
    def api_models():
        refusal = staff_only()
        if refusal:
            return refusal
        return jsonify(gens=shmod.gens(cfg))

    @app.route("/api/models/download")
    def api_models_download():
        """A generation's detector weights as they are, or its gate as a tar
        of the trained part. Asked for by generation and slot, never by path."""
        refusal = staff_only()
        if refusal:
            return refusal
        key, slot = request.args.get("gen", ""), request.args.get("slot", "")
        if slot == "detector":
            got = shmod.detector_file(cfg, key)
            if got is None:
                return jsonify(ok=False, error="no such model file"), 404
            r = send_file(str(got[0]), mimetype="application/octet-stream",
                          as_attachment=True, download_name=got[1], conditional=True)
        elif slot == "gate":
            got = shmod.gate_tar(cfg, key)
            if got is None:
                return jsonify(ok=False, error="no such model file"), 404
            r = Response(got[0], mimetype="application/x-tar")
            r.headers["Content-Length"] = str(got[1])
            r.headers["Content-Disposition"] = 'attachment; filename="%s"' % got[2]
        else:
            return jsonify(ok=False, error="no such model"), 404
        r.headers["Cache-Control"] = "private, no-store"
        return r

    @app.route("/api/models/demo", methods=["POST"])
    def api_models_demo_start():
        """Start a demo of one model on one uploaded picture. Answers at once
        with the run's id; the page asks /api/models/demo?id= for the rest."""
        refusal = staff_only()
        if refusal:
            return refusal
        # a photograph is larger than any other body this app accepts
        request.max_content_length = shmod.UPLOAD_MAX + 1024 * 1024
        try:
            f = request.files.get("image")
            data = f.read(shmod.UPLOAD_MAX + 1) if f else b""
        except RequestEntityTooLarge:
            return jsonify(ok=False, error="the picture is larger than %d MB"
                                           % (shmod.UPLOAD_MAX // 2 ** 20)), 413
        rid, why = demos.start(request.form.get("gen", ""), request.form.get("slot", ""), data)
        if why:
            return jsonify(ok=False, error=why[1]), why[0]
        return jsonify(ok=True, id=rid)

    @app.route("/api/models/demo")
    def api_models_demo():
        refusal = staff_only()
        if refusal:
            return refusal
        v = demos.view(request.args.get("id", ""))
        if v is None:
            return jsonify(ok=False, error="no such demo run (they are kept a short while)"), 404
        return jsonify(v)

    @app.route("/api/models/demo/img")
    def api_models_demo_img():
        """A picture a demo run made: the frame's preview, or the crop the
        gate saw of one box. Held in memory with the run, never a file."""
        refusal = staff_only()
        if refusal:
            return refusal
        data = demos.image(request.args.get("id", ""), request.args.get("name", ""))
        if data is None:
            return jsonify(ok=False, error="no such picture"), 404
        r = Response(data, mimetype="image/jpeg")
        r.headers["Cache-Control"] = "private, max-age=600"
        return r

    # ---------------- jobs ----------------

    @app.route("/api/jobs/log")
    def api_jobs_log():
        refusal = staff_only()
        if refusal:
            return refusal
        try:
            tail = jobstore.log_tail(request.args.get("job", ""))
        except jobsmod.JobError as exc:
            return jsonify(ok=False, error=str(exc)), 400
        job = jobstore.get(request.args.get("job", ""))
        return jsonify(ok=True, log=tail["text"], size=tail["size"],
                       job=_job_row(job))

    @app.route("/api/jobs/cancel", methods=["POST"])
    def api_jobs_cancel():
        refusal = staff_only()
        if refusal:
            return refusal
        slow = _too_fast(2)
        if slow:
            return slow
        b = _body()
        try:
            res = jobstore.cancel((b or {}).get("job", ""))
        except jobsmod.JobError as exc:
            return jsonify(ok=False, error=str(exc)), 400
        if not res["ok"]:
            return jsonify(ok=False, error=res["error"]), 409
        return jsonify(ok=True, job=_job_row(res["job"]))

    @app.route("/api/jobs/forget", methods=["POST"])
    def api_jobs_forget():
        refusal = staff_only()
        if refusal:
            return refusal
        slow = _too_fast(2)
        if slow:
            return slow
        b = _body()
        try:
            jobstore.forget((b or {}).get("job", ""))
        except jobsmod.JobError as exc:
            return jsonify(ok=False, error=str(exc)), 400
        return jsonify(ok=True)

    # ---------------- images ----------------
    # The largest dimension any view may be asked for. Panoramas are
    # 11000x5500 and ?full=1 still serves the file itself; this bounds the
    # RENDERED views, whose every distinct size is a new permanent cache entry.
    IMG_MAXDIM = 4096

    def _serve(path, max_age=86400):
        r = send_file(str(path), mimetype="image/jpeg", conditional=True)
        r.headers["Cache-Control"] = "private, max-age=%d" % max_age
        return r

    def _task_or_404(cand_id):
        t = store.get_task(cand_id)
        if not t:
            abort(404)
        if not cfg.path_allowed(t["frame_path"]):
            abort(403, "frame_path outside configured image roots")
        # The crop view serves the pre-cut crop_path file directly when it
        # exists (imaging.Renderer.crop), and only frame_path was ever checked
        # against the roots. A queue file naming a crop_path anywhere on disk
        # got that file served as a JPEG.
        cp = t.get("crop_path")
        if cp and not cfg.path_allowed(cp):
            abort(403, "crop_path outside configured image roots")
        return t

    def _query_box(t):
        """?box=x1,y1,x2,y2 -- a reviewer-corrected crop, validated as a label
        would be, so a hand-typed URL cannot read outside the frame."""
        raw = request.args.get("box")
        if not raw:
            return None
        parts = raw.split(",")
        if len(parts) != 4:
            abort(400, "box must be x1,y1,x2,y2 in source-frame pixels")
        try:
            cb = store.validate_crop_box([float(v) for v in parts], t)
        except (ValueError, OverflowError) as e:
            abort(400, str(e))
        return [cb["x1"], cb["y1"], cb["x2"], cb["y2"]]

    @app.route("/img/crop/<cand_id>")
    def img_crop(cand_id):
        t = _task_or_404(cand_id)
        try:
            # /img/context and /img/frame already parse ?w= as an int; this one
            # passed the raw string through to int() inside the renderer
            return _serve(rend.crop(t, _int(request.args.get("w"), cfg.crop_view_px,
                                            lo=16, hi=8192),
                                    box=_query_box(t)))
        except FileNotFoundError:
            abort(404, "source image not on disk")

    def _pad(default=None):
        """?pad= is a float that reaches the renderer and the cache key.

        Unbounded it is an unbounded set of distinct renders of the same
        picture: each one decodes the frame, writes a JPEG into the cache and
        never expires. A few thousand requests with a different pad each time
        is a disk-fill and a CPU burn from one signed-in reviewer."""
        v = request.args.get("pad", type=float)
        if v is None:
            return default
        if v != v or v in (float("inf"), float("-inf")):   # NaN, ±inf
            return default
        return max(0.0, min(20.0, v))

    @app.route("/img/context/<cand_id>")
    def img_context(cand_id):
        t = _task_or_404(cand_id)
        draw = request.args.get("box", "1") not in ("0", "false", "no")
        try:
            return _serve(rend.context(t, pad_frac=_pad(),
                                       maxdim=_int(request.args.get("w"), 1400,
                                                   lo=16, hi=IMG_MAXDIM),
                                       draw_box=draw))
        except FileNotFoundError:
            abort(404, "source image not on disk")

    @app.route("/img/frame/<cand_id>")
    def img_frame(cand_id):
        t = _task_or_404(cand_id)
        # Full resolution ONLY on explicit demand: panos run to 11000x5500.
        if request.args.get("full") in ("1", "true", "yes"):
            if not os.path.exists(t["frame_path"]):
                abort(404, "source image not on disk")
            return _serve(t["frame_path"])
        draw = request.args.get("box", "1") not in ("0", "false", "no")
        w = request.args.get("w", type=int)
        try:
            return _serve(rend.frame(t, draw_box=draw,
                                     maxdim=None if w is None
                                     else max(16, min(IMG_MAXDIM, w))))
        except FileNotFoundError:
            abort(404, "source image not on disk")

    @app.errorhandler(500)
    def _err(e):  # pragma: no cover
        """str(e) on an unhandled exception is whatever the exception said --
        an sqlite message with a path in it, a KeyError naming an internal
        column, a PIL error naming a file. It goes to the log, not the wire."""
        app.logger.exception("unhandled error on %s %s", request.method, request.path)
        if staff():
            return jsonify(ok=False, error=str(e)), 500
        return jsonify(ok=False,
                       error="Something went wrong on the server. It has been "
                             "logged."), 500

    if accounts is not None:
        authmod.install(app, cfg, accounts, labels=store)

    return app
