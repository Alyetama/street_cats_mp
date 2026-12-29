"""Durable SQLite persistence for human review labels.

Durability policy (an hour of lost human annotation is the worst failure
mode in this project):
  * WAL journal + ``synchronous=FULL`` -> every COMMIT is fsynced.
  * One transaction per label; nothing is batched in memory.
  * Every accepted write is *also* appended to an fsynced JSONL journal
    (``label_journal.jsonl``) so labels survive even a corrupted DB file.
    ``recover-journal`` replays it.

Human labels live in ``labels``; automated evidence lives in ``tasks``
(copied verbatim from the queue parquet). They are never merged.
"""
import json
import math
import os
import sqlite3
import threading
import time
from datetime import datetime, timezone

from .config import as_db_path
from .contract import LABEL_VOCAB, BOX_LABEL_VOCAB
from . import SCHEMA_VERSION

# Smallest crop rectangle a reviewer may draw, in source-frame pixels. Below
# this the correction is almost certainly a stray click, not an intent.
MIN_CROP_SIDE_PX = 4

TASK_FIELDS = (
    "cand_id", "queue_name", "task_type", "image_id", "det_idx", "crop_path",
    "frame_path", "x1", "y1", "x2", "y2", "box_px", "siglip_cat", "siglip_top1",
    "siglip_top1_p", "llm_verdict", "llm_conf", "priority", "source_pool",
    "stratum", "seq", "cell", "iso3", "cam_grp", "camera_type", "ts",
    "is_pano", "width", "height", "rank_in_queue",
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS queues (
    queue_name  TEXT PRIMARY KEY,
    source_path TEXT,
    n_items     INTEGER,
    loaded_at   TEXT,
    file_mtime  REAL,
    file_size   INTEGER
);

-- One row per review task. All columns except queue_name/rank_in_queue come
-- straight from the queue parquet, including the ADVISORY automated evidence
-- (siglip_*, llm_*). Nothing here is ever a human label.
CREATE TABLE IF NOT EXISTS tasks (
    cand_id       TEXT PRIMARY KEY,
    queue_name    TEXT NOT NULL,
    task_type     TEXT NOT NULL,
    image_id      TEXT NOT NULL,
    det_idx       INTEGER NOT NULL DEFAULT -1,
    crop_path     TEXT,
    frame_path    TEXT NOT NULL,
    x1 REAL, y1 REAL, x2 REAL, y2 REAL,
    box_px        REAL,
    siglip_cat    REAL,
    siglip_top1   TEXT,
    siglip_top1_p REAL,
    llm_verdict   TEXT,
    llm_conf      REAL,
    priority      REAL,
    source_pool   TEXT,
    stratum       TEXT,
    seq           TEXT NOT NULL,
    cell          TEXT,
    iso3          TEXT,
    cam_grp       TEXT,
    camera_type   TEXT,
    ts            TEXT,
    is_pano       INTEGER,
    width         INTEGER,
    height        INTEGER,
    rank_in_queue INTEGER,
    -- Where the picture was taken. NOT part of the queue contract: the queue
    -- parquet is a work list and carries no coordinates, so the loader leaves
    -- these NULL and `backfill-coords` fills them from the Mapillary metadata.
    -- Here as well as in MIGRATIONS because a database created fresh is built
    -- from this schema and never migrates.
    lon           REAL,
    lat           REAL
);
CREATE INDEX IF NOT EXISTS ix_tasks_queue_prio ON tasks(queue_name, priority DESC);
CREATE INDEX IF NOT EXISTS ix_tasks_seq        ON tasks(seq);
CREATE INDEX IF NOT EXISTS ix_tasks_type       ON tasks(task_type);

-- Current human verdict, one row per candidate. label_source is always
-- 'human' here; automated verdicts never enter this table.
--
-- crop_box (schema 1.1) is the reviewer-corrected crop rectangle for a
-- crop_label task: JSON {x1,y1,x2,y2} in SOURCE-FRAME pixels, the same
-- coordinate space as frame_boxes. NULL means the reviewer accepted the
-- detector's box, which is the overwhelmingly common case. It is a human
-- annotation and is never derived from the automated evidence.
CREATE TABLE IF NOT EXISTS labels (
    cand_id      TEXT PRIMARY KEY,
    queue_name   TEXT,
    task_type    TEXT,
    image_id     TEXT NOT NULL,
    det_idx      INTEGER NOT NULL DEFAULT -1,
    seq          TEXT NOT NULL,
    label        TEXT NOT NULL,
    boxes        TEXT,
    annotator    TEXT NOT NULL,
    labeled_at   TEXT NOT NULL,
    label_source TEXT NOT NULL DEFAULT 'human',
    duration_ms  INTEGER,
    view_used    TEXT,
    note         TEXT,
    crop_box     TEXT
);
CREATE INDEX IF NOT EXISTS ix_labels_seq   ON labels(seq);
CREATE INDEX IF NOT EXISTS ix_labels_label ON labels(label);
CREATE INDEX IF NOT EXISTS ix_labels_at    ON labels(labeled_at DESC);

-- Deferred candidates. A skip used to be client-side only, which meant the
-- skipped item stayed unlabelled at the top of the priority order and came
-- straight back on the next server round-trip -- the reviewer saw the same
-- picture again. Persisting the skip is what actually defers it.
CREATE TABLE IF NOT EXISTS skips (
    cand_id    TEXT NOT NULL,
    annotator  TEXT NOT NULL,
    skipped_at REAL NOT NULL,
    PRIMARY KEY (cand_id, annotator)
);
CREATE INDEX IF NOT EXISTS ix_skips_annotator ON skips(annotator);

-- Append-only audit trail: every submit and every correction.
CREATE TABLE IF NOT EXISTS label_events (
    event_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    cand_id      TEXT NOT NULL,
    action       TEXT NOT NULL,
    label        TEXT,
    boxes        TEXT,
    annotator    TEXT,
    labeled_at   TEXT,
    label_source TEXT DEFAULT 'human',
    duration_ms  INTEGER,
    view_used    TEXT,
    crop_box     TEXT
);
CREATE INDEX IF NOT EXISTS ix_events_cand ON label_events(cand_id);

-- Soft lease so two reviewers on the same queue do not collide.
CREATE TABLE IF NOT EXISTS leases (
    cand_id   TEXT PRIMARY KEY,
    annotator TEXT NOT NULL,
    leased_at REAL NOT NULL
);
"""

LEASE_TTL_S = 240.0

# In-place upgrades, applied in order from whatever version the file records.
# Every statement must be additive and safe to re-run: a labels.sqlite with
# real annotation in it is upgraded where it stands, never rebuilt.
MIGRATIONS = {
    "1.0": ("1.1", [("labels", "crop_box", "ALTER TABLE labels ADD COLUMN crop_box TEXT"),
                    ("label_events", "crop_box",
                     "ALTER TABLE label_events ADD COLUMN crop_box TEXT")]),
    # 1.2 adds where the picture was taken. NOT part of the queue contract:
    # queue_<name>.parquet carries no coordinates, so the loader cannot fill
    # these and `backfill-coords` does it from the Mapillary metadata instead.
    # Nullable throughout, and every consumer treats NULL as "not known yet".
    "1.1": ("1.2", [("tasks", "lon", "ALTER TABLE tasks ADD COLUMN lon REAL"),
                    ("tasks", "lat", "ALTER TABLE tasks ADD COLUMN lat REAL"),
                    # the guard is "is this COLUMN already there", so an index
                    # has to name something that can never be a column or it
                    # would be skipped the moment lon exists. IF NOT EXISTS
                    # makes re-running it harmless.
                    ("tasks", "@index_lonlat",
                     "CREATE INDEX IF NOT EXISTS tasks_lonlat ON tasks(lon, lat)")]),
}


def utcnow():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


# The annotation database and its journal are the study's data: every
# candidate, every human verdict, and the name of the reviewer who made it.
# This box's umask is 002, so a file created here is group-writable and
# world-readable by default, on a machine whose directories get rsynced.
# 0640 keeps the lab group's read access and takes away everyone else's; the
# accounts database is stricter still (0600, in accounts.py) because a file of
# password hashes has no legitimate second reader.
DATA_MODE = 0o640
DATA_DIR_MODE = 0o750


def _secure_data(path):
    """0640 on a data file and every sibling sqlite may have recreated.

    sqlite drops -wal and -shm on last close and makes them again on the next
    write, so their mode is not something set once.
    """
    for suffix in ("", "-wal", "-shm"):
        p = str(path) + suffix
        try:
            if os.path.exists(p):
                os.chmod(p, DATA_MODE)
        except OSError:
            pass


class LabelStore:
    def __init__(self, db_path, journal_path=None):
        self.db_path = as_db_path(db_path, "LabelStore db_path")
        self.journal_path = (as_db_path(journal_path, "LabelStore journal_path")
                             if journal_path else None)
        self._local = threading.local()
        self._wlock = threading.Lock()
        d = os.path.dirname(self.db_path) or "."
        os.makedirs(d, exist_ok=True)
        try:
            os.chmod(d, DATA_DIR_MODE)
        except OSError:
            pass
        self._init_schema()
        _secure_data(self.db_path)
        if self.journal_path:
            _secure_data(self.journal_path)

    # -- connection -----------------------------------------------------
    def conn(self):
        c = getattr(self._local, "conn", None)
        if c is None:
            c = sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None)
            c.row_factory = sqlite3.Row
            # busy_timeout FIRST: converting a database that is still in
            # rollback-journal mode to WAL takes an exclusive lock, and with the
            # default timeout of 0 a second process opening the same file at the
            # same moment fails immediately instead of waiting. That is reachable
            # whenever a backup is restored and the CLI races the server.
            c.execute("PRAGMA busy_timeout=30000")
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA synchronous=FULL")   # fsync on every commit
            c.execute("PRAGMA foreign_keys=ON")
            self._local.conn = c
        _secure_data(self.db_path)
        return c

    def close_local(self):
        """Close this thread's connection, if it has one.

        ``conn()`` caches a SQLite connection per thread, and the dev server
        runs a thread per request, so without this every request left two file
        descriptors behind (the database and its WAL) that idle never
        reclaimed. Measured on the live server: 197 open descriptors at rest,
        437 after 120 requests, no recovery. Flask calls this on teardown, so
        a request-scoped thread hands its connection back when it finishes.
        Long-lived threads that never enter a request context (the prefetch
        pool) keep theirs, which is the point of caching them.
        """
        c = getattr(self._local, "conn", None)
        if c is None:
            return False
        try:
            c.close()
        except sqlite3.Error:
            pass
        self._local.conn = None
        return True

    def _init_schema(self):
        c = self.conn()
        c.executescript(SCHEMA_SQL)
        cur = c.execute("SELECT value FROM schema_meta WHERE key='schema_version'")
        row = cur.fetchone()
        if row is None:
            c.execute("INSERT INTO schema_meta(key,value) VALUES(?,?)",
                      ("schema_version", SCHEMA_VERSION))
            c.execute("INSERT OR REPLACE INTO schema_meta(key,value) VALUES(?,?)",
                      ("created_at", utcnow()))
            c.execute("INSERT OR REPLACE INTO schema_meta(key,value) VALUES(?,?)",
                      ("app", "catreview"))
        elif row["value"] != SCHEMA_VERSION:
            self._migrate(row["value"])
        # After the migration, never inside SCHEMA_SQL. That script runs first,
        # and on an existing database CREATE TABLE IF NOT EXISTS is a no-op --
        # so an index over a column a migration is about to add would be asked
        # for before the column exists and would fail the open. Indexes that
        # depend on a migrated column belong here, where both paths have
        # finished: a fresh file got the column from the schema, an old one
        # from the migration.
        self._ensure_late_indexes()

    def _ensure_late_indexes(self):
        c = self.conn()
        for sql in ("CREATE INDEX IF NOT EXISTS tasks_lonlat ON tasks(lon, lat)",):
            try:
                c.execute(sql)
            except sqlite3.OperationalError:
                # a column this build expects is missing on a database this
                # build cannot upgrade; the schema check above is what reports
                # that, and an index is not the place to raise it
                pass

    def _migrate(self, have):
        """Upgrade an existing file in place, one recorded version at a time.

        Only additive steps live in MIGRATIONS, and each is skipped if the
        column is already there, so an interrupted upgrade re-runs cleanly.
        A version this build does not know how to reach is still a hard stop.
        """
        c = self.conn()
        seen = set()
        while have != SCHEMA_VERSION:
            step = MIGRATIONS.get(have)
            if step is None or have in seen:
                raise RuntimeError(
                    "labels.sqlite schema_version=%s but this build expects %s and "
                    "has no upgrade path; point --db elsewhere" % (have, SCHEMA_VERSION))
            seen.add(have)
            nxt, stmts = step
            with self._wlock:
                for table, column, sql in stmts:
                    cols = {r["name"] for r in c.execute("PRAGMA table_info(%s)" % table)}
                    if column not in cols:
                        c.execute(sql)
                c.execute("UPDATE schema_meta SET value=? WHERE key='schema_version'", (nxt,))
                c.execute("INSERT OR REPLACE INTO schema_meta(key,value) VALUES(?,?)",
                          ("migrated_%s_to_%s" % (have, nxt), utcnow()))
            have = nxt

    def schema_version(self):
        r = self.conn().execute("SELECT value FROM schema_meta WHERE key='schema_version'").fetchone()
        return r["value"] if r else None

    # -- journal --------------------------------------------------------
    def _journal(self, rec):
        if not self.journal_path:
            return
        line = json.dumps(rec, separators=(",", ":"), default=str)
        with open(self.journal_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    # -- queue ingest ---------------------------------------------------
    def upsert_tasks(self, rows, queue_name, source_path, file_mtime=None, file_size=None):
        """Insert or refresh queue rows. Never touches `labels`."""
        cols = ",".join(TASK_FIELDS)
        ph = ",".join("?" * len(TASK_FIELDS))
        upd = ",".join("%s=excluded.%s" % (f, f) for f in TASK_FIELDS if f != "cand_id")
        sql = ("INSERT INTO tasks(%s) VALUES(%s) ON CONFLICT(cand_id) DO UPDATE SET %s"
               % (cols, ph, upd))
        c = self.conn()
        with self._wlock:
            c.execute("BEGIN IMMEDIATE")
            try:
                c.executemany(sql, [tuple(r.get(f) for f in TASK_FIELDS) for r in rows])
                c.execute(
                    "INSERT INTO queues(queue_name,source_path,n_items,loaded_at,file_mtime,file_size) "
                    "VALUES(?,?,?,?,?,?) ON CONFLICT(queue_name) DO UPDATE SET "
                    "source_path=excluded.source_path,n_items=excluded.n_items,"
                    "loaded_at=excluded.loaded_at,file_mtime=excluded.file_mtime,"
                    "file_size=excluded.file_size",
                    (queue_name, str(source_path), len(rows), utcnow(), file_mtime, file_size))
                c.execute("COMMIT")
            except Exception:
                c.execute("ROLLBACK")
                raise
        return len(rows)

    def queues(self):
        return [dict(r) for r in self.conn().execute(
            "SELECT q.*, "
            " (SELECT COUNT(*) FROM tasks t WHERE t.queue_name=q.queue_name) AS n_tasks, "
            " (SELECT COUNT(*) FROM tasks t JOIN labels l ON l.cand_id=t.cand_id "
            "  WHERE t.queue_name=q.queue_name) AS n_done "
            "FROM queues q ORDER BY q.queue_name")]

    # -- serving --------------------------------------------------------
    # Filters the reviewer can narrow the queue with. Every one of them is
    # applied as a BOUND parameter -- none of these names or values is ever
    # interpolated into SQL, and the keys are matched against this table rather
    # than taken from the request, so a caller cannot name a column.
    #
    #   name          column        test
    FILTERS = {
        "camera_type": ("t.camera_type", "="),
        "iso3":        ("t.iso3", "="),
        "stratum":     ("t.stratum", "="),
        "llm_verdict": ("t.llm_verdict", "="),
        "siglip_top1": ("t.siglip_top1", "="),
        "is_pano":     ("t.is_pano", "="),
        "min_box":     ("t.box_px", ">="),
        "max_box":     ("t.box_px", "<="),
        "min_siglip":  ("t.siglip_cat", ">="),
        "max_siglip":  ("t.siglip_cat", "<="),
        "min_llm_conf": ("t.llm_conf", ">="),
    }

    def _filter_sql(self, filters):
        """(where fragments, args) for a validated filter dict."""
        where, args = [], []
        for key, value in sorted((filters or {}).items()):
            spec = self.FILTERS.get(key)
            if spec is None or value is None or value == "" or value == "all":
                continue
            col, op = spec
            if value == "__none__":            # "the column is empty"
                where.append("%s IS NULL" % col)
                continue
            where.append("%s %s ?" % (col, op))
            args.append(value)
        return where, args

    def next_tasks(self, queue=None, task_type=None, annotator=None, limit=1,
                   source_pool=None, respect_leases=True, exclude=None,
                   include_skipped=False, filters=None):
        """Highest-priority not-yet-labelled tasks. Resuming a queue never
        re-serves a completed item.

        Skips are honoured: a candidate this annotator deferred is withheld
        unless ``include_skipped``. Without that, the skipped item is still the
        highest-priority unlabelled row and returns immediately -- which is the
        "same picture again" the reviewer saw.

        ``exclude`` withholds specific cand_ids, so a client holding a buffer
        can refill without being handed rows it is already showing.
        """
        where, args = ["l.cand_id IS NULL"], []
        if queue and queue != "all":
            where.append("t.queue_name = ?"); args.append(queue)
        if task_type and task_type != "all":
            where.append("t.task_type = ?"); args.append(task_type)
        if source_pool and source_pool != "all":
            where.append("t.source_pool = ?"); args.append(source_pool)
        if respect_leases:
            where.append("(le.cand_id IS NULL OR le.annotator = ? OR le.leased_at < ?)")
            args += [annotator or "", time.time() - LEASE_TTL_S]
        if not include_skipped:
            where.append("t.cand_id NOT IN (SELECT cand_id FROM skips WHERE annotator = ?)")
            args.append(annotator or "")
        fw, fa = self._filter_sql(filters)
        where += fw
        args += fa
        exclude = [c for c in (exclude or []) if c]
        if exclude:
            where.append("t.cand_id NOT IN (%s)" % ",".join("?" * len(exclude)))
            args += list(exclude)
        sql = ("SELECT t.* FROM tasks t "
               "LEFT JOIN labels l ON l.cand_id = t.cand_id "
               "LEFT JOIN leases le ON le.cand_id = t.cand_id "
               "WHERE " + " AND ".join(where) +
               " ORDER BY t.priority DESC, t.rank_in_queue ASC, t.cand_id ASC LIMIT ?")
        args.append(int(limit))
        return [dict(r) for r in self.conn().execute(sql, args)]

    # -- where the pictures were taken ----------------------------------
    def set_coords(self, rows):
        """Fill in lon/lat for a batch of image_ids. Returns rows touched.

        Keyed on image_id, not cand_id: several candidates can be cut from one
        frame and they all share its position.
        """
        n = 0
        c = self.conn()
        with self._wlock:
            c.execute("BEGIN IMMEDIATE")
            try:
                for image_id, lon, lat in rows:
                    cur = c.execute(
                        "UPDATE tasks SET lon=?, lat=? WHERE image_id=?",
                        (float(lon), float(lat), image_id))
                    n += cur.rowcount or 0
                c.execute("COMMIT")
            except Exception:
                c.execute("ROLLBACK")
                raise
        return n

    def coord_coverage(self):
        r = self.conn().execute(
            "SELECT COUNT(*) n, SUM(lon IS NOT NULL) have FROM tasks").fetchone()
        return {"n_tasks": r["n"], "n_with_coords": r["have"] or 0}

    # Degrees per bin. The map aggregates rather than plotting one mark per
    # candidate: 22,374 marks is a smear at world zoom, and a bin is also the
    # honest unit here -- the question the map answers is "where are we finding
    # cats", not "exactly which doorway was this one".
    MAP_BINS = (5.0, 2.0, 1.0, 0.5, 0.25, 0.1)

    def map_points(self, bin_deg=1.0, queue=None, annotator=None, label=None,
                   only_labelled=False, bbox=None):
        """Counts per grid bin, with how many carry each label.

        One row per occupied bin: its centre, how many candidates fall in it,
        how many have a human label, and how many of those were called `cat`.
        """
        try:
            bin_deg = float(bin_deg)
        except (TypeError, ValueError):
            bin_deg = 1.0
        # clamped to the published set so a request cannot ask for a bin so
        # small that every candidate becomes its own row
        bin_deg = min(self.MAP_BINS, key=lambda b: abs(b - bin_deg))

        where, args = ["t.lon IS NOT NULL", "t.lat IS NOT NULL"], []
        _w, _a = self._map_filters(queue, annotator, label, only_labelled)
        where += _w
        args += _a
        if bbox:
            try:
                w, s, e, n = (float(v) for v in bbox)
            except (TypeError, ValueError):
                bbox = None
            else:
                where += ["t.lon >= ?", "t.lon <= ?", "t.lat >= ?", "t.lat <= ?"]
                args += [min(w, e), max(w, e), min(s, n), max(s, n)]

        sql = (
            "SELECT CAST(FLOOR(t.lon / ?) AS INTEGER) gx, "
            "       CAST(FLOOR(t.lat / ?) AS INTEGER) gy, "
            "       COUNT(*) n, "
            "       SUM(l.cand_id IS NOT NULL) n_labelled, "
            "       SUM(l.label = 'cat') n_cat, "
            "       SUM(l.label IN ('dog','other_animal')) n_other_animal, "
            "       SUM(l.label = 'not_animal') n_not_animal "
            "FROM tasks t LEFT JOIN labels l ON l.cand_id = t.cand_id "
            "WHERE " + " AND ".join(where) +
            " GROUP BY gx, gy ORDER BY n DESC LIMIT 20000")
        out = []
        for r in self.conn().execute(sql, [bin_deg, bin_deg] + args):
            out.append({
                # the centre of the bin, which is what a mark should sit on
                "lon": round((r["gx"] + 0.5) * bin_deg, 6),
                "lat": round((r["gy"] + 0.5) * bin_deg, 6),
                "n": r["n"],
                "n_labelled": r["n_labelled"] or 0,
                "n_cat": r["n_cat"] or 0,
                "n_other_animal": r["n_other_animal"] or 0,
                "n_not_animal": r["n_not_animal"] or 0,
            })
        return {"bin_deg": bin_deg, "points": out}

    def _map_filters(self, queue=None, annotator=None, label=None,
                     only_labelled=False):
        """The clauses the map and the table beside it have to agree on.

        Shared because they did not used to be: map_countries took only
        ``only_labelled``, so the queue dropdown, the "only mine" checkbox and
        the chosen label narrowed the marks while the by-country table went on
        reporting the whole corpus. The two panels sit side by side and
        silently disagreed -- picking one queue cut the scatter from 22,127
        candidates to 491 and left the table byte-identical, so a reviewer read
        corpus-wide per-country counts as if they were that queue's.
        """
        where, args = [], []
        if queue and queue != "all":
            where.append("t.queue_name = ?"); args.append(queue)
        if annotator and annotator != "all":
            where.append("l.annotator = ?"); args.append(annotator)
        if label and label != "all":
            where.append("l.label = ?"); args.append(label)
        if only_labelled:
            where.append("l.cand_id IS NOT NULL")
        return where, args

    def map_countries(self, queue=None, annotator=None):
        """Per-country totals, for the summary beside the map.

        Takes the filters that choose WHICH CANDIDATES -- the queue and whose
        work it is -- and not the ones that choose which MEASURE, because this
        table already shows all three measures in its own columns. Narrow it by
        label as well and `cats`, `reviewed` and `candidates` collapse to one
        repeated number and the headings stop being true.

        It used to take neither: only ``only_labelled`` reached it, so the
        queue dropdown and the "only mine" checkbox narrowed the marks on the
        map while this table went on reporting the whole corpus. On the live
        data picking one queue cut the scatter from 22,127 candidates to 491
        and left the table byte-identical, so a reviewer read corpus-wide
        per-country counts as that queue's.
        """
        where, args = ["t.iso3 IS NOT NULL"], []
        _w, _a = self._map_filters(queue, annotator)
        where += _w
        args += _a
        # SUM() over a LEFT JOIN that matched nothing is NULL, not 0, so a
        # country with no cat yet came back as "n_cat": null. The page happened
        # to survive it -- its num() turns null into 0 -- but this is JSON other
        # things read, and map_points already coalesces. A count of none is 0.
        return [{"iso3": r["iso3"], "n": r["n"],
                 "n_cat": r["n_cat"] or 0, "n_labelled": r["n_labelled"] or 0}
                for r in self.conn().execute(
            "SELECT t.iso3, COUNT(*) n, SUM(l.label = 'cat') n_cat, "
            "       SUM(l.cand_id IS NOT NULL) n_labelled "
            "FROM tasks t LEFT JOIN labels l ON l.cand_id = t.cand_id "
            "WHERE " + " AND ".join(where) +
            " GROUP BY t.iso3 ORDER BY n_cat DESC, n DESC LIMIT 250", args)]

    def match_count(self, queue=None, task_type=None, annotator=None,
                    source_pool=None, filters=None, include_skipped=False):
        """Unlabelled candidates a filter still leaves. The honest denominator
        for a narrowed queue -- without it "12,000 remaining" sits next to a
        filter that matches nine."""
        where, args = ["l.cand_id IS NULL"], []
        if queue and queue != "all":
            where.append("t.queue_name = ?"); args.append(queue)
        if task_type and task_type != "all":
            where.append("t.task_type = ?"); args.append(task_type)
        if source_pool and source_pool != "all":
            where.append("t.source_pool = ?"); args.append(source_pool)
        if not include_skipped:
            where.append("t.cand_id NOT IN (SELECT cand_id FROM skips WHERE annotator = ?)")
            args.append(annotator or "")
        fw, fa = self._filter_sql(filters)
        where += fw
        args += fa
        return self.conn().execute(
            "SELECT COUNT(*) n FROM tasks t LEFT JOIN labels l ON l.cand_id = t.cand_id "
            "WHERE " + " AND ".join(where), args).fetchone()["n"]

    # Columns whose distinct values populate a dropdown, with the count of
    # still-unlabelled candidates behind each. Counts matter: an option that
    # would leave the reviewer with nothing is worth showing as empty rather
    # than letting them pick it and meet a blank page.
    OPTION_COLUMNS = ("queue_name", "source_pool", "camera_type", "iso3",
                      "stratum", "llm_verdict", "siglip_top1")

    def filter_options(self, task_type="crop_label", queue=None, limit=40):
        out = {}
        for col in self.OPTION_COLUMNS:
            w, a = ["l.cand_id IS NULL"], []
            if task_type and task_type != "all":
                w.append("t.task_type = ?"); a.append(task_type)
            if queue and queue != "all" and col != "queue_name":
                w.append("t.queue_name = ?"); a.append(queue)
            rows = self.conn().execute(
                "SELECT t.%s AS v, COUNT(*) AS n FROM tasks t "
                "LEFT JOIN labels l ON l.cand_id = t.cand_id "
                "WHERE " % col + " AND ".join(w) +
                " GROUP BY t.%s ORDER BY n DESC LIMIT ?" % col,
                a + [int(limit)])
            out[col] = [{"value": r["v"], "n": r["n"]} for r in rows]
        # the numeric ranges, so a slider knows where to start and stop
        r = self.conn().execute(
            "SELECT MIN(t.box_px) box_lo, MAX(t.box_px) box_hi, "
            "MIN(t.siglip_cat) sig_lo, MAX(t.siglip_cat) sig_hi "
            "FROM tasks t LEFT JOIN labels l ON l.cand_id = t.cand_id "
            "WHERE l.cand_id IS NULL AND t.task_type = ?", (task_type,)).fetchone()
        out["ranges"] = {k: (round(r[k], 3) if r[k] is not None else None)
                         for k in ("box_lo", "box_hi", "sig_lo", "sig_hi")}
        return out

    def prune_tasks(self, queue_name, keep_cand_ids):
        """Drop tasks that the queue file no longer contains.

        ``upsert_tasks`` only inserts and refreshes, so a candidate removed from
        a queue parquet stayed in ``tasks`` and kept being served. That is how
        deduplicated candidates survived a reload. A task carrying a human label
        is never dropped: the annotations view joins labels to tasks, and the
        decision is a record even if the candidate left the queue.
        """
        keep = set(keep_cand_ids)
        with self._wlock:
            c = self.conn()
            rows = [r["cand_id"] for r in c.execute(
                "SELECT t.cand_id FROM tasks t LEFT JOIN labels l ON l.cand_id = t.cand_id "
                "WHERE t.queue_name = ? AND l.cand_id IS NULL", (queue_name,))]
            gone = [x for x in rows if x not in keep]
            for i in range(0, len(gone), 500):
                chunk = gone[i:i+500]
                q = ",".join("?" * len(chunk))
                c.execute("DELETE FROM tasks WHERE cand_id IN (%s)" % q, chunk)
                c.execute("DELETE FROM leases WHERE cand_id IN (%s)" % q, chunk)
                c.execute("DELETE FROM skips  WHERE cand_id IN (%s)" % q, chunk)
        return len(gone)

    # -- skips ----------------------------------------------------------
    def skip(self, cand_id, annotator):
        """Defer a candidate for this annotator and drop THIS reviewer's lease.

        The lease delete used to be unqualified, so deferring a candidate threw
        away whoever's hold was on it. A reviewer could hand /api/skip a page
        of ids they had never been served and free them out from under the
        people holding them, which puts two reviewers on the same picture --
        the precise thing the lease exists to prevent. Same rule as
        release_many: you can only give back your own.
        """
        with self._wlock:
            c = self.conn()
            c.execute("INSERT INTO skips(cand_id,annotator,skipped_at) VALUES(?,?,?) "
                      "ON CONFLICT(cand_id,annotator) DO UPDATE SET "
                      "skipped_at=excluded.skipped_at", (cand_id, annotator, time.time()))
            c.execute("DELETE FROM leases WHERE cand_id=? AND annotator=?",
                      (cand_id, annotator))
        return {"cand_id": cand_id, "annotator": annotator}

    def unskip(self, annotator, cand_id=None):
        with self._wlock:
            if cand_id:
                self.conn().execute("DELETE FROM skips WHERE annotator=? AND cand_id=?",
                                    (annotator, cand_id))
            else:
                self.conn().execute("DELETE FROM skips WHERE annotator=?", (annotator,))

    def n_skipped(self, annotator, queue=None, task_type=None):
        """Deferrals by this annotator, scoped like every other count beside it.

        Unscoped, the review page showed deferrals from other queues in the
        count for the queue being worked on.
        """
        w, a = "", [annotator or ""]
        if queue and queue != "all":
            w += " AND t.queue_name=?"; a.append(queue)
        if task_type and task_type != "all":
            w += " AND t.task_type=?"; a.append(task_type)
        return self.conn().execute(
            "SELECT COUNT(*) n FROM skips s JOIN tasks t ON t.cand_id = s.cand_id "
            "WHERE s.annotator=?" + w, a).fetchone()["n"]

    def release(self, cand_id):
        with self._wlock:
            self.conn().execute("DELETE FROM leases WHERE cand_id=?", (cand_id,))

    def release_many(self, cand_ids, annotator):
        """Hand back leases this reviewer is no longer holding.

        Only rows leased to `annotator`: one reviewer closing a tab must never
        drop another reviewer's hold. Without this a grid page that was merely
        closed kept sixty candidates out of everyone else's queue until the
        lease aged out.
        """
        cand_ids = [c for c in (cand_ids or []) if c]
        if not cand_ids:
            return 0
        n = 0
        c = self.conn()
        with self._wlock:
            c.execute("BEGIN IMMEDIATE")
            try:
                for i in range(0, len(cand_ids), 400):
                    chunk = cand_ids[i:i + 400]
                    q = ",".join("?" * len(chunk))
                    cur = c.execute(
                        "DELETE FROM leases WHERE annotator=? AND cand_id IN (%s)" % q,
                        [annotator] + chunk)
                    n += cur.rowcount or 0
                c.execute("COMMIT")
            except Exception:
                c.execute("ROLLBACK")
                raise
        return n

    # -- reading labels back --------------------------------------------
    def list_labels(self, annotator=None, label=None, queue=None, task_type=None,
                    limit=200, offset=0, order="recent"):
        """Human labels joined to their task, newest first by default.

        Powers the review-your-own-annotations view. Automated evidence comes
        along from ``tasks`` but stays in its own keys -- the two are never
        merged into one field.
        """
        where, args = ["1=1"], []
        # `annotator=""` is the annotator box left blank, not a request for
        # every reviewer's work. Filtering on the literal empty string returns
        # nothing, which is the honest answer -- and, crucially, stops the
        # withdraw button on that page from reaching other people's labels.
        if annotator is not None and annotator != "all":
            where.append("l.annotator = ?"); args.append(annotator)
        if label and label != "all":
            where.append("l.label = ?"); args.append(label)
        if queue and queue != "all":
            where.append("t.queue_name = ?"); args.append(queue)
        if task_type and task_type != "all":
            where.append("t.task_type = ?"); args.append(task_type)
        order_sql = {"recent": "l.labeled_at DESC, l.cand_id DESC",
                     "oldest": "l.labeled_at ASC, l.cand_id ASC",
                     "priority": "t.priority DESC",
                     "duration": "l.duration_ms DESC"}.get(order, "l.labeled_at DESC")
        sql = ("SELECT l.cand_id, l.label, l.annotator, l.labeled_at, l.duration_ms, "
               "l.view_used, l.note, l.boxes, l.crop_box, l.task_type, l.seq, l.image_id, "
               "l.det_idx, "
               "t.queue_name, t.priority, t.box_px, t.cam_grp, t.camera_type, t.is_pano, "
               "t.iso3, t.cell, t.ts, t.siglip_cat, t.siglip_top1, t.siglip_top1_p, "
               "t.llm_verdict, t.llm_conf, t.source_pool "
               "FROM labels l JOIN tasks t ON t.cand_id = l.cand_id "
               "WHERE " + " AND ".join(where) +
               " ORDER BY " + order_sql + " LIMIT ? OFFSET ?")
        args += [int(limit), int(offset)]
        rows = [dict(r) for r in self.conn().execute(sql, args)]
        total = self.conn().execute(
            "SELECT COUNT(*) n FROM labels l JOIN tasks t ON t.cand_id = l.cand_id "
            "WHERE " + " AND ".join(where), args[:-2]).fetchone()["n"]
        return {"labels": rows, "total": total, "limit": int(limit), "offset": int(offset)}

    def list_skips(self, annotator=None, queue=None, task_type=None,
                   limit=200, offset=0):
        """Candidates this reviewer deferred, newest first.

        A deferral is not an annotation: there is no row in `labels` at all, so
        this cannot be a filter on list_labels. It joins `skips` to `tasks` and
        returns the candidate's context plus when it was set aside, and it
        withholds anything that has since been labelled -- by this reviewer or
        anyone -- because a deferral that was later decided is not still
        waiting for a decision.
        """
        # None means every reviewer's, which only staff can ask for; an empty
        # string is the annotator box left blank and matches nothing, exactly
        # as it does in list_labels.
        where, args = ["l.cand_id IS NULL"], []
        if annotator is not None:
            where.append("s.annotator = ?"); args.append(annotator)
        if queue and queue != "all":
            where.append("t.queue_name = ?"); args.append(queue)
        if task_type and task_type != "all":
            where.append("t.task_type = ?"); args.append(task_type)
        sql = ("SELECT s.cand_id, s.skipped_at, s.annotator, "
               "t.queue_name, t.task_type, t.image_id, t.det_idx, t.seq, "
               "t.priority, t.box_px, t.camera_type, t.is_pano, t.iso3, t.cell, "
               "t.ts, t.siglip_cat, t.siglip_top1, t.siglip_top1_p, "
               "t.llm_verdict, t.llm_conf, t.source_pool, t.stratum "
               "FROM skips s JOIN tasks t ON t.cand_id = s.cand_id "
               "LEFT JOIN labels l ON l.cand_id = s.cand_id "
               "WHERE " + " AND ".join(where) +
               " ORDER BY s.skipped_at DESC, s.cand_id DESC LIMIT ? OFFSET ?")
        rows = [dict(r) for r in self.conn().execute(sql, args + [int(limit), int(offset)])]
        total = self.conn().execute(
            "SELECT COUNT(*) n FROM skips s JOIN tasks t ON t.cand_id = s.cand_id "
            "LEFT JOIN labels l ON l.cand_id = s.cand_id "
            "WHERE " + " AND ".join(where), args).fetchone()["n"]
        return {"skips": rows, "total": total, "limit": int(limit),
                "offset": int(offset)}

    def label_agreement(self, annotator=None, queue=None):
        """Human label vs the advisory automated verdict, as a contingency table.

        Reported as counts only. This is the comparison the study needs, which
        is why the two are stored separately in the first place.

        Only candidates the model actually scored are compared. Counting a
        candidate with no ``llm_verdict`` as a disagreement is not a
        disagreement -- there is no second opinion to disagree with -- and it
        silently deflates the headline agreement figure by however much of the
        queue the model never ran on. Those candidates are reported separately
        as ``n_unscored`` so the coverage stays visible.
        """
        where, args = ["l.task_type = 'crop_label'"], []
        if annotator and annotator != "all":
            where.append("l.annotator = ?"); args.append(annotator)
        # scoped like every other figure on the page it feeds
        if queue and queue != "all":
            where.append("t.queue_name = ?"); args.append(queue)
        base = ("FROM labels l JOIN tasks t ON t.cand_id = l.cand_id WHERE "
                + " AND ".join(where))
        scored = " AND t.llm_verdict IS NOT NULL AND t.llm_verdict <> ''"
        cells = [dict(r) for r in self.conn().execute(
            "SELECT l.label human, t.llm_verdict auto, COUNT(*) n " + base + scored +
            " GROUP BY 1,2", args)]
        unscored = self.conn().execute(
            "SELECT COUNT(*) n " + base +
            " AND (t.llm_verdict IS NULL OR t.llm_verdict = '')", args).fetchone()["n"]
        n = sum(c["n"] for c in cells)
        agree = sum(c["n"] for c in cells if c["human"] == c["auto"])
        return {"cells": cells, "n": n, "n_agree": agree, "n_unscored": unscored,
                "pct_agree": (100.0 * agree / n) if n else None}

    def delete_label(self, cand_id, annotator=None):
        """Withdraw a human label. Recorded in label_events, never silent."""
        prev = self.get_label(cand_id)
        if not prev:
            return None
        with self._wlock:
            c = self.conn()
            c.execute("BEGIN IMMEDIATE")
            try:
                c.execute("DELETE FROM labels WHERE cand_id=?", (cand_id,))
                # back to the pool for everyone, not just the reviewer who
                # withdrew it: put_label releases the lease and so must this
                c.execute("DELETE FROM leases WHERE cand_id=?", (cand_id,))
                c.execute(
                    "INSERT INTO label_events(cand_id,action,label,boxes,annotator,"
                    "labeled_at,label_source,duration_ms,view_used) "
                    "VALUES(?,?,?,?,?,?,?,?,?)",
                    (cand_id, "delete", prev["label"] if isinstance(prev, dict) else None,
                     None, annotator or "", utcnow(), "human", None, None))
                c.execute("COMMIT")
            except Exception:
                c.execute("ROLLBACK")
                raise
        self._journal({"cand_id": cand_id, "action": "delete",
                       "annotator": annotator or "", "labeled_at": utcnow()})
        return prev

    def counts(self, queue=None, task_type=None, annotator=None):
        """Two cheap COUNTs for the hot path.

        ``stats()`` runs five JOINed aggregates over every task; calling it on
        each label made rapid keyboard review wait on the database.
        """
        w, a = "", []
        if queue and queue != "all":
            w += " AND t.queue_name=?"; a.append(queue)
        if task_type and task_type != "all":
            w += " AND t.task_type=?"; a.append(task_type)
        tot = self.conn().execute(
            "SELECT COUNT(*) n FROM tasks t WHERE 1=1" + w, a).fetchone()["n"]
        done = self.conn().execute(
            "SELECT COUNT(*) n FROM tasks t JOIN labels l ON l.cand_id=t.cand_id "
            "WHERE 1=1" + w, a).fetchone()["n"]
        return {"n_tasks": tot, "n_labeled": done, "n_remaining": tot - done,
                "n_skipped": (self.n_skipped(annotator, queue, task_type)
                              if annotator else 0)}

    def frame_path_roots(self):
        """(queue_name, root_prefix, n_tasks) over the first four path
        components of every frame_path.

        Feeds the startup and overview check for queues whose images sit
        outside the configured image roots: without it the only symptom is a
        403 on the picture and nothing anywhere says why.
        """
        # rtrim(p, replace(p,'/','')) is the SQLite idiom for "directory of p":
        # it strips every trailing character that is not a slash.
        rows = self.conn().execute(
            "SELECT queue_name, rtrim(frame_path, replace(frame_path, '/', '')) AS dir, "
            "       COUNT(*) AS n, MIN(frame_path) AS example "
            "FROM tasks WHERE frame_path IS NOT NULL AND frame_path <> '' "
            "GROUP BY queue_name, dir")
        agg = {}
        for r in rows:
            d = (r["dir"] or "").rstrip("/") or "/"
            k = (r["queue_name"], d)
            cur = agg.setdefault(k, {"queue_name": r["queue_name"], "prefix": d,
                                     "n": 0, "example": r["example"]})
            cur["n"] += r["n"]
        return sorted(agg.values(), key=lambda d: -d["n"])

    # Progress against a delegated target. The target lives in the accounts
    # database and the work lives here, so the count is taken on this side and
    # the two are joined in the view.
    SURFACE_SQL = {
        "any": "",
        "crop": " AND l.task_type='crop_label' "
                "AND (l.view_used IS NULL OR l.view_used <> 'grid')",
        "grid": " AND l.view_used='grid'",
        "frames": " AND l.task_type='frame_boxes'",
    }

    def count_since(self, annotator, surface="any", start_at=None):
        """How many labels this annotator has written on a surface since a time.

        `start_at` is a unix timestamp; `labeled_at` is an ISO-8601 UTC string,
        and both sort the same way, so the comparison is a string one against
        the same instant rendered the same way.
        """
        where = "l.annotator = ?"
        args = [annotator or ""]
        where += self.SURFACE_SQL.get(surface, "")
        if start_at is not None:
            from datetime import datetime, timezone as _tz
            where += " AND l.labeled_at >= ?"
            args.append(datetime.fromtimestamp(int(start_at), _tz.utc)
                        .replace(microsecond=0).isoformat())
        return self.conn().execute(
            "SELECT COUNT(*) n FROM labels l WHERE " + where, args).fetchone()["n"]

    def get_task(self, cand_id):
        r = self.conn().execute("SELECT * FROM tasks WHERE cand_id=?", (cand_id,)).fetchone()
        return dict(r) if r else None

    def get_label(self, cand_id):
        r = self.conn().execute("SELECT * FROM labels WHERE cand_id=?", (cand_id,)).fetchone()
        return dict(r) if r else None

    def lease(self, cand_id, annotator):
        self.lease_many([cand_id], annotator)

    LEASE_SQL = ("INSERT INTO leases(cand_id,annotator,leased_at) VALUES(?,?,?) "
                 "ON CONFLICT(cand_id) DO UPDATE SET annotator=excluded.annotator,"
                 "leased_at=excluded.leased_at")

    def lease_many(self, cand_ids, annotator):
        """Hold a whole page of candidates at once.

        Grid triage puts sixty candidates on screen and the reviewer works
        through them for minutes, so every one of them is in use, not just the
        first. The connection runs with ``isolation_level=None``, so without an
        explicit transaction ``executemany`` autocommits every row -- sixty
        fsyncs on a synchronous=FULL database for a soft advisory lock. One
        BEGIN/COMMIT makes it one.
        """
        cand_ids = [c for c in (cand_ids or []) if c]
        if not cand_ids:
            return 0
        now = time.time()
        c = self.conn()
        with self._wlock:
            c.execute("BEGIN IMMEDIATE")
            try:
                c.executemany(self.LEASE_SQL, [(x, annotator, now) for x in cand_ids])
                c.execute("COMMIT")
            except Exception:
                c.execute("ROLLBACK")
                raise
        return len(cand_ids)

    def claim_tasks(self, annotator, lease=True, lease_n=None, **kw):
        """Pick the next tasks and take the lease on them atomically.

        Selecting and then leasing in two statements is a race: several
        reviewers asking at the same moment all read the same unleased rows and
        all get handed them, which is precisely the collision the lease exists
        to prevent. Measured with six concurrent reviewers, 272 of 280
        candidates went to more than one of them. BEGIN IMMEDIATE takes the
        write lock before the read, so the claims serialise.

        Nothing is lost when this is skipped -- `put_label` upserts and the
        journal is per row -- so a caller that does not want a lease can still
        use `next_tasks` directly.
        """
        if not lease:
            return self.next_tasks(annotator=annotator, **kw)
        c = self.conn()
        now = time.time()
        with self._wlock:
            c.execute("BEGIN IMMEDIATE")
            try:
                ts = self.next_tasks(annotator=annotator, **kw)
                # lease_n=None leases the whole page (grid triage); lease_n=1
                # leases only the candidate about to be shown (single review)
                held = ts if lease_n is None else ts[:max(0, int(lease_n))]
                if held:
                    c.executemany(self.LEASE_SQL,
                                  [(t["cand_id"], annotator, now) for t in held])
                c.execute("COMMIT")
            except Exception:
                c.execute("ROLLBACK")
                raise
        return ts

    # -- writing --------------------------------------------------------
    @staticmethod
    def validate_crop_box(crop_box, task):
        """Check a reviewer-corrected crop rectangle and return it normalised.

        Source-frame pixels, integer, ordered, at least MIN_CROP_SIDE_PX on a
        side, and inside the frame when the frame's dimensions are known.
        Returns None for 'reviewer accepted the detector's box'.
        """
        if crop_box is None:
            return None
        if task["task_type"] != "crop_label":
            raise ValueError("crop_box is only meaningful on a crop_label task")
        if isinstance(crop_box, (list, tuple)):
            if len(crop_box) != 4:
                raise ValueError("crop_box list must be [x1,y1,x2,y2]")
            crop_box = dict(zip(("x1", "y1", "x2", "y2"), crop_box))
        try:
            x1, y1, x2, y2 = (float(crop_box[k]) for k in ("x1", "y1", "x2", "y2"))
        except (KeyError, TypeError, ValueError):
            raise ValueError("crop_box needs numeric x1, y1, x2, y2")
        # round() raises OverflowError on inf and ValueError on nan, neither of
        # which the callers catch -- so reject them here as a plain bad value
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            raise ValueError("crop_box coordinates must be finite numbers")
        x1, y1, x2, y2 = (round(x1), round(y1), round(x2), round(y2))
        if x2 - x1 < MIN_CROP_SIDE_PX or y2 - y1 < MIN_CROP_SIDE_PX:
            raise ValueError("crop_box is smaller than %d px on a side" % MIN_CROP_SIDE_PX)
        W, H = task.get("width"), task.get("height")
        if W and H:
            if x1 < 0 or y1 < 0 or x2 > int(W) or y2 > int(H):
                raise ValueError("crop_box %r falls outside the %sx%s frame"
                                 % ([x1, y1, x2, y2], W, H))
        elif x1 < 0 or y1 < 0:
            raise ValueError("crop_box has negative coordinates")
        return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}

    # What a single annotation may carry. Nothing validated the size of the
    # free-text note or the length of the box list, so one POST could store a
    # megabyte of text and a hundred thousand boxes -- and put_label writes an
    # fsynced journal line per call, so the file grew by whatever was sent.
    # A frame with more than this many animals in it is not a labelling task.
    NOTE_MAX = 2000
    BOXES_MAX = 500

    @staticmethod
    def validate(label, boxes, task_type):
        if label not in LABEL_VOCAB:
            raise ValueError("label %r not in vocabulary %s" % (label, list(LABEL_VOCAB)))
        if boxes is not None and len(boxes) > LabelStore.BOXES_MAX:
            raise ValueError("at most %d boxes on one frame" % LabelStore.BOXES_MAX)
        if task_type == "frame_boxes":
            if boxes is None:
                raise ValueError("frame_boxes task requires a boxes list (use [] for 'no animals')")
            for b in boxes:
                for k in ("x1", "y1", "x2", "y2", "label"):
                    if k not in b:
                        raise ValueError("box missing %r" % k)
                if b["label"] not in BOX_LABEL_VOCAB:
                    raise ValueError("box label %r not in %s" % (b["label"], list(BOX_LABEL_VOCAB)))
                if float(b["x2"]) <= float(b["x1"]) or float(b["y2"]) <= float(b["y1"]):
                    raise ValueError("degenerate box %r" % b)
        elif boxes:
            raise ValueError("crop_label task must not carry boxes")

    def put_label(self, cand_id, label, annotator, boxes=None, duration_ms=None,
                  view_used=None, note=None, label_source="human", crop_box=None):
        task = self.get_task(cand_id)
        if task is None:
            raise KeyError("unknown cand_id %r" % cand_id)
        if note is not None:
            note = str(note)[:self.NOTE_MAX]
        if view_used is not None:
            view_used = str(view_used)[:64]
        self.validate(label, boxes, task["task_type"])
        crop_box = self.validate_crop_box(crop_box, task)
        boxes_json = json.dumps(boxes, separators=(",", ":")) if boxes is not None else None
        crop_json = json.dumps(crop_box, separators=(",", ":")) if crop_box is not None else None
        now = utcnow()
        prev = self.get_label(cand_id)
        action = "relabel" if prev else "label"
        rec = dict(cand_id=cand_id, queue_name=task["queue_name"], task_type=task["task_type"],
                   image_id=task["image_id"], det_idx=task["det_idx"], seq=task["seq"],
                   label=label, boxes=boxes_json, annotator=annotator, labeled_at=now,
                   label_source=label_source, duration_ms=duration_ms, view_used=view_used,
                   note=note, crop_box=crop_json)
        c = self.conn()
        with self._wlock:
            c.execute("BEGIN IMMEDIATE")
            try:
                c.execute(
                    "INSERT INTO labels(cand_id,queue_name,task_type,image_id,det_idx,seq,label,"
                    "boxes,annotator,labeled_at,label_source,duration_ms,view_used,note,crop_box) "
                    "VALUES(:cand_id,:queue_name,:task_type,:image_id,:det_idx,:seq,:label,:boxes,"
                    ":annotator,:labeled_at,:label_source,:duration_ms,:view_used,:note,:crop_box) "
                    "ON CONFLICT(cand_id) DO UPDATE SET label=excluded.label,boxes=excluded.boxes,"
                    "annotator=excluded.annotator,labeled_at=excluded.labeled_at,"
                    "label_source=excluded.label_source,duration_ms=excluded.duration_ms,"
                    "view_used=excluded.view_used,note=excluded.note,crop_box=excluded.crop_box",
                    rec)
                c.execute(
                    "INSERT INTO label_events(cand_id,action,label,boxes,annotator,labeled_at,"
                    "label_source,duration_ms,view_used,crop_box) VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (cand_id, action, label, boxes_json, annotator, now, label_source,
                     duration_ms, view_used, crop_json))
                c.execute("DELETE FROM leases WHERE cand_id=?", (cand_id,))
                c.execute("COMMIT")
            except Exception:
                c.execute("ROLLBACK")
                raise
        rec["action"] = action
        self._journal(rec)
        return rec

    def undo_last(self, annotator, queue=None, task_type=None):
        """Withdraw this annotator's most recent verdict.

        Ordered by ``label_events.event_id``, which is AUTOINCREMENT and so the
        only total order in the schema. ``labeled_at`` has one-second
        resolution and ties, and the rowid tiebreak was actively wrong: a
        relabel is an ON CONFLICT UPDATE, so a corrected row keeps its original
        low rowid. Pressing undo after relabelling an earlier candidate
        therefore withdrew somebody else's label and left the one the reviewer
        was taking back in place.

        Scoped to the queue and task type the reviewer is working in. Without
        that, pressing `z` in crop review could withdraw a frame annotation
        made earlier in the session -- a different page, a different job.
        """
        w, a = "", [annotator]
        if queue and queue != "all":
            w += " AND t.queue_name = ?"; a.append(queue)
        if task_type and task_type != "all":
            w += " AND t.task_type = ?"; a.append(task_type)
        # `l.annotator = e.annotator` matters: the event log says this reviewer
        # once labelled the candidate, the labels row says who owns it NOW.
        # Without the comparison, undo walked back to a candidate an
        # administrator had since adjudicated and deleted the adjudication.
        r = self.conn().execute(
            "SELECT e.cand_id FROM label_events e "
            "JOIN labels l ON l.cand_id = e.cand_id AND l.annotator = e.annotator "
            "JOIN tasks  t ON t.cand_id = e.cand_id "
            "WHERE e.annotator = ? AND e.action IN ('label','relabel')" + w +
            " ORDER BY e.event_id DESC LIMIT 1", a).fetchone()
        if not r:
            return None
        cand_id = r["cand_id"]
        prev = self.get_label(cand_id)     # so the caller can un-count it
        c = self.conn()
        with self._wlock:
            c.execute("BEGIN IMMEDIATE")
            try:
                c.execute("DELETE FROM labels WHERE cand_id=?", (cand_id,))
                c.execute("DELETE FROM leases WHERE cand_id=?", (cand_id,))
                c.execute("INSERT INTO label_events(cand_id,action,annotator,labeled_at) "
                          "VALUES(?,?,?,?)", (cand_id, "undo", annotator, utcnow()))
                c.execute("COMMIT")
            except Exception:
                c.execute("ROLLBACK")
                raise
        self._journal({"cand_id": cand_id, "action": "undo", "annotator": annotator,
                       "labeled_at": utcnow()})
        return {"cand_id": cand_id, "label": (prev or {}).get("label")}

    # -- reporting ------------------------------------------------------
    # Task types this dashboard can actually serve to a reviewer.
    #
    # frame_boxes is deliberately absent. Commit 6b742f8 removed the grid
    # triage and frame boxes PAGES and left their tasks in the database on
    # purpose -- they are real rows somebody may want later -- but nothing
    # serves them, so counting them as outstanding work reports a backlog
    # nobody can clear. On the live corpus that is 5,749 of 22,374 tasks: the
    # overview read "74% done, 5,749 still to judge", a reviewer opened Crop
    # review, was told "Nothing more to show here", and reported the dashboard
    # as broken. It was not; crop_label was 16,625 of 16,625 done.
    #
    # NOT in contract.py: that file is the frozen interface shared with the
    # mining track, and which pages this dashboard happens to have is none of
    # that track's business.
    REVIEWABLE_TASK_TYPES = ("crop_label",)

    def stats(self, queue=None, task_type=None):
        """Aggregates for a page opened deliberately.

        ``task_type`` matters for the review pages: their first request asked
        for full stats (every task type) and every request after it asked for
        counts scoped to one, so the progress readout's denominator jumped the
        moment the reviewer pressed a key.
        """
        w, a = "", []
        if queue and queue != "all":
            w, a = " WHERE t.queue_name=?", [queue]
        if task_type and task_type != "all":
            w = (w + " AND t.task_type=?") if w else " WHERE t.task_type=?"
            a = a + [task_type]
        tot = self.conn().execute("SELECT COUNT(*) n FROM tasks t" + w, a).fetchone()["n"]
        done = self.conn().execute(
            "SELECT COUNT(*) n FROM tasks t JOIN labels l ON l.cand_id=t.cand_id" + w, a
        ).fetchone()["n"]
        by_label = {r["label"]: r["n"] for r in self.conn().execute(
            "SELECT l.label, COUNT(*) n FROM labels l JOIN tasks t ON t.cand_id=l.cand_id"
            + w + " GROUP BY l.label", a)}
        by_type = {r["task_type"]: r["n"] for r in self.conn().execute(
            "SELECT t.task_type, COUNT(*) n FROM tasks t" + w + " GROUP BY t.task_type", a)}
        n_seq = self.conn().execute(
            "SELECT COUNT(DISTINCT l.seq) n FROM labels l JOIN tasks t ON t.cand_id=l.cand_id"
            + w, a).fetchone()["n"]
        # The same two counts again, over the task types that have a page.
        # n_tasks/n_labeled keep their meaning -- every task in the database --
        # because the export, the map and the queue table all mean that by it.
        done_by_type = {r["task_type"]: r["n"] for r in self.conn().execute(
            "SELECT t.task_type, COUNT(*) n FROM tasks t "
            "JOIN labels l ON l.cand_id=t.cand_id" + w + " GROUP BY t.task_type", a)}
        rv = set(self.REVIEWABLE_TASK_TYPES)
        n_rv = sum(n for k, n in by_type.items() if k in rv)
        n_rv_done = sum(n for k, n in done_by_type.items() if k in rv)
        return {"n_tasks": tot, "n_labeled": done, "n_remaining": tot - done,
                "by_label": by_label, "by_task_type": by_type,
                "n_reviewable": n_rv, "n_reviewable_labeled": n_rv_done,
                "n_reviewable_remaining": n_rv - n_rv_done,
                "n_no_surface": tot - n_rv,
                "reviewable_task_types": list(self.REVIEWABLE_TASK_TYPES),
                "n_sequences_labeled": n_seq, "schema_version": self.schema_version()}

    def analytics(self, queue=None, annotator=None, days=30, agreement_for="all"):
        """Everything the overview page plots, in one round trip.

        Kept apart from ``stats()``: ``stats()`` is on the hot review path and
        must stay two cheap counts, while this runs the full set of aggregates
        for a page the reviewer opens deliberately.

        ``annotator`` scopes only the deferral count, which is genuinely
        per-reviewer. The agreement table is project-wide by default: the
        overview reports the state of the study, and scoping one panel of it to
        whoever happens to be named in the annotator box made it read "no
        comparison yet" while 191 comparisons sat in the database.
        """
        w, a = "", []
        if queue and queue != "all":
            w, a = " AND t.queue_name=?", [queue]

        def q(sql, args=()):
            return list(self.conn().execute(sql, args))

        base = ("FROM labels l JOIN tasks t ON t.cand_id=l.cand_id WHERE 1=1" + w)
        by_label = {r["label"]: r["n"] for r in q(
            "SELECT l.label, COUNT(*) n " + base + " GROUP BY l.label", a)}
        by_type = {r["task_type"]: r["n"] for r in q(
            "SELECT l.task_type, COUNT(*) n " + base + " GROUP BY l.task_type", a)}
        remaining_by_type = {r["task_type"]: r["n"] for r in q(
            "SELECT t.task_type, COUNT(*) n FROM tasks t "
            "LEFT JOIN labels l ON l.cand_id = t.cand_id "
            "WHERE l.cand_id IS NULL" + w + " GROUP BY t.task_type", a)}
        by_view = {r["view_used"] or "unrecorded": r["n"] for r in q(
            "SELECT l.view_used, COUNT(*) n " + base +
            " AND l.task_type='crop_label' GROUP BY l.view_used", a)}
        by_annotator = [dict(r) for r in q(
            "SELECT l.annotator, COUNT(*) n, MAX(l.labeled_at) last_at " + base +
            " GROUP BY l.annotator ORDER BY n DESC LIMIT 12", a)]

        # Throughput. A calendar-day line is unreadable in the first days of a
        # campaign -- one bar -- so the bucket follows the span of the work:
        # hourly while everything landed inside three days, daily after that.
        from datetime import datetime, timedelta, timezone as _tz
        span = q("SELECT MIN(l.labeled_at) lo, MAX(l.labeled_at) hi " + base, a)[0]
        bucket, points = "day", []
        if span["lo"]:
            lo = datetime.fromisoformat(span["lo"])
            hi = datetime.fromisoformat(span["hi"])
            bucket = "hour" if (hi - lo) < timedelta(days=3) else "day"
            width = 13 if bucket == "hour" else 10          # ISO prefix length
            step = timedelta(hours=1) if bucket == "hour" else timedelta(days=1)
            span = 24 * 3 if bucket == "hour" else int(days)
            raw = {r["b"]: r["n"] for r in q(
                "SELECT substr(l.labeled_at,1,%d) b, COUNT(*) n " % width + base +
                " GROUP BY b ORDER BY b DESC LIMIT ?", a + [span])}
            if raw:
                fmt = "%Y-%m-%dT%H" if bucket == "hour" else "%Y-%m-%d"
                last = datetime.strptime(max(raw), fmt).replace(tzinfo=_tz.utc)
                # The window is the span that was asked for, gap-filled back to
                # the oldest bucket inside it. An earlier version cut it to
                # `len(raw) * 4` buckets, which silently dropped most of the
                # history whenever the work was bunched into a few busy hours.
                first = max(datetime.strptime(min(raw), fmt).replace(tzinfo=_tz.utc),
                            last - step * (span - 1))
                t = first
                while t <= last:
                    key = t.strftime(fmt)
                    points.append({"t": key, "n": raw.get(key, 0)})
                    t += step

        # decision pace, crop tasks only: frame annotation is a different job
        durs = [r["duration_ms"] for r in q(
            "SELECT l.duration_ms " + base + " AND l.task_type='crop_label' "
            "AND l.duration_ms IS NOT NULL ORDER BY l.labeled_at DESC LIMIT 400", a)]
        ordered = sorted(durs)

        def pct(f):
            if not ordered:
                return None
            return ordered[min(len(ordered) - 1, int(round(f * (len(ordered) - 1))))]

        queues = []
        for r in self.queues():
            r = dict(r)
            r["n_remaining"] = (r.get("n_tasks") or 0) - (r.get("n_done") or 0)
            queues.append(r)

        n_adjusted = self.conn().execute(
            "SELECT COUNT(*) n FROM labels l JOIN tasks t ON t.cand_id=l.cand_id "
            "WHERE l.crop_box IS NOT NULL" + w, a).fetchone()["n"]

        st = self.stats(queue)
        st.update(n_crop_adjusted=n_adjusted,
                  n_skipped=self.n_skipped(annotator) if annotator else 0)
        return {
            "totals": st,
            "by_label": [{"label": k, "n": by_label.get(k, 0)} for k in LABEL_VOCAB],
            # labels written, by the task type they came from
            "by_task_type": by_type,
            # tasks still unlabelled, by type -- what "still to judge" is about
            "remaining_by_task_type": remaining_by_type,
            "by_view_used": by_view,
            "by_annotator": by_annotator,
            # `window` states the span actually on screen, so the caption
            # cannot misdescribe it
            "throughput": {"bucket": bucket, "points": points,
                           "charted": sum(p["n"] for p in points),
                           "window": ("%d hours" % (24 * 3) if bucket == "hour"
                                      else "%d days" % int(days))},
            "queues": queues,
            "pace": {"n": len(ordered), "p50_ms": pct(0.5), "p90_ms": pct(0.9),
                     "recent_ms": durs[:60][::-1]},
            "agreement": self.label_agreement(agreement_for or "all", queue),
            "queue": queue or "all",
        }

    def replay_journal(self, journal_path=None):
        """Re-apply the fsynced JSONL journal into `labels` (crash recovery)."""
        path = journal_path or self.journal_path
        applied = skipped = deleted = unknown = 0
        if not path or not os.path.exists(path):
            return {"applied": 0, "skipped": 0, "deleted": 0, "unknown_action": 0}
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    skipped += 1
                    continue
                action = rec.get("action") or "label"
                # A withdrawal is a journal entry too. Replaying it as an
                # insert used to fail outright -- the record carries no
                # image_id or seq, so `recover-journal` died on the first
                # withdrawal in the file, which is exactly the moment the
                # recovery path was needed. Treating it as anything other than
                # a delete would be worse still: it would resurrect labels a
                # human had deliberately taken back.
                if action in ("undo", "delete") or action.startswith("delete"):
                    with self._wlock:
                        self.conn().execute("DELETE FROM labels WHERE cand_id=?",
                                            (rec["cand_id"],))
                    deleted += 1
                    continue
                if action not in ("label", "relabel"):
                    unknown += 1
                    continue
                # a truncated or partial line must not stop the replay
                if not (rec.get("cand_id") and rec.get("image_id")
                        and rec.get("seq") and rec.get("label")):
                    skipped += 1
                    continue
                cur = self.get_label(rec["cand_id"])
                # Strictly newer DB state wins; a tie does not. labeled_at has
                # one-second resolution, so a relabel in the same second as the
                # label it replaces compares equal -- and with >= the journal
                # line that came second was discarded, silently reinstating the
                # superseded verdict. The journal is append-ordered, so on a tie
                # the later line is the later write.
                if cur and cur["labeled_at"] > rec["labeled_at"]:
                    skipped += 1
                    continue
                with self._wlock:
                    self.conn().execute(
                        "INSERT INTO labels(cand_id,queue_name,task_type,image_id,det_idx,seq,"
                        "label,boxes,annotator,labeled_at,label_source,duration_ms,view_used,"
                        "note,crop_box) "
                        "VALUES(:cand_id,:queue_name,:task_type,:image_id,:det_idx,:seq,:label,"
                        ":boxes,:annotator,:labeled_at,:label_source,:duration_ms,:view_used,"
                        ":note,:crop_box) "
                        "ON CONFLICT(cand_id) DO UPDATE SET label=excluded.label,"
                        "boxes=excluded.boxes,annotator=excluded.annotator,"
                        "labeled_at=excluded.labeled_at,crop_box=excluded.crop_box",
                        {k: rec.get(k) for k in
                         ("cand_id", "queue_name", "task_type", "image_id", "det_idx", "seq",
                          "label", "boxes", "annotator", "labeled_at", "label_source",
                          "duration_ms", "view_used", "note", "crop_box")})
                applied += 1
        reconciled = self._reconcile_with_events()
        return {"applied": applied, "skipped": skipped, "deleted": deleted,
                "unknown_action": unknown, "reconciled_deletes": reconciled}

    def _reconcile_with_events(self):
        """Final pass: `label_events` is the authoritative order of what happened.

        The journal is written by ``put_label`` and ``delete_label``, but a row
        can also be removed by something that only wrote to ``label_events`` --
        the duplicate-encounter cleanup in this project did exactly that. A
        replay that only reads the journal then restores a label a later pass
        had deliberately removed.

        So after the journal has been applied, ask the audit trail for the last
        thing that happened to each candidate; where that was a withdrawal, the
        candidate must not end up with a label. Ordering comes from the
        autoincrementing ``event_id``, not ``labeled_at``: the cleanup stamped
        its events with the timestamp of the label it was removing.

        Skipped silently when there is no usable audit trail -- recovery from a
        journal alone must still work.
        """
        c = self.conn()
        try:
            rows = list(c.execute(
                "SELECT e.cand_id, e.action FROM label_events e "
                "JOIN (SELECT cand_id, MAX(event_id) mx FROM label_events GROUP BY cand_id) m "
                "  ON m.cand_id = e.cand_id AND m.mx = e.event_id "
                "WHERE e.action = 'undo' OR e.action LIKE 'delete%'"))
        except sqlite3.Error:
            return 0
        n = 0
        for r in rows:
            if self.get_label(r["cand_id"]) is not None:
                with self._wlock:
                    c.execute("DELETE FROM labels WHERE cand_id=?", (r["cand_id"],))
                n += 1
        return n
