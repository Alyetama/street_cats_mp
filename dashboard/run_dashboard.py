#!/usr/bin/env python3
"""catreview — standalone cat review dashboard for street_cats_mp.

    serve            run the web app
    useradd          create an account
    passwd           set an account's password
    users            list accounts
    seed-admin       seed an account from an existing password hash
    import-queue     load <ROOT>/data/candidates/queue_*.parquet into the DB
    export           write verified parquet + YOLO layout + crop layout
    stats            print progress
    recover-journal  replay the fsynced JSONL journal into the DB
    backfill-coords  fill tasks.lon/lat from the Mapillary metadata
    jobs             list, follow or stop the background jobs the dashboard started
    build-detect     a detection dataset from the crops people have reviewed
    backup           verified copy of both databases
    audit-passwords  which accounts fail today's password policy
    selftest         end-to-end check against a synthetic queue

Completely separate from the street_dogs_mp dashboard (own DB, own port
8611 vs its 8050, own asset cache); nothing is imported from that repo.
"""
import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from catreview import SCHEMA_VERSION, __version__          # noqa: E402
from catreview.config import DOGS_DASHBOARD_PORT, Config    # noqa: E402
from catreview.db import LabelStore                         # noqa: E402
from catreview.export import export_all                     # noqa: E402
from catreview.queues import load_into                      # noqa: E402
from catreview.accounts import Accounts, AccountError        # noqa: E402
from catreview.config import DEFAULT_PORT as DEFAULT_SERVE_PORT_HINT  # noqa: E402


def _cfg(a):
    cfg = Config(root=a.root, cache_dir=getattr(a, "cache", None),
                 port=getattr(a, "port", None))
    if getattr(a, "db", None):
        cfg.db_path = os.path.abspath(a.db)
    cfg.ensure_dirs()
    return cfg


LOOPBACK = ("127.0.0.1", "::1", "localhost", "")
ENV_ALLOW_DEV_PUBLIC = "CATDASH_DEV_SERVER_PUBLIC"


def _check_public_bind(host):
    """Refuse to put Werkzeug's development server on a public interface.

    app.run() is the DEVELOPMENT server: one process, no request limits, no
    slow-client protection, and its own documentation says not to serve with
    it. Bound to 127.0.0.1 behind a reverse proxy that terminates TLS, that is
    fine and is how this is meant to run. Bound to 0.0.0.0 it is the whole
    internet talking to it directly, in plaintext.

    Overridable, because a refusal you cannot get past is a refusal people
    work around by editing the source.
    """
    if host in LOOPBACK:
        return
    if os.environ.get(ENV_ALLOW_DEV_PUBLIC, "").strip().lower() in ("1", "true", "yes"):
        print("\nWARNING: serving on %s with Werkzeug's development server "
              "because %s is set.\n" % (host, ENV_ALLOW_DEV_PUBLIC))
        return
    raise SystemExit(
        "refusing to bind %s.\n"
        "\n"
        "  app.run() here is Werkzeug's DEVELOPMENT server. It is single\n"
        "  process, has no request or slow-client limits, and is not meant to\n"
        "  face the internet.\n"
        "\n"
        "  For a public deployment, bind loopback and put a real server in\n"
        "  front of it:\n"
        "\n"
        "      waitress-serve --listen 127.0.0.1:%d --call catreview.app:create_app\n"
        "\n"
        "  with nginx or Caddy terminating TLS and proxying to it, and\n"
        "\n"
        "      CATDASH_FORCE_HTTPS=1    cookies Secure, HSTS, http redirected\n"
        "      CATDASH_TRUSTED_PROXY=1  believe X-Forwarded-Proto/For from it\n"
        "\n"
        "  set in the app's environment.\n"
        "\n"
        "  To override anyway: %s=1"
        % (host, DEFAULT_SERVE_PORT_HINT, ENV_ALLOW_DEV_PUBLIC))


def cmd_serve(a):
    from catreview.app import create_app
    # Werkzeug's request handler writes its own Server: line at the HTTP layer,
    # underneath anything the app sets in a response header -- so the app was
    # answering with BOTH "Server: catreview" and
    # "Server: Werkzeug/3.1.8 Python/3.14.4", which is the pair of version
    # numbers a scanner wants. The app-level header alone cannot suppress it,
    # and the selftest could not see it because the test client never goes
    # through the HTTP server.
    from werkzeug.serving import WSGIRequestHandler
    WSGIRequestHandler.server_version = "catreview"
    WSGIRequestHandler.sys_version = ""
    cfg = _cfg(a)
    store = LabelStore(cfg.db_path, cfg.journal_path)
    if not a.no_import:
        rep = load_into(store, cfg.queue_dir)
        for r in rep:
            print("queue %-22s %7d rows  <- %s" % (r["queue_name"], r["n_imported"], r["path"]))
        if not rep:
            print("no queue_*.parquet in %s (the app still starts; use the "
                  "'reload queues' button once they land)" % cfg.queue_dir)
    if cfg.port == DOGS_DASHBOARD_PORT:
        raise SystemExit("refusing to start: port %d is the street_dogs_mp dashboard"
                         % DOGS_DASHBOARD_PORT)
    app = create_app(cfg, annotator=a.annotator)
    bad = app.config["IMAGE_ROOT_REPORT"]()
    if bad:
        print("\nWARNING: %d task(s) have frames outside the configured image roots."
              % sum(r["n_tasks"] for r in bad))
        for r in bad:
            print("  queue %-22s %6d tasks under %s" % (r["queue_name"], r["n_tasks"],
                                                        r["prefix"]))
            print("    e.g. %s" % r["example"])
        print("  Their pictures will answer 403. Serve them by adding the directory to")
        print("  \"image_roots\" in dashboard/local.json, or for one run:")
        print("    CATDASH_IMAGE_ROOTS=%s %s serve ...\n"
              % (os.pathsep.join(sorted({r["prefix"] for r in bad})), sys.argv[0]))
    _check_public_bind(a.host)
    print("catreview %s  schema %s" % (__version__, SCHEMA_VERSION))
    print("  db     %s" % cfg.db_path)
    print("  queues %s" % cfg.queue_dir)
    print("  cache  %s" % cfg.cache_dir)
    print("  http://%s:%d/" % (a.host if a.host != "0.0.0.0" else "127.0.0.1", cfg.port))
    app.run(host=a.host, port=cfg.port, threaded=True, debug=False, use_reloader=False)


def cmd_import(a):
    cfg = _cfg(a)
    store = LabelStore(cfg.db_path, cfg.journal_path)
    rep = load_into(store, cfg.queue_dir, only=a.queue)
    print(json.dumps(rep, indent=2))


def cmd_export(a):
    cfg = _cfg(a)
    store = LabelStore(cfg.db_path, cfg.journal_path)
    rep = export_all(store, cfg, date=a.date, val_frac=a.val_frac, queue=a.queue,
                     copy_images=a.copy_images, out_dir=a.out_dir)
    print(json.dumps(rep, indent=2, default=str))


def cmd_stats(a):
    cfg = _cfg(a)
    store = LabelStore(cfg.db_path, cfg.journal_path)
    print(json.dumps({"stats": store.stats(a.queue), "queues": store.queues()},
                     indent=2, default=str))


def cmd_recover(a):
    cfg = _cfg(a)
    store = LabelStore(cfg.db_path, cfg.journal_path)
    print(json.dumps(store.replay_journal(a.journal), indent=2))


def _accounts(a):
    return Accounts(_cfg(a).accounts_db)


def _ask_password(prompt="password: "):
    import getpass
    pw = getpass.getpass(prompt)
    if pw != getpass.getpass("again: "):
        raise SystemExit("those did not match")
    return pw


def cmd_useradd(a):
    store = _accounts(a)
    try:
        u = store.create_user(a.username, _ask_password(), role=a.role)
    except AccountError as e:
        raise SystemExit(str(e))
    print("created %s (%s)" % (u["username"], u["role"]))


def cmd_passwd(a):
    store = _accounts(a)
    u = store.by_name(a.username)
    if not u:
        raise SystemExit("no such account: %s" % a.username)
    try:
        store.set_password(u["id"], _ask_password("new password: "))
    except AccountError as e:
        raise SystemExit(str(e))
    print("password changed for %s; every signed-in browser was signed out"
          % u["username"])


def cmd_users(a):
    for u in _accounts(a).list_users():
        print("%-20s %-7s %-9s last seen %s"
              % (u["username"], u["role"], "active" if u["active"] else "disabled",
                 u["last_seen_at"] or "never"))


def cmd_seed_admin(a):
    """Create an account from an existing password hash.

    For giving somebody who already has an account on another dashboard the
    same login here. The hash is copied; the password itself never exists in
    this process, is never typed, and is never written to a shell history.
    """
    store = _accounts(a)
    pw_hash = a.hash
    if a.from_db:
        src = sqlite3.connect("file:%s?mode=ro" % a.from_db, uri=True)
        src.row_factory = sqlite3.Row
        row = src.execute(
            "SELECT username, pw_hash, role FROM users WHERE username=? ",
            (a.from_user or a.username,)).fetchone()
        if not row:
            raise SystemExit("no account %r in %s" % (a.from_user or a.username, a.from_db))
        pw_hash = row["pw_hash"]
        src.close()
    if not pw_hash:
        raise SystemExit("give --hash or --from-db")
    try:
        u = store.create_user(a.username, pw_hash=pw_hash, role=a.role)
    except AccountError as e:
        raise SystemExit(str(e))
    print("seeded %s (%s) from an existing hash; their existing password works here"
          % (u["username"], u["role"]))


def cmd_backfill_coords(a):
    """Fill tasks.lon / tasks.lat from the Mapillary metadata.

    The queue parquet carries no coordinates -- it is a work list, not a
    survey -- so the map has nowhere to read them from until this has run. It
    joins on image_id, because several candidates are cut from one frame and
    they all share its position.

    Read-only against the metadata, idempotent, and safe to re-run after a new
    queue lands: rows that already have a position are updated to the same
    values.
    """
    import pyarrow.parquet as pq
    import pyarrow.compute as pc
    import pyarrow as pa

    cfg = _cfg(a)
    store = LabelStore(cfg.db_path, cfg.journal_path)
    meta = a.meta or str(cfg.data_dir / "meta" / "ga_meta.parquet")
    if not os.path.exists(meta):
        raise SystemExit(
            "no metadata at %s\n"
            "  This reads image_id/lon/lat from the Mapillary metadata parquet.\n"
            "  Point --meta at it." % meta)

    want = [r["image_id"] for r in store.conn().execute(
        "SELECT DISTINCT image_id FROM tasks WHERE image_id IS NOT NULL")]
    if not want:
        raise SystemExit("no tasks loaded; import a queue first")
    print("%d distinct image(s) to place" % len(want))

    want_arr = pa.array(sorted(want))
    f = pq.ParquetFile(meta)
    found, updated = 0, 0
    # row group at a time: the file is 32M rows and 1.4 GB, and only three of
    # its fourteen columns are needed
    for i in range(f.num_row_groups):
        tb = f.read_row_group(i, columns=["image_id", "lon", "lat"])
        sel = tb.filter(pc.is_in(tb["image_id"], value_set=want_arr))
        if not sel.num_rows:
            continue
        rows = [(iid, lo, la) for iid, lo, la
                in zip(sel["image_id"].to_pylist(), sel["lon"].to_pylist(),
                       sel["lat"].to_pylist())
                if lo is not None and la is not None]
        found += len(rows)
        updated += store.set_coords(rows)

    cov = store.coord_coverage()
    print(json.dumps({"metadata": meta, "images_wanted": len(want),
                      "rows_matched": found, "task_rows_updated": updated,
                      "coverage": cov,
                      "pct": round(100.0 * cov["n_with_coords"] / max(1, cov["n_tasks"]), 2)},
                     indent=2))
    if cov["n_with_coords"] < cov["n_tasks"]:
        print("\n%d task(s) still have no position. They are simply left off the\n"
              "map; nothing else changes."
              % (cov["n_tasks"] - cov["n_with_coords"]))


def cmd_jobs(a):
    """The same job records the Datasets tab reads.

    That tab starts work that outlives the request -- an export -- as a
    detached job under the systemd user manager. The records are
    plain files, so they are just as readable from here, which matters when the
    dashboard itself is the thing that is wrong.
    """
    from catreview.jobs import JobStore, JobError, LANES, can_detach

    cfg = _cfg(a)
    js = JobStore(cfg.jobs_dir)

    if a.cancel:
        try:
            res = js.cancel(a.cancel)
        except JobError as exc:
            raise SystemExit(str(exc))
        raise SystemExit(0 if res.get("ok") else str(res.get("error")))
    if a.forget:
        try:
            js.forget(a.forget)
        except JobError as exc:
            raise SystemExit(str(exc))
        print("forgotten %s" % a.forget)
        return
    if a.log:
        try:
            print(js.log_tail(a.log, chars=200000)["text"])
        except JobError as exc:
            raise SystemExit(str(exc))
        return

    print("jobs in %s" % cfg.jobs_dir)
    print("work started now %s survive a restart of the dashboard"
          % ("WOULD" if can_detach() else "would NOT"))
    for lane in LANES:
        held = js.lane_holder(lane)
        print("  lane %-7s %s" % (lane, held["id"] if held else "free"))
    print()
    rows = js.listing(limit=a.limit)
    if not rows:
        print("  nothing has been run yet")
        return
    for r in rows:
        prog = js.progress(r) if r.get("state") == "running" else None
        print("  %-34s %-11s %-9s %s%s" % (
            r["id"], r["state"],
            ("exit %s" % r["exit_code"]) if r.get("exit_code") is not None else "",
            r.get("who") or "",
            ("  %d/%d %s" % (prog["done"], prog["total"], prog["what"])) if prog else ""))
        if r.get("note"):
            print("      %s" % r["note"])
        if a.verbose:
            print("      %s" % " ".join(r.get("argv") or []))


def cmd_build_detect(a):
    """A detection dataset from human-reviewed crops, under data/detect/.

    See catreview/detect_build.py for every rule it applies and why. --dry-run
    prints what would be written and writes nothing.
    """
    from catreview import detect_build as D
    cfg = _cfg(a)
    store = LabelStore(cfg.db_path, cfg.journal_path)
    if a.dry_run:
        print(json.dumps(D.plan(store, cfg, a.val_frac)["summary"], indent=2))
        return
    rep = D.build(store, cfg, val_frac=a.val_frac, workers=a.workers,
                  progress=lambda s: print(s, flush=True))
    print(json.dumps(rep, indent=2))


def cmd_backup(a):
    """A consistent, verified copy of both databases.

    sqlite3's backup API, not `cp`: copying a WAL-mode database file while the
    server is writing gives you a file whose -wal you did not take, which is a
    torn copy that may or may not open. The backup API walks the pages under a
    read lock and produces a standalone file.

    Every copy is opened afterwards and asked for PRAGMA integrity_check. A
    backup nobody has read back is a belief, not a backup.
    """
    import datetime
    cfg = _cfg(a)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = Path(a.out or (cfg.root / "backups")) / stamp
    dest.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(dest.parent, 0o700)
        os.chmod(dest, 0o700)
    except OSError:
        pass

    report = {"at": stamp, "dir": str(dest), "files": []}
    sources = [("labels.sqlite", cfg.db_path, 0o640),
               ("accounts.sqlite", cfg.accounts_db, 0o600)]
    failed = []
    for name, src, mode in sources:
        if not os.path.exists(str(src)):
            report["files"].append({"name": name, "skipped": "not present"})
            continue
        out = dest / name
        con = sqlite3.connect("file:%s?mode=ro" % src, uri=True)
        try:
            tgt = sqlite3.connect(str(out))
            try:
                con.backup(tgt)
            finally:
                tgt.close()
        finally:
            con.close()
        os.chmod(str(out), mode)
        # read it back: the only thing that makes this a backup
        chk = sqlite3.connect("file:%s?mode=ro" % out, uri=True)
        try:
            ok = chk.execute("PRAGMA integrity_check").fetchone()[0]
            n = None
            try:
                n = chk.execute("SELECT COUNT(*) FROM %s"
                                % ("labels" if name.startswith("labels") else "users")
                                ).fetchone()[0]
            except sqlite3.Error:
                pass
        finally:
            chk.close()
        if ok != "ok":
            failed.append("%s: integrity_check said %r" % (name, ok))
        report["files"].append({"name": name, "path": str(out),
                                "bytes": os.path.getsize(str(out)),
                                "integrity_check": ok, "rows": n,
                                "mode": oct(mode)})

    # the journal is the replay log; it is small and it is what recover-journal
    # reads, so it travels with the database rather than beside it
    if cfg.journal_path and os.path.exists(str(cfg.journal_path)):
        import shutil as _sh
        jdst = dest / os.path.basename(str(cfg.journal_path))
        _sh.copy2(str(cfg.journal_path), str(jdst))
        os.chmod(str(jdst), 0o640)
        report["files"].append({"name": jdst.name, "path": str(jdst),
                                "bytes": os.path.getsize(str(jdst))})

    report["ok"] = not failed
    report["restore"] = (
        "stop the server, then: cp %s/labels.sqlite %s  (and accounts.sqlite "
        "to %s). Both are standalone files; there is no -wal to carry."
        % (dest, cfg.db_path, cfg.accounts_db))
    print(json.dumps(report, indent=2))
    if failed:
        raise SystemExit("; ".join(failed))
    print("\nThis directory is 0700 and sits on the same disk as the original.\n"
          "A backup that dies with the machine it is protecting is not one:\n"
          "copy it somewhere else, and keep that copy as protected as this is.")


def cmd_audit_passwords(a):
    """Which accounts would fail today's password policy.

    A stored hash does not say how long the password behind it is, so the only
    honest answers are: whether the *hash* is current, and whether the password
    is one of the guesses this policy now refuses. The second is answered the
    only way it can be -- by deriving the candidates against that account's own
    salt -- which is why it is a deliberate command and not something a request
    can trigger.

    Run it against your own dashboard. It reads accounts.sqlite and writes
    nothing.
    """
    from catreview.accounts import (COMMON_PASSWORDS, PASSWORD_MIN,
                                    needs_rehash, password_problem, verify_hash)
    store = _accounts(a)
    users = store.list_users()
    print("%d account(s) in %s\n" % (len(users), _cfg(a).accounts_db))
    # the guesses worth spending a scrypt derivation on, per account
    seeds = sorted(COMMON_PASSWORDS)
    weak_found = []
    for u in users:
        name = u["username"]
        cands = list(seeds)
        for pat in ("%s", "%s123", "%s1234", "%s2025", "%s2026", "%s!", "%s.",
                    "%s%s"):
            try:
                cands.append(pat % ((name,) * pat.count("%s")))
            except TypeError:
                pass
        cands += ["catreview", "streetcats", "changeme", "letmein",
                  "catreview2026", "streetcats2026"]
        hit = None
        for c in cands:
            if verify_hash(u["pw_hash"], c):
                hit = c
                break
        stale = needs_rehash(u["pw_hash"])
        algo = (u["pw_hash"] or "").split("$")[0]
        flags = []
        if hit:
            flags.append("GUESSED: the password is a known-weak one")
            weak_found.append(name)
        if stale:
            flags.append("hash parameters are behind current_params()")
        if u["role"] in ("owner", "admin"):
            flags.append("administrator: no second factor is available")
        print("  %-20s %-7s %-9s %s" % (name, u["role"],
                                        "active" if u["active"] else "disabled", algo))
        for f in flags:
            print("      ! %s" % f)
        if not flags:
            print("      no weakness found by this check")
    print("""
What this check can and cannot say:
  * It CANNOT tell you the length of an existing password. If an account was
    created when the minimum was 10, it may still be a 10-character password;
    the only way to bring it under the %d-character rule is to change it.
  * A password is re-checked against the policy only when it is next set, so
    `run_dashboard.py passwd <name>` is what applies the new rules to an
    existing account.""" % PASSWORD_MIN)
    if weak_found:
        raise SystemExit("weak password(s) found: %s" % ", ".join(weak_found))


def cmd_selftest(a):
    from tools.selftest import run
    raise SystemExit(0 if run(root=a.root, keep=a.keep, bind_port=a.bind_port) else 1)


def main(argv=None):
    p = argparse.ArgumentParser(prog="run_dashboard.py", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None, help="project root (default $CATDASH_ROOT or "
                                                "the checkout this script is in)")
    p.add_argument("--db", default=None, help="override labels.sqlite path")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=None)
    s.add_argument("--cache", default=None)
    s.add_argument("--annotator", default=os.environ.get("USER", "anon"))
    s.add_argument("--no-import", action="store_true")
    s.set_defaults(func=cmd_serve)

    s = sub.add_parser("import-queue")
    s.add_argument("--queue", default=None)
    s.set_defaults(func=cmd_import)

    s = sub.add_parser("export")
    s.add_argument("--date", default=None, help="YYYYMMDD (default: today, UTC)")
    s.add_argument("--val-frac", type=float, default=0.2)
    s.add_argument("--queue", default=None)
    s.add_argument("--out-dir", default=None)
    s.add_argument("--copy-images", action="store_true",
                   help="copy frames/crops instead of symlinking them")
    s.set_defaults(func=cmd_export)

    s = sub.add_parser("stats"); s.add_argument("--queue", default=None)
    s.set_defaults(func=cmd_stats)

    s = sub.add_parser("recover-journal"); s.add_argument("--journal", default=None)
    s.set_defaults(func=cmd_recover)

    s = sub.add_parser("useradd")
    s.add_argument("username")
    s.add_argument("--role", default="member", choices=("owner", "admin", "member"))
    s.set_defaults(func=cmd_useradd)

    s = sub.add_parser("passwd"); s.add_argument("username")
    s.set_defaults(func=cmd_passwd)

    s = sub.add_parser("users"); s.set_defaults(func=cmd_users)

    s = sub.add_parser("seed-admin", help="create an account from an existing hash")
    s.add_argument("username")
    s.add_argument("--role", default="admin", choices=("owner", "admin", "member"))
    s.add_argument("--hash", default=None, help="an encoded password hash")
    s.add_argument("--from-db", default=None,
                   help="read the hash out of another dashboard's accounts database")
    s.add_argument("--from-user", default=None,
                   help="the username in that database, if it differs")
    s.set_defaults(func=cmd_seed_admin)

    s = sub.add_parser("backfill-coords",
                       help="fill tasks.lon/lat from the Mapillary metadata")
    s.add_argument("--meta", default=None,
                   help="ga_meta.parquet (default <ROOT>/data/meta/ga_meta.parquet)")
    s.set_defaults(func=cmd_backfill_coords)

    s = sub.add_parser("jobs", help="list, follow or stop background jobs")
    s.add_argument("--limit", type=int, default=20)
    s.add_argument("--verbose", action="store_true", help="also print each argv")
    s.add_argument("--log", default=None, metavar="JOB", help="print a job's log")
    s.add_argument("--cancel", default=None, metavar="JOB", help="stop a running job")
    s.add_argument("--forget", default=None, metavar="JOB",
                   help="delete a finished job's record and log")
    s.set_defaults(func=cmd_jobs)

    s = sub.add_parser("build-detect",
                       help="a detection dataset from the reviewed crops")
    s.add_argument("--val-frac", type=float, default=0.2)
    s.add_argument("--workers", type=int, default=None)
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(func=cmd_build_detect)

    s = sub.add_parser("backup", help="verified copy of both databases")
    s.add_argument("--out", default=None, help="directory (default <ROOT>/backups)")
    s.set_defaults(func=cmd_backup)

    s = sub.add_parser("audit-passwords",
                       help="which accounts fail today's password policy")
    s.set_defaults(func=cmd_audit_passwords)

    s = sub.add_parser("selftest")
    s.add_argument("--keep", action="store_true")
    s.add_argument("--bind-port", type=int, default=None,
                   help="also bind a live server on this port and hit /healthz")
    s.set_defaults(func=cmd_selftest)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
