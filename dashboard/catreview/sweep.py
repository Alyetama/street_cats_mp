"""The cat detector sweep, read off disk, for the Sweep tab.

tools/catsweep/catsweep.py runs the dog repo's sweep.py against a store in
this repo, data/sweep/ (cfg.sweep_dir), and that store has the dog sweep's
layout:

  catsweep.json                       what the sweep runs (catsweep.py init)
  worklist/gen=0001/_dirs.json        the frame plan: {cell, drive, region, root, n_ids}
  status.json                         rewritten every 5 s by a running sweep
  runs/gen=0001/run_*.json            one manifest per run (which engine)
  shards/gen=0001/region=R/cell=C/drive=D/sNNNNN.pA_B.{img,det}.parquet
  gate/plan.json, gate-*.parquet      the cat gate stage, once it is planned

Before the first run only the plan exists, and the page draws from it: the
totals per drive and per region are the sums of n_ids, which are exactly the
denominators status.json publishes once the sweep starts.

Cats are counted at the detector's own count threshold (catsweep.json
detector.count_conf, the val F1-max 0.4727), never at the store's 0.05 floor.
Those counts come from the shard footers' columns: img.max_conf for frames
and det.conf for boxes. They are read incrementally and cached by file mtime,
and the work done per request is bounded (SCAN_BUDGET_S) so a cold cache
fills over a few polls instead of stalling one.

A second detector generation sweeps the same worklist into a store of its
own beside it, data/sweep_<name>/ (tools/catsweep/catsweep_trial.py), with
the same layout. stores() lists them; the page shows one at a time, and opens
on the one a sweep is writing.

Never imports torch or ultralytics; pyarrow is imported lazily. No path
under data/sweep or a drive root is ever sent to the browser: drives,
regions and cells are labels, and a crop is asked for by a key the server
issued.
"""
import hashlib
import json
import os
import random
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path

GEN = 1
FRESH_S = 120            # status.json older than this is not a running sweep
SCAN_BUDGET_S = 1.5      # most time one request spends reading new shard footers
LIST_TTL_S = 10.0        # how long a listing of the shard tree is reused
RECENT_FILES = 40        # newest det shards the live-detections strip looks at
RECENT_N = 24            # tiles offered to the page
KEYS_MAX = 4096          # crop keys remembered, newest first out last (every viewer shares them)
SAVE_EVERY_S = 300.0     # a store whose shards keep changing has its counts written at most this often
DISK_V = 1               # layout of the counts file; another number is ignored and rewritten

_lock = threading.Lock()


def _fresh_cache(root=None):
    return {"files": {}, "listing": None, "listed_at": 0.0, "plan": None, "plan_mtime": None,
            "root": root, "thr": None, "distinct": None,
            "disk": None, "dirty": False, "saved_at": 0.0}


_cache = _fresh_cache()     # the store being read; _use() swaps it, under _lock
_caches = {}                # one per store, so two viewers on two stores do not evict each other
_keys = OrderedDict()       # crop keys recent() issued, every store


def _use(store, cache_dir=None):
    """Point the module's cache at this store's. Call with _lock held.

    The first time a store is seen its counts are read back from the file
    the last process left in cache_dir, so a restart does not read every
    shard of a finished sweep again."""
    global _cache
    key = str(store)
    if key not in _caches:
        _cache = _caches[key] = _fresh_cache(key)
        if cache_dir:
            name = hashlib.sha256(os.path.realpath(key).encode()).hexdigest()[:16] + ".npz"
            _cache["disk"] = str(Path(cache_dir) / "sweep_counts" / name)
            _load_disk()
    _cache = _caches[key]


# ---------------- the counts, kept across a restart ----------------
#
# _scan and _gate hold, per shard, its mtime and what was counted in it. In
# memory only, that is seventeen thousand parquet reads per store after every
# restart, spread over several requests. The same entries are written to one
# file per store and read back on first use. A loaded entry is trusted exactly
# as far as one in memory: _scan and _gate keep it only while the shard is
# still there with the same mtime, and a changed count threshold drops them
# all. The file holds numbers and names relative to the store, no pickle; one
# that cannot be read, or is another store's or another layout's, is ignored.

def _pack(arrs):
    """One flat uint64 array and the offsets of each piece in it."""
    import numpy as np
    off = np.zeros(len(arrs) + 1, dtype=np.int64)
    if arrs:
        off[1:] = np.cumsum([len(a) for a in arrs])
    flat = np.concatenate(arrs) if off[-1] else np.zeros(0, dtype=np.uint64)
    return np.asarray(flat, dtype=np.uint64), off


def _unpack(flat, off, n):
    if len(off) != n + 1 or off[0] != 0 or off[-1] != len(flat) or (off[1:] < off[:-1]).any():
        raise ValueError("offsets do not fit")
    return [flat[off[i]:off[i + 1]] for i in range(n)]


def _load_disk():
    c = _cache
    try:
        import numpy as np
        with np.load(c["disk"], allow_pickle=False) as z:
            meta = json.loads(str(z["meta"][()]))
            if meta.get("v") != DISK_V or meta.get("store") != c["root"]:
                return
            names, n_img = meta["files"], int(meta["n_img"])
            mts, rows, boxes = z["f_mt"], z["f_rows"], z["f_boxes"]
            if not (len(names) == len(mts) == len(rows) == len(boxes) == len(meta["regions"])
                    == len(meta["drives"])) or not 0 <= n_img <= len(names):
                return
            ids = _unpack(z["ids"], z["ids_off"], n_img)
            files = {}
            for i, name in enumerate(names):
                img = i < n_img
                files[os.path.join(c["root"], name)] = (
                    float(mts[i]), "img" if img else "det", ids[i] if img else None,
                    int(rows[i]), int(boxes[i]), meta["regions"][i], meta["drives"][i])
            gnames, gmt = meta["gate"], z["g_mt"]
            if len(gnames) != len(gmt):
                return
            parts = [_unpack(z["g%d" % k], z["g%d_off" % k], len(gnames)) for k in (1, 2, 3, 4)]
            gate = {os.path.join(c["root"], "gate", name): (float(gmt[i]),) + tuple(x[i] for x in parts)
                    for i, name in enumerate(gnames)}
            thr = meta.get("thr")
            # the distinct counts of exactly these entries: _scan and _gate
            # work them out again as soon as one entry differs
            distinct = tuple(int(x) for x in meta["distinct"])
            gate_distinct = tuple(int(x) for x in meta["gate_distinct"])
            if len(distinct) != 2 or len(gate_distinct) != 4:
                return
    except Exception:  # noqa: BLE001 -- no file yet, or one cut short: count from the shards
        return
    c["files"], c["thr"], c["distinct"] = files, thr, distinct
    c["gate_files"], c["gate_distinct"] = gate, gate_distinct
    c["saved_at"] = time.time()


def _save_disk(partial):
    """Write the counts once the scan has caught up and something changed.
    A disk that is full, or a cache folder that cannot be written, costs the
    next restart its head start and nothing else."""
    c = _cache
    now = time.time()
    if not c.get("disk") or not c.get("dirty") or partial or now - c["saved_at"] < SAVE_EVERY_S:
        return
    import numpy as np
    root, files, gate = c["root"], c["files"], c.get("gate_files") or {}
    order = ([p for p in files if files[p][1] == "img"] + [p for p in files if files[p][1] != "img"])
    n_img = sum(1 for p in order if files[p][1] == "img")
    gorder = sorted(gate)
    meta = {"v": DISK_V, "store": root, "thr": c["thr"], "n_img": n_img,
            "files": [os.path.relpath(p, root) for p in order],
            "regions": [files[p][5] for p in order], "drives": [files[p][6] for p in order],
            "gate": [os.path.basename(p) for p in gorder],
            # no gate stage yet: no gate entries, and nothing distinct among none
            "distinct": list(c["distinct"]),
            "gate_distinct": list(c.get("gate_distinct") or (0, 0, 0, 0))}
    out = {"meta": np.array(json.dumps(meta)),
           "f_mt": np.array([files[p][0] for p in order], dtype=np.float64),
           "f_rows": np.array([files[p][3] for p in order], dtype=np.int64),
           "f_boxes": np.array([files[p][4] for p in order], dtype=np.int64),
           "g_mt": np.array([gate[p][0] for p in gorder], dtype=np.float64)}
    out["ids"], out["ids_off"] = _pack([files[p][2] for p in order[:n_img]])
    for k in (1, 2, 3, 4):
        out["g%d" % k], out["g%d_off" % k] = _pack([gate[p][k] for p in gorder])
    tmp = "%s.%d.tmp" % (c["disk"], os.getpid())
    c["saved_at"] = now            # a failed write is not tried again on every request
    try:
        os.makedirs(os.path.dirname(c["disk"]), mode=0o750, exist_ok=True)
        with open(tmp, "wb") as fh:
            np.savez(fh, **out)
        os.replace(tmp, c["disk"])
        c["dirty"] = False
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass


_SCRIPTS = ("catsweep.py", "catsweep_trial.py")     # both end in catsweep.main(["run", ...])


def _is_sweep_script(a):
    return any(a == n or a.endswith("/" + n) for n in _SCRIPTS)


def stores(cfg):
    """[{key, dir, label, title, sample}] of the sweep stores under data/:
    data/sweep ("main") first, then every data/sweep_<name>/ that has a
    catsweep.json. The label is the detector's generation, read from its name
    (catdet_v2_... -> "Gen 2"), or the folder's name when it has none."""
    main = Path(cfg.sweep_dir)
    full = ((_read_json(main / "catsweep.json") or {}).get("worklist") or {}).get("n_images")
    found = [("main", main)]
    try:
        names = sorted(os.listdir(main.parent))
    except OSError:
        names = []
    for n in names:
        if n.startswith(main.name + "_") and (main.parent / n / "catsweep.json").is_file():
            found.append((n[len(main.name) + 1:], main.parent / n))
    out = []
    for key, d in found:
        prov = _read_json(d / "catsweep.json") or {}
        name = str((prov.get("detector") or {}).get("name") or "")
        m = re.search(r"_v(\d+)(?:_|$|\s)", name)
        n_img = (prov.get("worklist") or {}).get("n_images")
        sample = bool(full and n_img and n_img < full)
        label = ("Gen %s" % m.group(1)) if m else key
        if sample:
            label += " · %s-frame sample" % f"{n_img:,}"
        out.append({"key": key, "dir": d, "label": label, "title": name or key, "sample": sample})
    return out


def _pick(cfg, key):
    """(store row, every row, {dir: pids}). No key, or one that is not a
    store: the store a sweep is writing now (a full sweep before a sample),
    else data/sweep."""
    rows = stores(cfg)
    live = _all_pids()
    for r in rows:
        r["pids"] = live.get(os.path.realpath(str(r["dir"])), [])
    for r in rows:
        if key and r["key"] == key:
            return r, rows
    busy = sorted((r for r in rows if r["pids"]), key=lambda r: r["sample"])
    return (busy[0] if busy else rows[0]), rows


def _read_json(p):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _gen_dir(store):
    return Path(store) / "worklist" / ("gen=%04d" % GEN)


def _plan(store):
    """{total, pairs, cells, shards, drives{d: n}, regions{r: n}} from the
    frozen worklist, plus the server-side root of every (cell, drive)."""
    p = _gen_dir(store) / "_dirs.json"
    try:
        mt = p.stat().st_mtime
    except OSError:
        return None, {}
    if _cache["plan"] is not None and _cache["plan_mtime"] == mt:
        return _cache["plan"]
    dirs = _read_json(p) or []
    meta = _read_json(_gen_dir(store) / "_meta.json") or {}
    drives, regions, roots, cells = {}, {}, {}, set()
    for d in dirs:
        n = int(d.get("n_ids") or 0)
        drives[d["drive"]] = drives.get(d["drive"], 0) + n
        regions[d["region"]] = regions.get(d["region"], 0) + n
        roots[(d["cell"], d["drive"])] = d.get("root")
        cells.add(d["cell"])
    plan = {"total": sum(drives.values()), "pairs": len(dirs), "cells": len(cells),
            "shards": meta.get("n_shards"), "drives": drives, "regions": regions,
            "sha256": (meta.get("sha256") or "")[:12]}
    _cache["plan"], _cache["plan_mtime"] = (plan, roots), mt
    return plan, roots


def _list_shards(store):
    """[(path, kind, mtime, region, cell, drive)] of every committed shard
    part, reused for LIST_TTL_S. A directory that vanishes mid-walk (a cell
    being compacted) is skipped, not fatal."""
    now = time.time()
    if _cache["listing"] is not None and now - _cache["listed_at"] < LIST_TTL_S:
        return _cache["listing"]
    out = []

    def dirs(path, prefix):
        try:
            return [e for e in os.scandir(path) if e.name.startswith(prefix) and e.is_dir()]
        except OSError:
            return []
    for r in dirs(Path(store) / "shards" / ("gen=%04d" % GEN), "region="):
        for c in dirs(r.path, "cell="):
            for d in dirs(c.path, "drive="):
                try:
                    ents = list(os.scandir(d.path))
                except OSError:
                    continue
                for f in ents:
                    n = f.name
                    if n.endswith(".img.parquet"):
                        kind = "img"
                    elif n.endswith(".det.parquet"):
                        kind = "det"
                    else:
                        continue
                    try:
                        mt = f.stat().st_mtime
                    except OSError:
                        continue
                    out.append((f.path, kind, mt, r.name[7:], c.name[5:], d.name[6:]))
    _cache["listing"], _cache["listed_at"] = out, now
    return out


def _scan(listing, thr):
    """Bring the per-file counts up to date within SCAN_BUDGET_S.

    img parts give the frame rows read (error rows included: a finished
    sweep has exactly one row per worklist position) and the image ids with
    max_conf >= thr; det parts give the boxes >= thr. A changed threshold
    drops every cached entry, so a partial count is never a mix of two
    thresholds."""
    import numpy as np
    if _cache["thr"] != thr:
        _cache["files"], _cache["thr"], _cache["distinct"] = {}, thr, None
    files = _cache["files"]
    live = set()
    t0 = time.time()
    pending = 0
    changed = False
    for path, kind, mt, region, _cell, drive in listing:
        live.add(path)
        got = files.get(path)
        if got is not None and got[0] == mt:
            continue
        if time.time() - t0 > SCAN_BUDGET_S:
            pending += 1
            continue
        try:
            import pyarrow.parquet as pq
            if kind == "img":
                t = pq.read_table(path, columns=["image_id", "max_conf"])
                mc = t.column("max_conf").to_numpy(zero_copy_only=False)
                ids = t.column("image_id").to_numpy(zero_copy_only=False)
                hit = np.isfinite(mc.astype("float64")) & (mc >= thr)
                files[path] = (mt, kind, np.asarray(ids[hit], dtype=np.uint64), t.num_rows, 0,
                               region, drive)
            else:
                t = pq.read_table(path, columns=["conf"])
                c = t.column("conf").to_numpy(zero_copy_only=False)
                files[path] = (mt, kind, None, t.num_rows, int((c >= thr).sum()), region, drive)
            changed = True
        except Exception:  # noqa: BLE001 -- a part being replaced mid-read
            pending += 1
    for p in list(files):
        if p not in live:
            del files[p]
            changed = True
    if changed:
        _cache["dirty"] = True
    if changed or _cache["distinct"] is None:
        arrs = [x[2] for x in files.values() if x[1] == "img" and len(x[2])]
        hit_rows = sum(len(a) for a in arrs)
        # one image can sit in two cells (the harvest's twins): count ids once
        uniq = int(len(np.unique(np.concatenate(arrs)))) if arrs else 0
        _cache["distinct"] = (hit_rows, uniq)
    hit_rows, uniq = _cache["distinct"]
    nf = sum(x[3] for x in files.values() if x[1] == "img")
    nb = sum(x[3] for x in files.values() if x[1] == "det")
    bx = sum(x[4] for x in files.values() if x[1] == "det")
    # rows per drive and per region, from the store itself: status.json's
    # per-drive totals count a drive left out by --drives as done, and its
    # region percentages are rounded to 0.1
    by_drive, by_region = {}, {}
    for x in files.values():
        if x[1] == "img":
            by_drive[x[6]] = by_drive.get(x[6], 0) + x[3]
            by_region[x[5]] = by_region.get(x[5], 0) + x[3]
    return {"thr": thr, "frames_hit": uniq, "frame_rows_hit": hit_rows, "boxes_hit": bx,
            "rows_by_drive": by_drive, "rows_by_region": by_region,
            "frames_read": nf, "boxes_read": nb, "files_read": len(listing) - pending,
            "files_total": len(listing), "partial": pending > 0}


def _status(store):
    st = _read_json(Path(store) / "status.json")
    if not isinstance(st, dict):
        return None, None, False
    age = max(0.0, time.time() - float(st.get("ts") or 0))
    fresh = age <= FRESH_S and st.get("state") == "running"
    keep = ("run_id", "gen", "state", "started_at", "updated_at", "imgs_done", "imgs_total",
            "run_imgs_done", "img_per_sec", "eta_s", "drives", "regions", "positives",
            "run_positives", "positive_rate", "boxes_total", "boxes_per_img", "gpu",
            "errors", "last_error", "publish_errors")
    out = {k: st.get(k) for k in keep if k in st}
    return out, round(age, 1), fresh


def _strip_rates(status):
    """A sweep that is not running has no rate, no ETA and no GPU."""
    status.pop("eta_s", None)
    status.pop("gpu", None)
    status.pop("img_per_sec", None)
    for d in (status.get("drives") or {}).values():
        if isinstance(d, dict):
            for k in ("rate", "queue_depth", "stalled"):
                d.pop(k, None)


def _store_of(pid, argv):
    """The store a `catsweep.py run` process writes: its CATSWEEP_STORE, or
    data/sweep of the repo its catsweep.py lives in."""
    env = {}
    try:
        with open("/proc/%d/environ" % pid, "rb") as fh:
            for kv in fh.read().split(b"\0"):
                k, _, v = kv.partition(b"=")
                env[k.decode("utf-8", "replace")] = v.decode("utf-8", "replace")
    except OSError:
        return None
    if env.get("CATSWEEP_STORE"):
        return os.path.realpath(env["CATSWEEP_STORE"])
    script = next(a for a in argv[1:] if _is_sweep_script(a))
    try:
        cwd = os.readlink("/proc/%d/cwd" % pid)
    except OSError:
        return None
    full = os.path.realpath(os.path.join(cwd, script))
    return os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(full))), "data", "sweep")


def _all_pids():
    """{store: [pid]} of every `<python> .../catsweep.py run ...` (or
    catsweep_trial.py run) process, by the store it writes -- a sweep against
    another CATSWEEP_STORE is not this store's sweep."""
    out = {}
    try:
        ents = os.listdir("/proc")
    except OSError:
        return out
    for d in ents:
        if not d.isdigit():
            continue
        try:
            with open("/proc/%s/cmdline" % d, "rb") as fh:
                argv = [a for a in fh.read().decode("utf-8", "replace").split("\0") if a]
        except OSError:
            continue
        if len(argv) < 3 or "python" not in os.path.basename(argv[0]):
            continue
        if not (any(_is_sweep_script(a) for a in argv[1:]) and "run" in argv[1:]):
            continue
        st = _store_of(int(d), argv)
        if st is not None:
            out.setdefault(os.path.realpath(st), []).append(int(d))
    return {k: sorted(v) for k, v in out.items()}


def _pids(store):
    return _all_pids().get(os.path.realpath(str(store)), [])


def _runs(store):
    """(newest 8 manifests, newest first; how many there are). Sorted by the
    manifest's own start epoch -- run ids wrap every 18 h and are not padded."""
    d = Path(store) / "runs" / ("gen=%04d" % GEN)
    try:
        names = [p for p in os.listdir(d) if p.startswith("run_") and p.endswith(".json")]
    except OSError:
        names = []
    rows = []
    for n in names:
        m = _read_json(d / n) or {}
        mod = m.get("model") or {}
        rows.append({"run_id": m.get("run_id"), "started": m.get("run_started"),
                     "epoch": m.get("run_started_epoch") or 0,
                     "engine": os.path.basename(str(mod.get("engine") or "")) or None,
                     "sha8": mod.get("sha8")})
    rows.sort(key=lambda r: r["epoch"], reverse=True)
    return rows[:8], len(rows)


def _pid_runs(pid, script):
    try:
        with open("/proc/%d/cmdline" % int(pid), "rb") as fh:
            argv = fh.read().decode("utf-8", "replace").split("\0")
    except (OSError, ValueError, TypeError):
        return False
    return any(a == script or a.endswith("/" + script) for a in argv)


def _gate(store):
    """The cat gate stage (tools/catsweep/catgate_sweep.py): its plan, and
    counts from its shards -- distinct boxes judged, distinct cat boxes and
    cat frames, errors -- read once per shard (cached by mtime), the
    distinct counts recomputed only when a shard changed."""
    import numpy as np
    g = Path(store) / "gate"
    plan = _read_json(g / "plan.json")
    if not isinstance(plan, dict):
        return {"planned": False}
    cache = _cache.setdefault("gate_files", {})
    live, changed = set(), False
    try:
        names = sorted(p for p in os.listdir(g) if p.startswith("gate-") and p.endswith(".parquet"))
    except OSError:
        names = []
    for n in names:
        p = str(g / n)
        live.add(p)
        try:
            mt = os.stat(p).st_mtime
        except OSError:
            continue
        got = cache.get(p)
        if got is None or got[0] != mt:
            try:
                import pyarrow.parquet as pq
                t = pq.read_table(p, columns=["image_id", "det_idx", "label"])
                lab = np.array(t.column("label").to_pylist(), object)
                ids = t.column("image_id").to_numpy(zero_copy_only=False).astype(np.uint64)
                keys = ids * np.uint64(256) + t.column("det_idx").to_numpy(zero_copy_only=False).astype(np.uint64)
                cache[p] = (mt, keys, keys[lab == "cat"], ids[lab == "cat"],
                            keys[np.isin(lab, ["error", "skipped"])])
                changed = True
            except Exception:  # noqa: BLE001 -- a shard being renamed into place
                continue
    for p in list(cache):
        if p not in live:
            del cache[p]
            changed = True
    if changed:
        _cache["dirty"] = True
    if changed or _cache.get("gate_distinct") is None:
        def uniq(k):
            arrs = [v[k] for v in cache.values() if len(v[k])]
            return int(len(np.unique(np.concatenate(arrs)))) if arrs else 0
        _cache["gate_distinct"] = (uniq(1), uniq(2), uniq(3), uniq(4))
    judged, cats, cat_frames, errors = _cache["gate_distinct"]
    rows = int(plan.get("rows") or 0)
    beat = _read_json(g / "progress.json") or {}
    age = time.time() - float(beat.get("updated") or 0) if beat else None
    alive = bool(beat.get("pid")) and _pid_runs(beat["pid"], "catgate_sweep.py")
    if beat.get("state") == "running" and alive:
        state = "running" if age <= FRESH_S else "stalled"
    elif beat.get("state") == "running":
        state = "died"
    elif rows and judged >= rows:
        state = "complete"
    else:
        state = "stopped" if beat else "planned"
    running = state == "running"
    return {"planned": True, "state": state, "rows": rows, "images": plan.get("images"), "shards": len(names),
            "done": min(judged, rows) if rows else judged, "judged": judged, "cats": cats,
            "cat_frames": cat_frames, "errors": errors,
            "pct": round(100.0 * min(judged, rows) / rows, 2) if rows else 0.0,
            "created": plan.get("created"), "partial": bool(plan.get("partial")),
            "sweep_rows": plan.get("sweep_rows"), "worklist_total": plan.get("worklist_total"),
            "threshold": plan.get("threshold"), "age_s": round(age, 1) if age is not None else None,
            "unreadable": beat.get("unreadable"),
            "running": running, "img_s": beat.get("img_s") if running else None,
            "box_s": beat.get("box_s") if running else None}


def commands(cfg, local):
    py = (local or {}).get("sweep_python") or "<yolo env python>"
    dino = (_read_json(Path(cfg.root) / "data" / "gate" / "catgate_cv_local.json") or {}).get(
        "dino_python") or "<dino env python>"
    cd = "cd %s && " % cfg.root
    return {"init": cd + "python tools/catsweep/catsweep.py init",
            "run": cd + "%s tools/catsweep/catsweep.py run" % py,
            "status": cd + "python tools/catsweep/catsweep.py status",
            "gate_plan": cd + "%s tools/catsweep/catgate_sweep.py plan" % dino,
            "gate_run": cd + "%s tools/catsweep/catgate_sweep.py run" % dino,
            "gate_status": cd + "%s tools/catsweep/catgate_sweep.py status" % dino}


def page_commands(cfg):
    """[(name, command, what it does)] for the page's terminal panel."""
    c = commands(cfg, _read_json(Path(cfg.sweep_dir) / "catsweep_local.json"))
    return [("init", c["init"], "Once, before the first run: copies the dog sweep's worklist into "
                                "data/sweep, re-hashes it, and pins the engine (catsweep.json)."),
            ("run", c["run"], "Starts or resumes the sweep under the dog sweep's interpreter. "
                              "Run it in tmux; it takes days. Extra flags go to sweep.py run "
                              "(--max-images N for a trial, --drives, --readers DRIVE=N)."),
            ("status", c["status"], "One line from status.json, for a terminal."),
            ("gate plan", c["gate_plan"], "After the sweep: lists every detector hit for the cat gate "
                                          "(--partial plans over what is committed so far)."),
            ("gate run", c["gate_run"], "Judges the planned hits with the DINOv3 cat gate; resumable, "
                                        "never judges a box twice. A few hours, on the GPU."),
            ("gate status", c["gate_status"], "One line: planned, judged, cats.")]


def _state(plan, status, fresh, pids, counts):
    """running   a process for this store, and a status.json it refreshed
    starting  a process for this store, status.json not (yet) fresh
    died      status.json still says running, and no process: killed, crashed
    complete  the store holds one row per worklist position
    stopped   a clean stop short of complete
    planned   a worklist, no run yet
    not_initialized"""
    if pids:
        return "running" if fresh else "starting"
    if status and status.get("state") == "running":
        return "died"
    if plan and plan.get("total") and not counts["partial"] and counts["frames_read"] >= plan["total"]:
        return "complete"
    if status:
        return "stopped"
    return "planned" if plan else "not_initialized"


def overview(cfg, key=None):
    row, rows = _pick(cfg, key)
    store = Path(row["dir"])
    with _lock:
        _use(store, cfg.cache_dir)
        prov = _read_json(store / "catsweep.json")
        local = _read_json(store / "catsweep_local.json")
        plan, _ = _plan(store)
        status, age, fresh = _status(store)
        det = (prov or {}).get("detector") or {}
        thr = float(det.get("count_conf") or 0.4727)
        counts = _scan(_list_shards(store), thr)
        gate = _gate(store)
        _save_disk(counts["partial"])
    pids = row["pids"]
    state = _state(plan, status, fresh, pids, counts)
    running = state == "running"
    if status and not running:
        _strip_rates(status)
    runs, n_runs = _runs(store)
    return {
        "store": row["key"], "main": row["key"] == "main",
        "stores": [{"key": r["key"], "label": r["label"], "title": r["title"], "running": bool(r["pids"])}
                   for r in rows],
        "state": state, "live": running, "age_s": age, "pids": pids,
        "initialized": bool(prov and plan),
        "provenance": {
            "detector": det.get("name"), "engine": os.path.basename(str(det.get("engine") or "")) or None,
            "engine_sha8": (det.get("engine_sha256") or "")[:8] or None,
            "count_conf": thr, "store_conf": det.get("store_conf"),
            "gate": ((prov or {}).get("gate") or {}).get("name"),
            "gate_threshold": ((prov or {}).get("gate") or {}).get("threshold"),
            "created": (prov or {}).get("created")} if prov else None,
        "plan": plan, "status": status, "runs": runs, "runs_total": n_runs,
        "counts": counts,
        "gate": gate,
        "commands": commands(cfg, local),
    }


_MOVES = None


def _moved_root(cfg, cell, drive):
    global _MOVES
    if _MOVES is None:
        moves = {}
        try:
            import csv as _csv
            import json as _json
            with open(os.path.join(str(cfg.root), "data", "gate", "catgate_local.json")) as fh:
                dog = os.path.dirname(os.path.dirname(os.path.dirname(_json.load(fh)["dog_gate_store"])))
            with open(os.path.join(dog, "data", "photo_moves.csv"), newline="") as fh:
                for r in _csv.DictReader(fh):
                    new = (r.get("new_folder") or "").rstrip("/")
                    if new and os.path.isdir(new):
                        moves[(r["cell"], r["old_drive"])] = os.path.dirname(new)
        except (OSError, KeyError, ValueError):
            pass
        _MOVES = moves
    return _MOVES.get((cell, drive))


def frame_path(cfg, store, cell, drive, image_id):
    """Where a swept frame is now: the worklist's drive root for its (cell,
    drive), or the folder the photos were moved to since. None when the
    worklist does not name the pair. For the modules that serve a store's
    frames; the path never leaves the server."""
    with _lock:
        _use(store, cfg.cache_dir)
        _, roots = _plan(Path(store))
    root = _moved_root(cfg, cell, drive) or roots.get((cell, drive))
    if not root:
        return None
    return os.path.join(root, cell, "ground_animal_images", "%s.jpg" % image_id)


def recent(cfg, key=None, n=RECENT_N):
    """Detector hits (conf >= the count threshold) from the newest det
    parts, each with a key the crop route will accept. The key -> frame
    mapping stays here (a bounded LRU every viewer shares); the browser never
    sees a path."""
    row, _ = _pick(cfg, key)
    store = Path(row["dir"])
    with _lock:
        _use(store, cfg.cache_dir)
        prov = _read_json(store / "catsweep.json") or {}
        thr = float(((prov.get("detector") or {}).get("count_conf")) or 0.4727)
        _, roots = _plan(store)
        listing = [x for x in _list_shards(store) if x[1] == "det"]
    listing.sort(key=lambda x: x[2], reverse=True)
    rows, seen = [], set()
    try:
        import pyarrow.parquet as pq
    except ImportError:
        return {"thr": thr, "items": [], "files": 0}
    for path, _, mt, region, cell, drive in listing[:RECENT_FILES]:
        try:
            t = pq.read_table(path, columns=["image_id", "det_idx", "conf", "x1", "y1", "x2", "y2"]).to_pylist()
        except Exception:  # noqa: BLE001
            continue
        for r in t:
            if r["conf"] is None or r["conf"] < thr:
                continue
            twin = (r["image_id"], r["det_idx"])     # one image in two cells: show it once
            if twin in seen:
                continue
            seen.add(twin)
            rows.append((mt, region, cell, drive, r))
    random.shuffle(rows)
    items, keep = [], []
    for mt, region, cell, drive, r in rows:
        if len(items) >= n:
            break
        root = _moved_root(cfg, cell, drive) or roots.get((cell, drive))
        if not root:
            continue
        key = "%s~%s~%s~%s~%s" % (row["key"], cell, drive, r["image_id"], r["det_idx"])
        keep.append((key, {"cand_id": "sweep:" + key,
                           "frame_path": os.path.join(root, cell, "ground_animal_images",
                                                      "%s.jpg" % r["image_id"]),
                           "x1": r["x1"], "y1": r["y1"], "x2": r["x2"], "y2": r["y2"]}))
        items.append({"key": key, "image_id": str(r["image_id"]), "conf": round(float(r["conf"]), 3),
                      "region": region, "drive": drive, "age_s": round(time.time() - mt)})
    with _lock:
        keys = _keys
        for k, t in keep:
            keys[k] = t
            keys.move_to_end(k)
        while len(keys) > KEYS_MAX:
            keys.popitem(last=False)
    return {"thr": thr, "items": items, "files": min(len(listing), RECENT_FILES), "store": row["key"]}


def crop_task(key):
    """The task dict imaging.Renderer.crop takes, for a key recent() issued; None otherwise."""
    with _lock:
        t = _keys.get(key)
    return dict(t) if t else None
