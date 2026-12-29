#!/usr/bin/env python3
"""The cat gate over the cat sweep's detector hits: which hits are cats.

    <dino python> tools/catsweep/catgate_sweep.py plan [--partial]
    <dino python> tools/catsweep/catgate_sweep.py run [--workers 8] [--limit N]
                                                     [--gpu-cap PCT] [--gpu-mem-gb GB]
    <dino python> tools/catsweep/catgate_sweep.py status

`dino python` is data/gate/catgate_cv_local.json's dino_python (torch cu130 +
transformers + the cached DINOv3 weights + pyarrow). `run` re-runs itself
with LD_LIBRARY_PATH unset, as catsweep.py does.

The detector (tools/catsweep/catsweep.py) stores every box from conf 0.05 in
data/sweep. A *hit* is a box at the detector's count threshold (catsweep.json
detector.count_conf, 0.4727). On the open stream most hits are dogs and
livestock (the 2,000-frame trial: the gate kept 13 of 87), so a cat is a hit
the gate also passes: p_cat >= catsweep.json gate.threshold (0.538, the
DINOv3 gate's own inner-val threshold).

plan    every committed det part's hits, one row per (image_id, det_idx):
        an image the harvest filed in two cells (a twin) was swept twice with
        identical boxes, and is judged once, under its lowest (cell, drive).
        Refuses while the sweep is running or short of the worklist unless
        --partial; a later plan adds the hits committed since, and run never
        judges a box twice. -> gate/work.parquet + gate/plan.json
run     catgate_vit's production path, unchanged: parity check first (the
        model's 64 parity crops, re-cut from their frames, must reproduce
        their fit-time p), then per frame the gate_store decode (PIL, full
        resolution, no EXIF transpose), the gate rectangle, the q95 round
        trip, the letterbox, batches of exactly 32. Frames are read in plan
        order, interleaved across the drives. Writes gate/gate-NNNNN.parquet
        (<= 20,000 rows, tmp + fsync + rename) and gate/progress.json every
        5 s. Ctrl+C / SIGTERM: stops reading, scores what it has, writes it,
        exits; the next run resumes from the shards.
        On a shared GPU: --gpu-cap PCT idles after every batch so the GPU
        works at most PCT% of the time, and --gpu-mem-gb GB is a hard ceiling
        on the run's GPU memory (it refuses if the gate does not fit). The
        batch stays 32 either way: the scores do not change.
status  one line: planned, judged, cats.

gate-NNNNN.parquet: image_id uint64, det_idx uint8, cell, drive, region,
conf (detector) f32, p_cat f32 (null when not judged), label ('cat' |
'not_cat' | 'error' | 'skipped'), error (null | why), model (state sha256
first 12).
"""
import argparse
import fcntl
import json
import os
import signal
import sys
import time
from collections import OrderedDict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
STORE = Path(os.environ.get("CATSWEEP_STORE") or (REPO / "data" / "sweep"))
GEN = 1
SHARD_ROWS = 20000
BEAT_S = 5.0
FRESH_S = 120
# this many unreadable frames IN A ROW from one drive = the drive is gone:
# stop, rather than run on through its share of the plan
DEAD_DRIVE_RUN = 25


def gate_dir(a):
    g = Path(a.gate_dir) if getattr(a, "gate_dir", None) else STORE / "gate"
    if not g.is_absolute():
        raise SystemExit("--gate-dir must be absolute")
    return g


def read_json(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def write_json(p, doc):
    tmp = str(p) + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(doc, fh, indent=1)
        fh.write("\n")
    os.replace(tmp, p)


def provenance():
    prov = read_json(STORE / "catsweep.json")
    if not prov:
        raise SystemExit("no %s -- run catsweep.py init first" % (STORE / "catsweep.json"))
    det, gate = prov.get("detector") or {}, prov.get("gate") or {}
    if det.get("count_conf") is None or gate.get("threshold") is None or not gate.get("model_dir"):
        raise SystemExit("catsweep.json has no detector.count_conf / gate.threshold / gate.model_dir")
    return prov, float(det["count_conf"]), float(gate["threshold"]), REPO / gate["model_dir"]


def shard_parts(kind):
    """[(path, region, cell, drive)] of the store's committed `kind` parts."""
    out = []
    base = STORE / "shards" / ("gen=%04d" % GEN)

    def dirs(p, pre):
        try:
            return sorted((e for e in os.scandir(p) if e.name.startswith(pre) and e.is_dir()), key=lambda e: e.name)
        except OSError:
            return []
    suf = ".%s.parquet" % kind
    for r in dirs(base, "region="):
        for c in dirs(r.path, "cell="):
            for d in dirs(c.path, "drive="):
                try:
                    names = sorted(n for n in os.listdir(d.path) if n.endswith(suf))
                except OSError:
                    continue
                for n in names:
                    out.append((os.path.join(d.path, n), r.name[7:], c.name[5:], d.name[6:]))
    return out


def sweep_state():
    """(running, rows committed, worklist total)."""
    import pyarrow.parquet as pq
    st = read_json(STORE / "status.json") or {}
    running = st.get("state") == "running" and time.time() - float(st.get("ts") or 0) <= FRESH_S
    rows = 0
    for p, *_ in shard_parts("img"):
        try:
            rows += pq.ParquetFile(p).metadata.num_rows
        except Exception:  # noqa: BLE001 -- a part being replaced
            pass
    meta = read_json(STORE / "worklist" / ("gen=%04d" % GEN) / "_meta.json") or {}
    return running, rows, int(meta.get("n_images") or 0)


def judged_keys(g):
    """numpy uint64 keys (image_id * 256 + det_idx) of every row already in a
    gate shard, the shard paths, and the models that wrote them."""
    import numpy as np
    import pyarrow.parquet as pq
    keys, shards, models = [], sorted(g.glob("gate-*.parquet")), set()
    for p in shards:
        t = pq.read_table(p, columns=["image_id", "det_idx", "model"])
        keys.append(t.column("image_id").to_numpy().astype(np.uint64) * np.uint64(256)
                    + t.column("det_idx").to_numpy().astype(np.uint64))
        models.update(t.column("model").unique().to_pylist())
    return (np.concatenate(keys) if keys else np.zeros(0, np.uint64)), shards, models


def cmd_plan(a):
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    prov, thr, gthr, mdir = provenance()
    g = gate_dir(a)
    running, rows, total = sweep_state()
    if (running or rows < total) and not a.partial:
        raise SystemExit("the detector sweep is %s (%s of %s frames committed) -- pass --partial to plan "
                         "over what is committed now; a later plan adds the rest"
                         % ("running" if running else "not finished", f"{rows:,}", f"{total:,}"))
    dirs = read_json(STORE / "worklist" / ("gen=%04d" % GEN) / "_dirs.json") or []
    roots = {(d["cell"], d["drive"]): d["root"] for d in dirs}
    cols = {k: [] for k in ("image_id", "det_idx", "conf", "x1", "y1", "x2", "y2", "cell", "drive", "region")}
    parts = shard_parts("det")
    for i, (p, region, cell, drive) in enumerate(parts):
        try:
            t = pq.read_table(p, columns=["image_id", "det_idx", "conf", "x1", "y1", "x2", "y2"])
        except Exception as exc:  # noqa: BLE001
            raise SystemExit("cannot read %s: %s" % (p, exc))
        t = t.filter(pc.greater_equal(t.column("conf"), thr))
        n = t.num_rows
        if not n:
            continue
        for k in ("image_id", "det_idx", "conf", "x1", "y1", "x2", "y2"):
            cols[k].append(t.column(k).to_numpy())
        cols["cell"].append(np.full(n, cell, object))
        cols["drive"].append(np.full(n, drive, object))
        cols["region"].append(np.full(n, region, object))
        if (i + 1) % 2000 == 0:
            print("plan: %d / %d det parts read" % (i + 1, len(parts)), flush=True)
    if not cols["image_id"]:
        raise SystemExit("no detector hit at conf >= %.4f in %d det parts yet" % (thr, len(parts)))
    c = {k: np.concatenate(v) for k, v in cols.items()}
    n_raw = len(c["image_id"])
    # twins: one (image_id, det_idx) judged once, under its lowest (cell, drive)
    order = np.lexsort((c["drive"].astype(str), c["cell"].astype(str), c["det_idx"], c["image_id"]))
    c = {k: v[order] for k, v in c.items()}
    key = c["image_id"].astype(np.uint64) * np.uint64(256) + c["det_idx"].astype(np.uint64)
    first = np.ones(len(key), bool)
    first[1:] = key[1:] != key[:-1]
    c = {k: v[first] for k, v in c.items()}
    pairs = set(zip(c["cell"], c["drive"]))
    missing = sum(1 for ce, dr in pairs if (ce, dr) not in roots)
    if missing:
        raise SystemExit("%d (cell, drive) pairs of the store are not in the worklist" % missing)
    # the worklist's roots are where the frames were when it was frozen; a
    # cell the 2026 drive reorganisation moved is read from its new drive
    sys.path.insert(0, str(REPO / "tools" / "catgate"))
    import frame_moves
    now = {(ce, dr): frame_moves.pair_root(roots, ce, dr) or roots[(ce, dr)] for ce, dr in pairs}
    moved = sum(1 for k in pairs if now[k] != roots[k])
    gone = sorted(os.path.join(now[k], k[0]) for k in pairs
                  if not os.path.isdir(os.path.join(now[k], k[0], "ground_animal_images")))
    if gone:
        raise SystemExit("REFUSED: %d of the %d frame folders with hits cannot be listed -- a drive is not "
                         "mounted, or a cell moved and the table of moves does not have it%s. e.g. %s"
                         % (len(gone), len(pairs), "" if frame_moves.available()
                            else " (the dog repo's tools/photo_moves.py could not be loaded)", gone[:3]))
    where = np.array([now[(ce, dr)] for ce, dr in zip(c["cell"], c["drive"])], object)
    fp = np.array([os.path.join(ro, ce, "ground_animal_images", "%d.jpg" % iid)
                   for iid, ce, ro in zip(c["image_id"], c["cell"], where)], object)
    # frame order: by path within each drive, the drives interleaved, so the
    # reading is spread over the spindles the way the sweep spreads it. The
    # drive here is where the frame is NOW (its root), not the worklist's label
    by_drive = OrderedDict()
    for i in np.argsort(fp, kind="stable"):
        by_drive.setdefault(where[i], []).append(i)
    frames_of = {}
    for d, idx in by_drive.items():
        lst = []
        for i in idx:
            if not lst or fp[lst[-1][0]] != fp[i]:
                lst.append([i])
            else:
                lst[-1].append(i)
        frames_of[d] = lst
    seq = []
    lists = list(frames_of.values())
    for k in range(max(len(x) for x in lists)):
        for x in lists:
            if k < len(x):
                seq.extend(x[k])
    seq = np.array(seq)
    c = {k: v[seq] for k, v in c.items()}
    fp = fp[seq]
    g.mkdir(parents=True, exist_ok=True)
    tbl = pa.table({
        "image_id": pa.array(c["image_id"].astype(np.uint64)), "det_idx": pa.array(c["det_idx"].astype(np.uint8)),
        "conf": pa.array(c["conf"].astype(np.float32)),
        "x1": pa.array(c["x1"].astype(np.float32)), "y1": pa.array(c["y1"].astype(np.float32)),
        "x2": pa.array(c["x2"].astype(np.float32)), "y2": pa.array(c["y2"].astype(np.float32)),
        "cell": pa.array(c["cell"].astype(str)), "drive": pa.array(c["drive"].astype(str)),
        "region": pa.array(c["region"].astype(str)), "frame_path": pa.array(fp.astype(str))})
    tmp = g / "work.parquet.tmp"
    pq.write_table(tbl, tmp, compression="zstd")
    os.replace(tmp, g / "work.parquet")
    cfg = read_json(mdir / "config.json") or {}
    plan = {"gen": GEN, "rows": int(tbl.num_rows), "images": int(len(set(fp.tolist()))),
            "hit_rows_before_twins": int(n_raw), "shard_rows": SHARD_ROWS,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "partial": bool(running or rows < total),
            "sweep_rows": int(rows), "worklist_total": int(total), "count_conf": thr,
            "frame_folders": len(pairs), "frame_folders_moved": int(moved),
            "detector_engine_sha256": (prov.get("detector") or {}).get("engine_sha256"),
            "gate_model_dir": os.path.relpath(str(mdir), str(REPO)),
            "gate_state_sha256": cfg.get("state_sha256"), "threshold": gthr}
    write_json(g / "plan.json", plan)
    if moved:
        print("plan: %d of %d frame folders are read from the drive the reorganisation moved them to"
              % (moved, len(pairs)), flush=True)
    print("plan: %s hit boxes (%s before folding twins) in %s frames%s -> %s"
          % (f"{plan['rows']:,}", f"{n_raw:,}", f"{plan['images']:,}",
             " (PARTIAL: %s of %s frames swept)" % (f"{rows:,}", f"{total:,}") if plan["partial"] else "",
             g / "plan.json"))
    return 0


def gpu_pause(busy_s, cap):
    """Seconds to idle after the GPU worked `busy_s`, so that it works at
    most `cap` percent of the time (--gpu-cap). 0 without a cap; never over
    60 s, so a stall is not mistaken for a hang."""
    if not cap or cap >= 100 or busy_s <= 0:
        return 0.0
    return min(60.0, busy_s * (100.0 / max(1.0, float(cap)) - 1.0))


def cut_job(job):
    """One frame -> [(row index, uint8 array or None, error or None)].

    A frame that cannot be READ (OSError: missing, a dropped drive) comes
    back as 'unreadable: ...' and gets no verdict, so a later run retries
    it; one that was read but will not DECODE is 'undecodable: ...', a final
    verdict (the file itself is broken)."""
    import io
    from PIL import Image
    import catgate_vit as V
    src, items, res = job
    try:
        # the planned path or, if its cell moved since the plan, where it is now
        raw = V.frame_moves.read_bytes(src)
    except OSError as exc:
        return [(i, None, "unreadable: %s" % (exc.strerror or exc)) for i, *_ in items]
    try:
        # catgate_vit.open_frame's decode, from the bytes already read
        im = Image.open(io.BytesIO(raw))
        im.load()
        if im.mode != "RGB":
            im = im.convert("RGB")
    except Exception as exc:  # noqa: BLE001
        return [(i, None, "undecodable: %s" % str(exc)[:80]) for i, *_ in items]
    del raw
    w, h = im.size
    out = []
    for i, x1, y1, x2, y2 in items:
        r = V.rect_gate((x1, y1, x2, y2), w, h)
        if r is None:
            out.append((i, None, "below_min_side"))
            continue
        cr = im.crop(r)
        cr.load()
        out.append((i, V.prep_crop(cr, res), None))
        cr.close()
    im.close()
    return out


def _init_worker(path):
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # the parent decides when to stop
    sys.path.insert(0, path)


def cmd_run(a):
    if os.environ.get("LD_LIBRARY_PATH"):
        env = dict(os.environ)
        env.pop("LD_LIBRARY_PATH")
        print("catgate_sweep: re-running with LD_LIBRARY_PATH unset", flush=True)
        os.execve(sys.executable, [sys.executable] + sys.argv, env)
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from concurrent.futures import ProcessPoolExecutor
    gate_tools = str(REPO / "tools" / "catgate")
    sys.path.insert(0, gate_tools)
    import catgate_vit as V
    prov, thr, gthr, mdir = provenance()
    g = gate_dir(a)
    plan = read_json(g / "plan.json")
    if not plan or not (g / "work.parquet").is_file():
        raise SystemExit("no plan in %s -- run `catgate_sweep.py plan` first" % g)
    # one run per gate dir: two would share shard numbers and judged keys
    lockf = open(g / ".run.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit("another catgate_sweep run holds %s -- refusing" % g)
    cfg = V.read_config(str(mdir))
    if plan.get("gate_state_sha256") != cfg["state_sha256"]:
        raise SystemExit("the plan was made for gate %s, the model dir holds %s -- re-plan"
                         % (str(plan.get("gate_state_sha256"))[:12], cfg["state_sha256"][:12]))
    tag = cfg["state_sha256"][:12]
    done_keys, shards, models = judged_keys(g)
    if models - {tag}:
        raise SystemExit("%s already holds verdicts by gate %s; one gate dir, one model" % (g, sorted(models - {tag})))
    work = pq.read_table(g / "work.parquet")
    key = (work.column("image_id").to_numpy().astype(np.uint64) * np.uint64(256)
           + work.column("det_idx").to_numpy().astype(np.uint64))
    todo = np.flatnonzero(~np.isin(key, done_keys))
    if a.limit:
        todo = todo[:a.limit]
    print("run: %s planned, %s already judged, %s to judge now"
          % (f"{work.num_rows:,}", f"{len(done_keys):,}", f"{len(todo):,}"), flush=True)
    if not len(todo):
        return 0
    bad = V.unreadable_parity_frames(str(mdir))
    if bad:
        raise SystemExit("REFUSED: " + bad)
    import torch
    on_gpu = str(a.device).startswith("cuda")
    if on_gpu and a.gpu_mem_gb:
        # a hard ceiling on what this process may take from the card: past it
        # THIS run fails (and says so) instead of crowding another job out
        tot = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_mem_gb * 2 ** 30 / tot), 0)
    try:
        net, cfg, dev = V.load(str(mdir), a.device)
        fwd = V.Forward(net, cfg, dev)
        dmax, npar = V.parity_check(fwd, str(mdir))
    except torch.OutOfMemoryError as exc:
        raise SystemExit("REFUSED: the gate does not fit on the GPU%s (%s). Nothing was judged."
                         % (" inside --gpu-mem-gb %g" % a.gpu_mem_gb if a.gpu_mem_gb else "",
                            str(exc).split(". ")[0][:160]))
    if on_gpu:
        print("run: the gate holds %.1f GB of GPU memory (peak, batches of %d)%s%s"
              % (torch.cuda.max_memory_reserved() / 2 ** 30, fwd.batch,
                 "; capped at %g GB" % a.gpu_mem_gb if a.gpu_mem_gb else "",
                 "; GPU busy at most %g%% of the time" % a.gpu_cap if a.gpu_cap else ""), flush=True)
    print("parity: %d crops re-cut from their frames, max |dp| %.2e" % (npar, dmax), flush=True)
    write_json(g / "protocol.json", {
        "model_dir": os.path.relpath(str(mdir), str(REPO)), "state_sha256": cfg["state_sha256"],
        "framing": cfg["framing"], "res": cfg["res"], "eval_batch": fwd.batch, "threshold": gthr,
        "parity_max_dp": dmax, "parity_n": npar, "checked": time.strftime("%Y-%m-%dT%H:%M:%S%z")})

    col = {k: work.column(k).to_numpy(zero_copy_only=False) for k in
           ("image_id", "det_idx", "conf", "x1", "y1", "x2", "y2", "cell", "drive", "region", "frame_path")}
    frames, cur = [], None
    for i in todo:
        f = col["frame_path"][i]
        if cur is None or cur[0] != f:
            cur = (f, [])
            frames.append(cur)
        cur[1].append((int(i), float(col["x1"][i]), float(col["y1"][i]), float(col["x2"][i]),
                       float(col["y2"][i])))
    # a drive that is not there now would turn its share into unreadable
    # frames: refuse up front, per (cell, drive) folder of the frames to do
    gone = sorted(os.path.dirname(d) for d in {os.path.dirname(f) for f, _ in frames}
                  if not os.path.isdir(d))
    if gone:
        raise SystemExit("REFUSED: %d frame folder(s) of this plan cannot be listed -- a drive is not "
                         "mounted, or cells moved since the plan (then re-run `plan`: it re-reads the "
                         "table of moves and keeps every verdict). e.g. %s" % (len(gone), gone[:3]))
    nxt = 1 + max([int(p.stem.split("-")[1]) for p in shards] or [0])
    stop = {"flag": False}

    def on_signal(signum, _frame):
        if not stop["flag"]:
            print("run: signal %d -- finishing the frames in hand, then writing" % signum, flush=True)
        stop["flag"] = True
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    rows = {k: [] for k in ("i", "p", "label", "error")}
    pend = []
    stats = {"boxes": 0, "frames": 0, "cats": 0, "errors": 0, "written": 0, "unreadable": 0}
    streak = {}
    t0 = last_beat = time.time()

    def flush_batch():
        if not pend:
            return
        tb = time.time()
        out = fwd([x for _, x in pend]).cpu().numpy()     # .cpu() waits for the GPU
        nap = gpu_pause(time.time() - tb, a.gpu_cap)
        if nap and not stop["flag"]:
            time.sleep(nap)
        for (i, _), p in zip(pend, out):
            p = float(p)
            rows["i"].append(i)
            rows["p"].append(p)
            rows["label"].append("cat" if p >= gthr else "not_cat")
            rows["error"].append(None)
            stats["cats"] += p >= gthr
        pend.clear()

    def write_shard():
        nonlocal nxt
        if not rows["i"]:
            return
        idx = np.array(rows["i"])
        tbl = pa.table({
            "image_id": pa.array(col["image_id"][idx].astype(np.uint64)),
            "det_idx": pa.array(col["det_idx"][idx].astype(np.uint8)),
            "cell": pa.array(col["cell"][idx].astype(str)), "drive": pa.array(col["drive"][idx].astype(str)),
            "region": pa.array(col["region"][idx].astype(str)),
            "conf": pa.array(col["conf"][idx].astype(np.float32)),
            "p_cat": pa.array(rows["p"], pa.float32()), "label": pa.array(rows["label"], pa.string()),
            "error": pa.array(rows["error"], pa.string()), "model": pa.array([tag] * len(idx), pa.string())})
        out = g / ("gate-%05d.parquet" % nxt)
        tmp = g / ("gate-%05d.parquet.tmp" % nxt)
        pq.write_table(tbl, tmp, compression="zstd")
        with open(tmp, "rb") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp, out)
        dfd = os.open(str(g), os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
        stats["written"] += len(idx)
        print("run: wrote %s (%s rows; %s judged this run, %s cats)"
              % (out.name, f"{len(idx):,}", f"{stats['written']:,}", f"{stats['cats']:,}"), flush=True)
        nxt += 1
        for v in rows.values():
            v.clear()

    def beat(force=False):
        nonlocal last_beat
        now = time.time()
        if not force and now - last_beat < BEAT_S:
            return
        last_beat = now
        el = max(1e-6, now - t0)
        write_json(g / "progress.json", {
            "pid": os.getpid(), "started": t0, "updated": now, "state": "running" if not force else "stopped",
            "frames": stats["frames"], "frames_total": len(frames), "boxes": stats["boxes"],
            "boxes_total": int(len(todo)), "judged_before": int(len(done_keys)), "cats": stats["cats"],
            "errors": stats["errors"], "unreadable": stats["unreadable"], "img_s": round(stats["frames"] / el, 2),
            "box_s": round(stats["boxes"] / el, 2), "shard": nxt})

    ex = ProcessPoolExecutor(a.workers, initializer=_init_worker, initargs=(gate_tools,))
    window = 4 * a.workers      # frames in flight: bounded, so decoded crops cannot pile up in RAM

    def results():
        from collections import deque
        q, it = deque(), iter(frames)
        for f, items in it:
            q.append((ex.submit(cut_job, (f, items, fwd.res)), f, items))
            if len(q) >= window:
                break
        while q:
            fut, f0, it0 = q.popleft()
            yield f0, it0, fut.result()
            if not stop["flag"]:
                nx = next(it, None)
                if nx is not None:
                    q.append((ex.submit(cut_job, (nx[0], nx[1], fwd.res)), nx[0], nx[1]))
    try:
        for f, items, res in results():
            drive = col["drive"][items[0][0]]
            if res and res[0][2] and res[0][2].startswith("unreadable"):
                # no verdict: the next run retries this frame
                stats["unreadable"] += 1
                streak[drive] = streak.get(drive, 0) + 1
                if streak[drive] >= DEAD_DRIVE_RUN and not stop["flag"]:
                    print("run: %d frames in a row on %s could not be read (last: %s; %s) -- stopping; "
                          "remount the drive and run again" % (streak[drive], drive, f, res[0][2]), flush=True)
                    stop["flag"] = True
                continue
            streak[drive] = 0
            stats["frames"] += 1
            for i, arr, err in res:
                stats["boxes"] += 1
                if arr is None:
                    rows["i"].append(i)
                    rows["p"].append(None)
                    rows["label"].append("skipped" if err == "below_min_side" else "error")
                    rows["error"].append(err)
                    stats["errors"] += 1
                    continue
                pend.append((i, arr))
                if len(pend) == fwd.batch:
                    flush_batch()
            if len(rows["i"]) >= SHARD_ROWS:
                write_shard()
            beat()
            if stop["flag"]:
                break
    finally:
        ex.shutdown(wait=False, cancel_futures=True)
        try:
            flush_batch()
        except Exception as exc:  # noqa: BLE001 -- e.g. CUDA OOM: keep what was already scored
            print("run: could not score the last %d crops (%s); they stay unjudged" % (len(pend), exc),
                  flush=True)
            pend.clear()
        write_shard()
        beat(force=True)
    print("run: %s boxes in %s frames judged, %s cats, %s errors, %s frames unreadable (left for the next "
          "run), %.0f s%s"
          % (f"{stats['boxes']:,}", f"{stats['frames']:,}", f"{stats['cats']:,}", f"{stats['errors']:,}",
             f"{stats['unreadable']:,}", time.time() - t0, " (stopped early)" if stop["flag"] else ""),
          flush=True)
    return 0


def cmd_status(a):
    import numpy as np
    import pyarrow.parquet as pq
    g = gate_dir(a)
    plan = read_json(g / "plan.json")
    if not plan:
        print("no gate plan yet")
        return 0
    n = cats = errs = 0
    ids = []
    for p in sorted(g.glob("gate-*.parquet")):
        t = pq.read_table(p, columns=["image_id", "label"])
        lab = np.array(t.column("label").to_pylist(), object)
        n += t.num_rows
        cats += int((lab == "cat").sum())
        errs += int(np.isin(lab, ["error", "skipped"]).sum())
        ids.append(t.column("image_id").to_numpy()[lab == "cat"])
    frames = len(np.unique(np.concatenate(ids))) if ids else 0
    print("planned %s boxes in %s frames%s | judged %s (%.1f%%) | cats: %s boxes in %s frames | %s errors"
          % (f"{plan['rows']:,}", f"{plan['images']:,}", " (partial plan)" if plan.get("partial") else "",
             f"{n:,}", 100.0 * n / plan["rows"] if plan["rows"] else 0, f"{cats:,}", f"{frames:,}", f"{errs:,}"))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gate-dir", help="absolute; default <store>/gate (a scratch dir for a trial)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--partial", action="store_true", help="plan while the sweep is unfinished")
    r = sub.add_parser("run")
    r.add_argument("--workers", type=int, default=8, help="frame-decoding processes")
    r.add_argument("--limit", type=int, help="judge at most N boxes (a trial)")
    r.add_argument("--device", default="cuda")
    r.add_argument("--gpu-cap", type=float, metavar="PCT",
                   help="keep the GPU busy at most PCT%% of the time: idle after every batch (50 = half speed)")
    r.add_argument("--gpu-mem-gb", type=float, metavar="GB",
                   help="hard ceiling on this run's GPU memory; the run refuses if the gate does not fit")
    sub.add_parser("status")
    a = ap.parse_args(argv)
    return {"plan": cmd_plan, "run": cmd_run, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
