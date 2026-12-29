#!/usr/bin/env python3
"""Frames where an independent model sees a cat nobody boxed (hidden-cat screen).

    python tools/catdet/hidden_cats.py            # plan (mp14) -> GPU worker -> store
    python tools/catdet/hidden_cats.py --plan-only

The dog project's hidden_dogs screen, pointed at cats. THE PROBLEM: a whole
frame written with only its human cat boxes teaches "no cat" everywhere else
on it, and a background teaches "no cat" over the whole frame. Every human box
here is a gen-1 DOG-detector proposal a person judged, so a cat the dog
detector never proposed is invisible to the labels.

THE SCREEN (same as dog data/detector_diagnosis/nov2026/infer.py, the run
behind data/hidden_dogs/flagged.json): stock COCO yolo26x.pt, the whole frame
plus native-resolution 1280 px tiles (12.5% overlap), imgsz 1280, fp16,
predict iou 0.6, class cat (COCO 15) at conf >= 0.5, tile boxes merged by NMS
0.5 + drop-if-80%-inside-a-stronger-box. One deliberate difference: frames are
read with IMREAD_IGNORE_ORIENTATION, so pixels are in the same space as the
stored boxes (the sweep decodes that way too).

A detection whose IoU with EVERY human cat box on the frame is < 0.3 is a
hidden cat; the frame is dropped from the build (positives and backgrounds
alike). The store is model output: it never becomes a label, it only excludes.

WHAT IS SCREENED: every eligible frame holding a human cat (the train/val/test
positives), and the background candidates (catdet_common.bg_pool: zero-cat
eligible frames, <= 2 per sequence). Of those, all frames of the reserved
test creators, and a seeded sample (BG_SCREEN_MAX) of the rest -- about 2.5x
what the build needs at a 0.20 background share. The build only ever uses a
frame this store says was screened.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent

BG_SCREEN_MAX = 2400      # non-test background candidates screened


# ── worker (GPU env: cv2 + torch + ultralytics; no catdet_common) ──────────

def _tiles(W, H, S, overlap):
    import math
    if not S or (W <= S and H <= S):
        return []
    ov = int(S * overlap)

    def starts(L):
        if L <= S:
            return [0]
        n = math.ceil((L - ov) / (S - ov))
        step = (L - S) / (n - 1)
        return [int(round(i * step)) for i in range(n)]

    return [(x, y, min(S, W - x), min(S, H - y)) for y in starts(H) for x in starts(W)]


def _merge(boxes):
    """Copy of the dog infer.py merge: NMS 0.5, then drop a box mostly inside
    a stronger one (tile cuts)."""
    import torch
    import torchvision
    if not boxes:
        return []
    b = torch.tensor(boxes, dtype=torch.float32)
    keep = torchvision.ops.nms(b[:, :4], b[:, 4], 0.5)
    b = b[keep]
    out = []
    for i in range(len(b)):
        x1, y1, x2, y2, c = b[i, :5].tolist()
        a = max(1e-6, (x2 - x1) * (y2 - y1))
        inside = False
        for j in range(len(b)):
            if j == i or b[j, 4] < c * 0.5:
                continue
            X1, Y1, X2, Y2 = b[j, :4].tolist()
            A = (X2 - X1) * (Y2 - Y1)
            if A <= a:
                continue
            ix = max(0, min(x2, X2) - max(x1, X1))
            iy = max(0, min(y2, Y2) - max(y1, Y1))
            if ix * iy / a >= 0.8:
                inside = True
                break
        if not inside:
            out.append([round(v, 1) for v in b[i, :4].tolist()] +
                       [round(float(b[i, 4]), 4), int(b[i, 5])])
    return out


def worker(jobfile, outfile):
    import queue
    import threading
    import cv2
    import numpy as np  # noqa: F401
    import torch
    job = json.load(open(jobfile))
    torch.cuda.set_per_process_memory_fraction(float(job["gpu_memory_fraction"]), 0)
    from ultralytics import YOLO
    done = set()
    if os.path.exists(outfile):
        with open(outfile) as fh:
            for line in fh:
                try:
                    done.add(json.loads(line)["image_id"])
                except ValueError:
                    pass
    todo = [f for f in job["frames"] if f[0] not in done]
    print("worker: %d done, %d to go" % (len(done), len(todo)), flush=True)
    if not todo:
        return 0
    model = YOLO(job["weights"])
    kw = dict(imgsz=job["imgsz"], conf=job["conf"], iou=0.6, half=True, device=0,
              verbose=False, max_det=300, classes=[job["coco_class"]])
    q = queue.Queue(maxsize=6)
    flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION

    def reader(items):
        for iid, p in items:
            q.put((iid, p, cv2.imread(p, flags)))

    nthreads = 4
    chunks = [todo[k::nthreads] for k in range(nthreads)]
    ths = [threading.Thread(target=reader, args=(c,), daemon=True) for c in chunks]
    for t in ths:
        t.start()
    t0, n, ntiles = time.time(), 0, 0
    bs = int(job.get("batch", 8))
    with open(outfile, "a") as fh:
        for _ in range(len(todo)):
            iid, p, im = q.get()
            if im is None:
                fh.write(json.dumps({"image_id": iid, "error": "unreadable"}) + "\n")
                continue
            H, W = im.shape[:2]
            crops, offs = [im], [(0, 0)]
            for x, y, w, h in _tiles(W, H, job["tile"], job["overlap"]):
                crops.append(im[y:y + h, x:x + w])
                offs.append((x, y))
            boxes = []
            for k in range(0, len(crops), bs):
                res = model.predict(crops[k:k + bs], **kw)
                for r, (ox, oy) in zip(res, offs[k:k + bs]):
                    if r.boxes is None or not len(r.boxes):
                        continue
                    xy = r.boxes.xyxy.cpu().numpy()
                    cf = r.boxes.conf.cpu().numpy()
                    cl = r.boxes.cls.cpu().numpy()
                    for (a, b_, c, d), s, k2 in zip(xy, cf, cl):
                        boxes.append([float(a + ox), float(b_ + oy), float(c + ox),
                                      float(d + oy), float(s), int(k2)])
            dets = _merge(boxes) if len(crops) > 1 else [
                [round(float(v), 1) for v in bx[:4]] + [round(bx[4], 4), bx[5]]
                for bx in boxes]
            fh.write(json.dumps({"image_id": iid, "W": W, "H": H,
                                 "n_crops": len(crops), "dets": dets}) + "\n")
            fh.flush()
            del im, crops
            n += 1
            ntiles += len(offs)
            if n % 100 == 0:
                el = time.time() - t0
                print("worker: %d/%d  %.2f frames/s  %.1f crops/s" %
                      (n, len(todo), n / el, ntiles / el), flush=True)
    print("worker: finished %d frames in %.0f s" % (n, time.time() - t0), flush=True)
    return 0


# ── plan / store (mp14) ─────────────────────────────────────────────────────

def plan():
    sys.path.insert(0, str(HERE))
    import catdet_common as C
    res = json.load(open(C.RESERVATION))
    test_creators = set(res["creators"])
    frames, rep = C.eligible_frames()
    cat_ids = sorted(i for i, f in frames.items() if f["n_cats"])
    pool = C.bg_pool(frames)
    bg_test = [i for i in pool if frames[i]["creator"] in test_creators]
    bg_rest = sorted((i for i in pool if frames[i]["creator"] not in test_creators),
                     key=lambda i: C.hkey(C.BG_SEED, "screen:%d" % i))[:BG_SCREEN_MAX]
    role = {i: "cat_frame" for i in cat_ids}
    role.update({i: "background_candidate" for i in bg_test + bg_rest})
    return C, frames, rep, role, {
        "cat_frames": len(cat_ids), "bg_pool": len(pool),
        "bg_screened_test_creators": len(bg_test), "bg_screened_other": len(bg_rest),
        "bg_screen_max": BG_SCREEN_MAX,
    }


# parameters that do not change what the screen detects
_PARAMS_IGNORED = ("batch", "gpu_memory_fraction")


def reuse_earlier(C, params, ids):
    """{image_id: raw line} of earlier screens run with the same parameters.

    An earlier store (flagged.json for v1, flagged_vK.json later) pins the
    parameters of its raw file. Only raw lines with W/H and dets are reused;
    an 'unreadable' line is screened again (the drive may be back).
    """
    want = {k: v for k, v in params.items() if k not in _PARAMS_IGNORED}
    need = set(ids)
    got = {}
    for raw in C.hidden_raw_files():
        stem = raw.stem.replace("screen_raw", "flagged")
        store = raw.with_name(stem + ".json")
        try:
            doc = json.load(open(store))
        except (OSError, ValueError):
            continue
        have = {k: v for k, v in (doc.get("params") or {}).items() if k not in _PARAMS_IGNORED}
        if have != want:
            print("not reusing %s: its screen parameters differ" % raw.name, flush=True)
            continue
        with open(raw) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                    i = int(r["image_id"])
                except (ValueError, KeyError):
                    continue
                if i in need and "dets" in r and "error" not in r:
                    got[i] = line if line.endswith("\n") else line + "\n"
    return got


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--worker", nargs=2, metavar=("JOBS", "OUT"), help=argparse.SUPPRESS)
    ap.add_argument("--limit", type=int, default=0, help="screen only N frames (timing)")
    a = ap.parse_args(argv)
    if a.worker:
        return worker(*a.worker)

    t0 = time.time()
    C, frames, rep, role, counts = plan()
    loc = C.local_config()
    weights = loc["coco_weights"]
    wsha = C.sha256_file(weights)
    if loc.get("coco_weights_sha256") and wsha != loc["coco_weights_sha256"]:
        raise SystemExit("COCO weights sha256 %s != local config %s" % (wsha, loc["coco_weights_sha256"]))
    ids = sorted(role)
    if a.limit:
        ids = ids[:a.limit]
    print("plan: %s; %d frames to screen" % (json.dumps(counts), len(ids)), flush=True)
    params = {"weights_file": os.path.basename(weights), "weights_sha256": wsha,
              "imgsz": C.HIDDEN_TILE, "tile": C.HIDDEN_TILE, "overlap": C.HIDDEN_OVERLAP,
              "conf": C.HIDDEN_CONF, "predict_iou": 0.6, "half": True,
              "coco_class": C.COCO_CAT, "whole_frame_pass": True,
              "merge": "nms 0.5 + drop box >=80% inside a stronger one (conf >= half)",
              "decode": "cv2.imread IMREAD_COLOR|IMREAD_IGNORE_ORIENTATION, native resolution",
              "hidden_rule": "detection with IoU < %.1f to every human cat box" % C.HIDDEN_IOU,
              "batch": 8, "gpu_memory_fraction": float(loc.get("gpu_memory_fraction", 0.4))}
    out = C.HIDDEN_RAW if not a.limit else C.HIDDEN_DIR / "screen_raw_limit.jsonl"
    reused = reuse_earlier(C, params, ids) if (C.VERSION > 1 and not a.limit) else {}
    print("reusable from earlier screens: %d of %d frames; %d to run on the GPU"
          % (len(reused), len(ids), len(ids) - len(reused)), flush=True)
    if a.plan_only:
        return 0
    C.HIDDEN_DIR.mkdir(parents=True, exist_ok=True)
    if reused:
        # Seed this version's raw file with the earlier detections; the worker
        # resumes from it and screens only the frames not in it. A detection is a
        # function of the frame and the screen's parameters, never of the labels.
        have = set()
        if out.exists():
            with open(out) as fh:
                for line in fh:
                    try:
                        have.add(int(json.loads(line)["image_id"]))
                    except (ValueError, KeyError):
                        pass
        with open(out, "a") as fh:
            for i in sorted(reused):
                if i not in have:
                    fh.write(reused[i])
    jobs = C.HIDDEN_DIR / ("screen_jobs.json" if C.VERSION == 1 else "screen_jobs_v%d.json" % C.VERSION)
    C.write_json_atomic(jobs, {**params, "weights": weights,
                               "frames": [[str(i), frames[i]["frame_path"]] for i in ids]})
    rc = 0
    if len(reused) < len(ids):          # nothing new: never wake the GPU env
        rc = subprocess.call([loc["gpu_python"], "-I", str(Path(__file__).resolve()),
                              "--worker", str(jobs), str(out)])
    if rc:
        raise SystemExit("GPU worker failed (%d)" % rc)
    raw = {}
    with open(out) as fh:
        for line in fh:
            r = json.loads(line)
            raw[int(r["image_id"])] = r
    missing = [i for i in ids if i not in raw]
    if missing:
        raise SystemExit("%d frames were not screened" % len(missing))
    flagged, unreadable, size_bad = {}, [], []
    n_det = 0
    for i in ids:
        r = raw[i]
        f = frames[i]
        if "error" in r:
            unreadable.append(str(i))
            continue
        if (r["W"], r["H"]) != (f["w0"], f["h0"]):
            size_bad.append(str(i))
        n_det += len(r["dets"])
        cats = [c["box"] for c in f["cats"]]
        hid = [d for d in r["dets"] if all(iou(d[:4], c) < C.HIDDEN_IOU for c in cats)]
        if hid:
            flagged[str(i)] = {"role": role[i], "boxes": hid, "w": r["W"], "h": r["H"],
                               "n_human_cats": len(cats), "all_dets": r["dets"]}
    by_role = {}
    for rl in ("cat_frame", "background_candidate"):
        scr = sum(1 for i in ids if role[i] == rl)
        fl = sum(1 for v in flagged.values() if v["role"] == rl)
        by_role[rl] = {"screened": scr, "flagged": fl,
                       "flag_rate": round(fl / scr, 4) if scr else None}
    doc = {
        "tier": "unverified", "schema": 1, "kind": "hidden_cats",
        "note": "model output; never a label; only excludes frames from catdet builds",
        "created_at": C.now_iso(), "params": params, "plan": counts,
        "screened": [str(i) for i in ids], "n_screened": len(ids),
        "roles": {str(i): role[i] for i in ids},
        "unreadable": unreadable, "size_disagrees_with_header": size_bad,
        "n_cat_detections": n_det, "n_flagged": len(flagged), "by_role": by_role,
        "frames": flagged, "seconds": round(time.time() - t0, 1),
        "version": C.VERSION, "reused_from_earlier": len(reused),
        "reservation_sha256": C.sha256_file(C.RESERVATION),
    }
    if a.limit:
        print(json.dumps({k: v for k, v in doc.items() if k not in ("frames", "screened", "roles")}, indent=1))
        return 0
    C.write_json_atomic(C.HIDDEN_STORE, doc)
    print(json.dumps({k: v for k, v in doc.items() if k not in ("frames", "screened", "roles")}, indent=1))
    print("wrote %s" % C.HIDDEN_STORE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
