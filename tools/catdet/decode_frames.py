#!/usr/bin/env python3
"""Decode frames exactly the way the dog sweep does, and write the 1280 copies.

    <cv2 python> tools/catdet/decode_frames.py JOBS.json OUT.jsonl [--workers N]

Runs under the interpreter named `cv2_python` in data/detect/catdet_local.json
(the dogdet env): the sweep's decode is OpenCV's reduced JPEG decode, and the
dashboard env (mp14) has no OpenCV. Imports cv2 + numpy only.

The path is the dog engine's decode_into (tools/detect/engine.py, sections
4.4/4.5), step for step:
  1. (w0, h0) from the JPEG SOF marker;
  2. r = the largest of {8,4,2,1} with long_side / r >= 1280;
  3. cv2.imdecode(IMREAD_COLOR | IMREAD_IGNORE_ORIENTATION | IMREAD_REDUCED_COLOR_r);
     if the reduced decode undershoots 1280, decode again at full size (r=1);
  4. LetterBox(auto=False, scaleup=False) geometry: s = min(1280/wd, 1280/hd, 1),
     (nw, nh) = round(wd*s), round(hd*s), cv2.resize INTER_LINEAR.
The letterbox PAD (114) is not written: the copy is the (nw, nh) content, and
ultralytics pads it with the same 114 when it trains. A copy is therefore the
exact pixels a sweep would place inside its 1280x1280 letterbox (then JPEG q95).

JOBS.json: {"frames": [[image_id, src_jpg, out_jpg], ...]}. One JSON line per
frame: image_id, w0, h0, reduce, wd, hd, s, nw, nh (or error). Frames whose
out_jpg and line already exist are skipped, so a rerun resumes.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

IMGSZ = 1280
JPEG_QUALITY = 95


def sof_dims(buf):
    if len(buf) < 4 or buf[0] != 0xFF or buf[1] != 0xD8:
        return None
    i, n = 2, len(buf)
    while i + 9 < n:
        if buf[i] != 0xFF:
            i += 1
            continue
        marker = buf[i + 1]
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA,
                      0xCB, 0xCD, 0xCE, 0xCF):
            return ((buf[i + 7] << 8) | buf[i + 8], (buf[i + 5] << 8) | buf[i + 6])
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        i += 2 + ((buf[i + 2] << 8) | buf[i + 3])
    return None


def choose_reduce(w0, h0, reduce_max=8, min_long=IMGSZ):
    long_side = max(w0, h0)
    for r in (8, 4, 2, 1):
        if r <= reduce_max and long_side / r >= min_long:
            return r
    return 1


def letterbox_params(wd, hd, imgsz=IMGSZ):
    s = min(imgsz / wd, imgsz / hd, 1.0)
    nw, nh = round(wd * s), round(hd * s)
    return s, nw, nh


def decode_1280(raw):
    import cv2
    import numpy as np
    dims = sof_dims(raw)
    if dims is None:
        return None, {"error": "no SOF"}
    w0, h0 = dims
    r = choose_reduce(w0, h0)
    flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    flags |= {1: 0, 2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4,
              8: cv2.IMREAD_REDUCED_COLOR_8}[r]
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), flags)
    if img is None:
        return None, {"error": "imdecode failed"}
    hd, wd = img.shape[:2]
    if max(wd, hd) < IMGSZ and r > 1:
        img = cv2.imdecode(np.frombuffer(raw, np.uint8),
                           cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if img is None:
            return None, {"error": "imdecode failed (full)"}
        r = 1
        hd, wd = img.shape[:2]
    s, nw, nh = letterbox_params(wd, hd)
    if (nw, nh) != (wd, hd):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return img, {"w0": w0, "h0": h0, "reduce": r, "wd": wd, "hd": hd, "s": s,
                 "nw": nw, "nh": nh}


def one(job):
    import cv2
    iid, src, out = job
    try:
        with open(src, "rb") as fh:
            raw = fh.read()
    except OSError as exc:
        return {"image_id": iid, "error": "read: %s" % exc}
    img, info = decode_1280(raw)
    if img is None:
        return {"image_id": iid, **info}
    tmp = out + ".tmp.jpg"
    if not cv2.imwrite(tmp, img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
        return {"image_id": iid, "error": "imwrite failed"}
    os.replace(tmp, out)
    return {"image_id": iid, **info}


def main(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    import cv2
    cv2.setNumThreads(1)
    frames = json.load(open(a.jobs))["frames"]
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if "error" not in r:
                    done.add(r["image_id"])
    todo = [f for f in frames if not (f[0] in done and os.path.exists(f[2]))]
    print("decode: %d done, %d to go" % (len(frames) - len(todo), len(todo)), flush=True)
    n = 0
    with open(a.out, "a") as fh, ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(one, todo, chunksize=4):
            fh.write(json.dumps(r) + "\n")
            n += 1
            if n % 500 == 0:
                fh.flush()
                print("decode: %d/%d" % (n, len(todo)), flush=True)
    print("decode: finished %d" % n, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
