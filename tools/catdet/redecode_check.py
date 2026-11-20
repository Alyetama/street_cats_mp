#!/usr/bin/env python3
"""Re-decode source frames the dog sweep's way and compare with the written copies.

    <cv2 python> -I tools/catdet/redecode_check.py JOBS.json OUT.jsonl [--workers N]

Called by check_catdet.py (full mode) under the `cv2_python` interpreter of
data/detect/catdet_local.json. JOBS.json: {"frames": [[image_id, src_jpg,
written_jpg], ...]}. One JSON line per frame: image_id, ref (w, h) of the fresh
decode, disk (w, h) of the written copy, psnr (dB) -- or error.

The written copy is read with plain cv2.imread (EXIF orientation APPLIED, as
ultralytics reads it), so a copy that carries a rotation tag, was swapped with
another frame, re-scaled, padded or replaced shows up as a shape mismatch or a
low PSNR. Nothing is written except OUT.jsonl.
"""
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decode_frames as D  # noqa: E402


def one(job):
    import cv2
    import numpy as np
    iid, src, disk = job
    try:
        with open(src, "rb") as fh:
            raw = fh.read()
    except OSError as exc:
        return {"image_id": iid, "error": "read source: %s" % exc}
    ref, info = D.decode_1280(raw)
    if ref is None:
        return {"image_id": iid, "error": "decode source: %s" % info.get("error")}
    got = cv2.imread(disk)
    if got is None:
        return {"image_id": iid, "error": "copy unreadable"}
    out = {"image_id": iid, "ref": [ref.shape[1], ref.shape[0]], "disk": [got.shape[1], got.shape[0]]}
    if got.shape != ref.shape:
        out["psnr"] = None
        return out
    mse = float(np.mean((got.astype(np.float32) - ref.astype(np.float32)) ** 2))
    out["psnr"] = 99.0 if mse == 0 else round(10 * math.log10(255.0 ** 2 / mse), 2)
    return out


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
    with open(a.out, "w") as fh, ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(one, frames, chunksize=8):
            fh.write(json.dumps(r) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
