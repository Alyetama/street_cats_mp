#!/usr/bin/env python3
"""Re-cut gate crops from their source frames and compare with the files on disk.

    <cv2 python> -I tools/catgate/recut_check.py JOBS.json OUT.jsonl [--workers N]

Called by check_catgate.py under the `cv2_python` interpreter of
data/detect/catdet_local.json. Written separately from cut_crops.py on
purpose: it carries its OWN verbatim copy of the dog repo's
gate_store.cut_crops and of gate_store._cut's decode (Image.open, load,
convert('RGB') when not RGB, no EXIF transpose), and is handed the box the
check re-derived from labels.sqlite, never the build's rectangle.

JOBS.json: {"frames": [[image_id, src_jpg, [[cand_id, x1, y1, x2, y2,
disk_jpg], ...]], ...]}. One JSON line per crop: cand_id, rect, w, h,
sha256 (of the JPEG q95 bytes of the fresh cut), disk_sha256, equal, and when
the bytes differ psnr (dB, None on a shape mismatch) -- or error. Writes
nothing but OUT.jsonl.
"""
import hashlib
import io
import json
import math
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

JPEG_QUALITY = 95
PAD_FRAC, PAD_PX = 0.12, 4
MIN_SIDE = 8


def cut_crops(im, boxes):
    """gate_store.cut_crops, verbatim (dog repo tools/detect/gate_store.py:556)."""
    w, h = im.size
    out = []
    for di, x1, y1, x2, y2 in boxes:
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        pad = int(PAD_FRAC * max(x2 - x1, y2 - y1)) + PAD_PX
        a, b = max(0, x1 - pad), max(0, y1 - pad)
        c, d = min(w, x2 + pad), min(h, y2 + pad)
        if c - a < MIN_SIDE or d - b < MIN_SIDE:
            continue
        cr = im.crop((a, b, c, d))
        cr.load()
        out.append((di, cr, (a, b, c, d)))
    return out


def psnr(a_bytes, b_path):
    import numpy as np
    from PIL import Image
    a = np.asarray(Image.open(io.BytesIO(a_bytes)).convert("RGB"), dtype=np.float32)
    try:
        with Image.open(b_path) as im:
            b = np.asarray(im.convert("RGB"), dtype=np.float32)
    except Exception:  # noqa: BLE001
        return None
    if a.shape != b.shape:
        return None
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse == 0 else round(10 * math.log10(255.0 ** 2 / mse), 2)


def one(job):
    from PIL import Image
    iid, src, items = job
    try:
        with open(src, "rb") as fh:
            raw = fh.read()
        im = Image.open(io.BytesIO(raw))
        im.load()
        if im.mode != "RGB":
            im = im.convert("RGB")
    except Exception as exc:  # noqa: BLE001
        return [{"cand_id": it[0], "error": "frame: %s" % str(exc)[:80]} for it in items]
    del raw
    f32 = lambda v: struct.unpack("f", struct.pack("f", float(v)))[0]  # noqa: E731
    got = {c: (cr, rect) for c, cr, rect in
           cut_crops(im, [(it[0], f32(it[1]), f32(it[2]), f32(it[3]), f32(it[4])) for it in items])}
    out = []
    for c, x1, y1, x2, y2, disk in items:
        try:
            with open(disk, "rb") as fh:
                dsha = hashlib.sha256(fh.read()).hexdigest()
        except OSError:
            dsha = None
        if c not in got:
            out.append({"cand_id": c, "skip": "below_min_side", "disk_sha256": dsha, "equal": False})
            continue
        cr, rect = got[c]
        buf = io.BytesIO()
        cr.save(buf, "JPEG", quality=JPEG_QUALITY)
        data = buf.getvalue()
        sha = hashlib.sha256(data).hexdigest()
        r = {"cand_id": c, "rect": list(rect), "w": cr.size[0], "h": cr.size[1],
             "sha256": sha, "disk_sha256": dsha, "equal": sha == dsha}
        if not r["equal"]:
            r["psnr"] = psnr(data, disk)
        out.append(r)
    im.close()
    return out


def main(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    frames = json.load(open(a.jobs))["frames"]
    with open(a.out, "w") as fh, ProcessPoolExecutor(a.workers) as ex:
        for rs in ex.map(one, frames, chunksize=2):
            for r in rs:
                fh.write(json.dumps(r) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
