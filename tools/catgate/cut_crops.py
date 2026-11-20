#!/usr/bin/env python3
"""Cut gate crops from full-resolution source frames exactly the way the dog
repo's gate_store does, and write them as JPEG q95.

    <cv2 python> -I tools/catgate/cut_crops.py JOBS.json OUT.jsonl [--workers N]

Runs under the interpreter named `cv2_python` in data/detect/catdet_local.json
(the dogdet env, which is also the GPU env the cat gate's production
gate_store will run in), so the crops are decoded by the same Pillow build
production will use. Imports PIL + hashlib only.

Per frame, step for step as gate_store does it:
  1. the frame's bytes (read whole; sha256 of those bytes is returned);
  2. gate_store._cut: Image.open(BytesIO(raw)); im.load(); convert('RGB') if
     the mode is not RGB.  NO EXIF transpose (PIL never applies the
     orientation tag on its own, and gate_store does not call exif_transpose),
     no reduced decode, no resize: the full-resolution frame;
  3. gate_store.cut_crops (COPIED verbatim below): int() the box, pad =
     int(0.12 * max(w, h)) + 4 on every side, clip to the frame, skip under
     MIN_SIDE = 8, im.crop() at full resolution -- never resized;
  4. each crop saved the way the dog crop builder saves one
     (crop_sources.cut_frame: crop.save(tmp, 'JPEG', quality=95), then
     os.replace).
Boxes pass through float32 first, as the store's parquet boxes do.

JOBS.json: {"mode": "write"|"hash", "frames": [[image_id, src_jpg,
[[cand_id, x1, y1, x2, y2], ...], out_dir], ...]}. "write" saves
<out_dir>/<cand_id>.jpg and, on a rerun, skips a frame whose OUT line has the
same boxes and whose crop files all exist (resume). "hash" writes nothing and
returns the sha256 of the JPEG bytes it WOULD write (the check's re-cut).
One JSON line per frame: image_id, frame_sha256, w, h, mode, format,
exif_orientation (read, never applied), boxes, crops
[{cand_id, rect, w, h, sha256} | {cand_id, skip}] -- or error.
"""
import hashlib
import io
import json
import os
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

JPEG_QUALITY = 95                 # crop_sources.JPEG_Q
PAD_FRAC, PAD_PX = 0.12, 4        # gate_store.PAD_FRAC, PAD_PX
MIN_SIDE = 8                      # gate_store.MIN_SIDE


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


def f32(v):
    return struct.unpack("f", struct.pack("f", float(v)))[0]


def one(job):
    from PIL import Image
    mode_, (iid, src, boxes, out_dir) = job
    try:
        with open(src, "rb") as fh:
            raw = fh.read()
    except OSError as exc:
        return {"image_id": iid, "error": "read: %s" % exc}
    fsha = hashlib.sha256(raw).hexdigest()
    try:
        im = Image.open(io.BytesIO(raw))
        im.load()
        mode = im.mode
        fmt = im.format
        ori = im.getexif().get(0x0112)       # recorded, never applied (gate_store does not)
        if im.mode != "RGB":
            im = im.convert("RGB")
    except Exception as exc:  # noqa: BLE001
        return {"image_id": iid, "frame_sha256": fsha, "error": "undecodable: %s" % str(exc)[:80]}
    del raw
    w, h = im.size
    got = {c: (cr, rect) for c, cr, rect in
           cut_crops(im, [(c, f32(x1), f32(y1), f32(x2), f32(y2)) for c, x1, y1, x2, y2 in boxes])}
    crops = []
    for c, *_ in boxes:
        if c not in got:
            crops.append({"cand_id": c, "skip": "below_min_side"})
            continue
        cr, rect = got[c]
        buf = io.BytesIO()
        cr.save(buf, "JPEG", quality=JPEG_QUALITY)
        data = buf.getvalue()
        if mode_ == "write":
            dst = os.path.join(out_dir, "%s.jpg" % c)
            tmp = dst + ".tmp"
            cr.save(tmp, "JPEG", quality=JPEG_QUALITY)       # crop_sources.cut_frame's own call
            with open(tmp, "rb") as fh:
                if hashlib.sha256(fh.read()).hexdigest() != hashlib.sha256(data).hexdigest():
                    return {"image_id": iid, "error": "file and in-memory JPEG differ"}
            os.replace(tmp, dst)
        crops.append({"cand_id": c, "rect": list(rect), "w": cr.size[0], "h": cr.size[1],
                      "sha256": hashlib.sha256(data).hexdigest()})
        cr.close()
    im.close()
    return {"image_id": iid, "frame_sha256": fsha, "w": w, "h": h, "mode": mode, "format": fmt,
            "exif_orientation": ori, "boxes": boxes, "crops": crops}


def main(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    doc = json.load(open(a.jobs))
    mode = doc.get("mode", "write")
    frames = doc["frames"]
    done = {}
    if mode == "write" and os.path.exists(a.out):
        with open(a.out) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if "error" not in r:
                    done[r["image_id"]] = r
    todo, kept = [], []
    for f in frames:
        r = done.get(f[0])
        if r is not None and r.get("boxes") == f[2] and "exif_orientation" in r and all(
                "skip" in c or os.path.exists(os.path.join(f[3], "%s.jpg" % c["cand_id"]))
                for c in r["crops"]):
            kept.append(r)
        else:
            todo.append(f)
    print("cut: %d frames reused, %d to cut" % (len(kept), len(todo)), flush=True)
    n = 0
    with open(a.out, "a") as fh, ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(one, [(mode, f) for f in todo], chunksize=2):
            fh.write(json.dumps(r) + "\n")
            n += 1
            if n % 500 == 0:
                fh.flush()
                print("cut: %d/%d" % (n, len(todo)), flush=True)
    print("cut: finished %d" % n, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
