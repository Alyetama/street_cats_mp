#!/usr/bin/env python3
"""Cut pad050 crops (the dog leash DINOv3 framing) from full-resolution source
frames and save them as JPEG q95 -- the cat-gate CV's dino_pad050 arm input.

    <cv2 python> -I tools/catgate/cv/cut_pad050.py JOBS.json OUT.jsonl [--workers N]

Runs under `cv2_python` of data/detect/catdet_local.json (the dogdet env, the
env tools/catgate/cut_crops.py cut the gate crops in), so both framings are
decoded and encoded by one Pillow build. Imports PIL + hashlib only.

Per frame:
  1. read the bytes; decode as gate_store._cut does: Image.open(BytesIO(raw));
     load(); convert('RGB') if needed; no EXIF transpose, no reduced decode;
  2. rect = dog repo tools/detect/leash_vit.rect_pad (COPIED below): the box
     (float32 first, as the store hands boxes over, then int() as
     gate_store.cut_crops truncates) grown by int(0.5 x its long side) on
     every side, clamped to the frame; no MIN_SIDE (rect_pad has none);
  3. im.crop(rect), never resized, saved crop.save(tmp, 'JPEG', quality=95)
     then os.replace -- the leash precedent: leash90/framings/cut_framings.py
     wrote its pad050 crops as JPEG q95 and the model trained and was tested
     on those files; production (leash_vit.prep_crop) reproduces that with an
     in-memory q95 round trip.

JOBS.json: {"frames": [[image_id, src_jpg, [[cand_id, x1, y1, x2, y2], ...],
out_dir], ...]}. Resumable: a frame whose OUT line has the same boxes and
whose files exist is skipped. One JSON line per frame (crops: cand_id, rect,
w, h, sha256), or error.
"""
import hashlib
import io
import json
import os
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

JPEG_QUALITY = 95
FRAC = 0.5          # leash_vit.FRAMINGS['pad050']


def rect_pad(box, w, h, frac):
    """dog repo tools/detect/leash_vit.rect_pad, verbatim."""
    x1, y1, x2, y2 = (int(v) for v in box)
    p = int(frac * max(x2 - x1, y2 - y1))
    return max(0, x1 - p), max(0, y1 - p), min(w, x2 + p), min(h, y2 + p)


def f32(v):
    return struct.unpack("f", struct.pack("f", float(v)))[0]


def one(job):
    from PIL import Image
    iid, src, boxes, out_dir = job
    try:
        with open(src, "rb") as fh:
            raw = fh.read()
    except OSError as exc:
        return {"image_id": iid, "error": "read: %s" % exc}
    fsha = hashlib.sha256(raw).hexdigest()
    try:
        im = Image.open(io.BytesIO(raw))
        im.load()
        if im.mode != "RGB":
            im = im.convert("RGB")
    except Exception as exc:  # noqa: BLE001
        return {"image_id": iid, "frame_sha256": fsha, "error": "undecodable: %s" % str(exc)[:80]}
    del raw
    w, h = im.size
    crops = []
    for c, x1, y1, x2, y2 in boxes:
        rect = rect_pad((f32(x1), f32(y1), f32(x2), f32(y2)), w, h, FRAC)
        if rect[2] <= rect[0] or rect[3] <= rect[1]:
            crops.append({"cand_id": c, "skip": "empty_rect"})
            continue
        cr = im.crop(rect)
        cr.load()
        dst = os.path.join(out_dir, "%s.jpg" % c)
        tmp = dst + ".tmp"
        cr.save(tmp, "JPEG", quality=JPEG_QUALITY)
        with open(tmp, "rb") as fh:
            sha = hashlib.sha256(fh.read()).hexdigest()
        os.replace(tmp, dst)
        crops.append({"cand_id": c, "rect": list(rect), "w": cr.size[0], "h": cr.size[1], "sha256": sha})
        cr.close()
    im.close()
    return {"image_id": iid, "frame_sha256": fsha, "w": w, "h": h, "boxes": boxes, "crops": crops}


def main(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    frames = json.load(open(a.jobs))["frames"]
    done = {}
    if os.path.exists(a.out):
        with open(a.out) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if "error" not in r:
                    done[r["image_id"]] = r
    todo, kept = [], 0
    for f in frames:
        r = done.get(f[0])
        if r is not None and r.get("boxes") == f[2] and all(
                "skip" in c or os.path.exists(os.path.join(f[3], "%s.jpg" % c["cand_id"])) for c in r["crops"]):
            kept += 1
        else:
            todo.append(f)
    print("cut_pad050: %d frames reused, %d to cut" % (kept, len(todo)), flush=True)
    for f in todo:
        os.makedirs(f[3], exist_ok=True)
    n = 0
    with open(a.out, "a") as fh, ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(one, todo, chunksize=2):
            fh.write(json.dumps(r) + "\n")
            n += 1
            if n % 500 == 0:
                fh.flush()
                print("cut_pad050: %d/%d" % (n, len(todo)), flush=True)
    print("cut_pad050: finished %d" % n, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
