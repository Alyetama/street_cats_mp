#!/usr/bin/env python3
"""The new cat detector's boxes on frames people have labelled.

    gate2_v2boxes.py --weights BEST.pt --frames FRAMES.json --out BOXES.jsonl

The second cat gate will judge the boxes of the new cat detector, and no
sweep has run with it yet: this runs the detector on a list of frames (the
ones that carry a person's label, written by build_gate2.py frames) so the
gate's tests and training crops can be cut on its real boxes.

Whole frame, long side 1280, confidence floor 0.05, both classes kept
(0 cat, 1 dog): what a sweep with this detector would store. The decode is
PIL with a reduced JPEG decode for large frames, so a box can differ from a
future sweep's by a pixel or two; the gate's crop is padded and does not
care.

Prediction only, on this PC. It shares the GPU: it will not start with less
than --gpu-free-mib free, stops itself when the card's total use passes
--gpu-max-mib, and can be started again (finished frames are skipped).
One line per frame in BOXES.jsonl:
    {"image_id", "w", "h", "boxes": [[cls, conf, x1, y1, x2, y2], ...]}
or  {"image_id", "error": "..."} for a frame that could not be read.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import frame_moves  # noqa: E402


def gpu_used_mib():
    out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total',
                          '--format=csv,noheader,nounits'],
                         capture_output=True, text=True).stdout.split('\n')[0]
    used, total = (int(v) for v in out.split(','))
    return used, total


def decode(job, side):
    """-> (image_id, w, h, BGR array or None, error). The frame as a sweep
    reads it, with the JPEG's own reduced decode when the frame is large."""
    import io
    import numpy as np
    from PIL import Image
    iid, path = job
    try:
        raw = frame_moves.read_bytes(path)
        im = Image.open(io.BytesIO(raw))
        w, h = im.size
        r = 1
        for cand in (8, 4, 2):
            if max(w, h) / cand >= side:
                r = cand
                break
        if r > 1:
            im.draft('RGB', (math.ceil(w / r), math.ceil(h / r)))
        im.load()
        if im.mode != 'RGB':
            im = im.convert('RGB')
        arr = np.ascontiguousarray(np.asarray(im, dtype=np.uint8)[:, :, ::-1])
        return iid, w, h, arr, None
    except Exception as e:      # noqa: BLE001  (an unreadable frame is a row)
        return iid, 0, 0, None, '%s: %s' % (type(e).__name__, str(e)[:120])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--weights', required=True)
    ap.add_argument('--frames', required=True,
                    help='JSON list of [image_id, path]')
    ap.add_argument('--out', required=True)
    ap.add_argument('--imgsz', type=int, default=1280)
    ap.add_argument('--conf', type=float, default=0.05)
    ap.add_argument('--max-det', type=int, default=256)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--device', default='0')
    ap.add_argument('--gpu-free-mib', type=int, default=4500)
    ap.add_argument('--gpu-max-mib', type=int, default=14800)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()

    with open(a.frames) as fh:
        frames = [(str(i), p) for i, p in json.load(fh)]
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as fh:
            for line in fh:
                if line.strip():
                    done.add(json.loads(line)['image_id'])
    todo = [f for f in frames if f[0] not in done]
    if a.limit:
        todo = todo[:a.limit]
    print('v2boxes: %d frames, %d done, %d to do' % (len(frames), len(done),
                                                      len(todo)), flush=True)
    if not todo:
        return
    on_gpu = a.device != 'cpu'
    if on_gpu:
        used, total = gpu_used_mib()
        if total - used < a.gpu_free_mib:
            raise SystemExit('v2boxes: only %d MiB free on the GPU, want %d: '
                             'not starting' % (total - used, a.gpu_free_mib))
    stop = threading.Event()

    def guard():
        while not stop.is_set():
            used, _ = gpu_used_mib()
            if used > a.gpu_max_mib:
                print('v2boxes: GPU at %d MiB, above %d: stopping (start '
                      'again later, finished frames are kept)'
                      % (used, a.gpu_max_mib), flush=True)
                stop.set()
                os._exit(3)
            time.sleep(2)
    if on_gpu:
        threading.Thread(target=guard, daemon=True).start()

    from ultralytics import YOLO
    model = YOLO(a.weights)
    t0, n, nbox = time.time(), 0, 0
    chunks = [todo[i:i + a.batch] for i in range(0, len(todo), a.batch)]
    with ThreadPoolExecutor(a.workers) as ex, open(a.out, 'a') as out:
        def load(chunk):
            return [decode(j, a.imgsz) for j in chunk]
        ahead = max(2, a.workers // 2)
        pending = [ex.submit(load, c) for c in chunks[:ahead]]
        nxt = ahead
        while pending:
            items = pending.pop(0).result()
            if nxt < len(chunks):
                pending.append(ex.submit(load, chunks[nxt]))
                nxt += 1
            good = [it for it in items if it[3] is not None]
            for iid, _, _, arr, err in items:
                if arr is None:
                    out.write(json.dumps({'image_id': iid, 'error': err}) + '\n')
            if good:
                res = model.predict([g[3] for g in good], imgsz=a.imgsz,
                                    conf=a.conf, max_det=a.max_det,
                                    half=on_gpu, device=a.device,
                                    verbose=False)
                for (iid, w, h, arr, _), r in zip(good, res):
                    sx, sy = w / arr.shape[1], h / arr.shape[0]
                    b = r.boxes
                    rows = []
                    for xyxy, conf, cls in zip(b.xyxy.tolist(), b.conf.tolist(),
                                               b.cls.tolist()):
                        rows.append([int(cls), round(conf, 4),
                                     round(xyxy[0] * sx, 2), round(xyxy[1] * sy, 2),
                                     round(xyxy[2] * sx, 2), round(xyxy[3] * sy, 2)])
                    nbox += len(rows)
                    out.write(json.dumps({'image_id': iid, 'w': w, 'h': h,
                                          'boxes': rows}) + '\n')
            n += len(items)
            if n % (a.batch * 100) == 0:
                out.flush()
                el = time.time() - t0
                print('  %d/%d frames, %d boxes, %.1f frames/s, %.0f min left'
                      % (n, len(todo), nbox, n / el,
                         (len(todo) - n) / max(n / el, 1e-9) / 60), flush=True)
    stop.set()
    print('v2boxes: %d frames in %.0f s, %d boxes -> %s'
          % (n, time.time() - t0, nbox, a.out), flush=True)


if __name__ == '__main__':
    main()
