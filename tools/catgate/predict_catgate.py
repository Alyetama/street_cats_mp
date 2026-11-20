#!/usr/bin/env python3
"""p(cat) for gate crops, two ways, with one trained cat gate (cv2/GPU env).

    <gpu python> -I tools/catgate/predict_catgate.py WEIGHTS JOBS.json OUT.jsonl
        [--device 0] [--batch 32] [--workers 8] [--smoke]

Called by score_catgate.py under the `gpu_python` interpreter of
data/detect/catdet_local.json (the dogdet env, ultralytics 8.4.115). For each
crop it writes p(cat) = probs[0] of

  * p_mem  -- the PRODUCTION input: the crop re-cut IN MEMORY from its source
              frame the way gate_store does it (read the bytes, PIL decode,
              convert RGB, no EXIF transpose, cut_crops' pad/clip, never
              resized, never JPEG-encoded), handed to predict() as a PIL image;
  * p_file -- the dataset file (JPEG q95) handed to predict() as a path,
              which is what ultralytics' own val does.

Both through YOLO(weights).predict(imgsz=<the checkpoint's train imgsz>,
batch 32): ultralytics' classify transform Resize(short side = imgsz) ->
CenterCrop(imgsz) -> ToTensor -> Normalize, the chain gate_store.classify_spec
accepts. Refuses (unless --smoke) a checkpoint whose names are not
{0: cat, 1: not_cat} or whose train imgsz is not 640, and any predictor
transform chain other than that one. Also reports, per crop, whether the
in-memory crop saved at q95 is byte-identical to the dataset file (framing
parity).

JOBS.json: {"frames": [[src_jpg, [[cand_id, x1, y1, x2, y2, file], ...]], ...]}.
OUT.jsonl: one {"model": {...}} line, then one line per crop.
"""
import hashlib
import io
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cut_crops import JPEG_QUALITY, cut_crops, f32  # noqa: E402

WANT_NAMES = {0: "cat", 1: "not_cat"}
WANT_IMGSZ = 640


def cut_frame(job):
    """gate_store._cut's decode + cut_crops on one frame -> [(cand_id, mode,
    size, raw pixels, q95 sha256)] (pixels, not PIL objects, cross the process
    boundary)."""
    from PIL import Image
    src, items = job
    try:
        with open(src, "rb") as fh:
            raw = fh.read()
        im = Image.open(io.BytesIO(raw))
        im.load()
        if im.mode != "RGB":
            im = im.convert("RGB")
    except Exception as exc:  # noqa: BLE001
        return [(it[0], None, None, None, "frame: %s" % str(exc)[:60]) for it in items]
    got = {c: cr for c, cr, _ in cut_crops(im, [(it[0], f32(it[1]), f32(it[2]), f32(it[3]), f32(it[4]))
                                                for it in items])}
    out = []
    for it in items:
        cr = got.get(it[0])
        if cr is None:
            out.append((it[0], None, None, None, "below_min_side"))
            continue
        buf = io.BytesIO()
        cr.save(buf, "JPEG", quality=JPEG_QUALITY)
        out.append((it[0], cr.mode, cr.size, cr.tobytes(), hashlib.sha256(buf.getvalue()).hexdigest()))
        cr.close()
    im.close()
    return out


def transform_spec(transforms, imgsz):
    ts = list(getattr(transforms, "transforms", None) or [])
    names = [type(t).__name__ for t in ts]
    if names != ["Resize", "CenterCrop", "ToTensor", "Normalize"]:
        raise SystemExit("predictor transforms %s are not Resize/CenterCrop/ToTensor/Normalize" % names)
    size = ts[0].size
    if isinstance(size, (list, tuple)) and len(size) == 1:
        size = size[0]
    crop = ts[1].size
    crop = (crop, crop) if isinstance(crop, int) else tuple(crop)
    if size != imgsz or getattr(ts[0], "max_size", None) is not None or max(crop) > size:
        raise SystemExit("predictor Resize(%r) / CenterCrop%r is not short side %d" % (ts[0].size, crop, imgsz))
    return {"chain": names, "resize_short": size, "center_crop": list(crop)}


def main(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("jobs")
    ap.add_argument("out")
    ap.add_argument("--device", default="0")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true", help="skip the names/imgsz refusals (smoke tests only)")
    a = ap.parse_args(argv)
    from PIL import Image
    from ultralytics import YOLO
    m = YOLO(a.weights)
    names = {int(k): v for k, v in m.names.items()}
    targs = (getattr(m, "ckpt", None) or {}).get("train_args") or {}
    imgsz = targs.get("imgsz")
    if not a.smoke:
        if names != WANT_NAMES:
            raise SystemExit("REFUSED: checkpoint names %s != %s" % (names, WANT_NAMES))
        if imgsz != WANT_IMGSZ:
            raise SystemExit("REFUSED: checkpoint train imgsz %r != %d" % (imgsz, WANT_IMGSZ))
    imgsz = int(imgsz or WANT_IMGSZ)
    frames = json.load(open(a.jobs))["frames"]
    items = [it for _, its in frames for it in its]

    def probs(src):
        res = m.predict(src, imgsz=imgsz, batch=a.batch, device=a.device, verbose=False)
        return [float(r.probs.data[0]) for r in res]
    p_file = {}
    for i in range(0, len(items), a.batch):
        chunk = items[i:i + a.batch]
        for it, p in zip(chunk, probs([it[5] for it in chunk])):
            p_file[it[0]] = p
    spec = transform_spec(m.predictor.transforms, imgsz)
    file_sha = {}
    for it in items:
        with open(it[5], "rb") as fh:
            file_sha[it[0]] = hashlib.sha256(fh.read()).hexdigest()
    p_mem, parity, errs = {}, {}, {}
    pend = []

    def flush():
        for (c, _), p in zip(pend, probs([im for _, im in pend])):
            p_mem[c] = p
        pend.clear()
    with ProcessPoolExecutor(a.workers) as ex:
        for out in ex.map(cut_frame, [(src, its) for src, its in frames], chunksize=2):
            for c, mode, size, px, sha in out:
                if mode is None:
                    errs[c] = sha
                    continue
                parity[c] = sha == file_sha[c]
                pend.append((c, Image.frombytes(mode, tuple(size), px)))
                if len(pend) >= a.batch:
                    flush()
    if pend:
        flush()
    spec_mem = transform_spec(m.predictor.transforms, imgsz)
    with open(a.out, "w") as fh:
        fh.write(json.dumps({"model": {"weights": a.weights, "names": names, "train_imgsz": targs.get("imgsz"),
                                       "predict_imgsz": imgsz, "transforms_files": spec,
                                       "transforms_mem": spec_mem, "batch": a.batch,
                                       "smoke": a.smoke}}) + "\n")
        for it in items:
            c = it[0]
            fh.write(json.dumps({"cand_id": c, "p_file": p_file.get(c), "p_mem": p_mem.get(c),
                                 "recut_equal_file": parity.get(c), "error": errs.get(c)}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
