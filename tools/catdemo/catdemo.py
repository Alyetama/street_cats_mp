#!/usr/bin/env python3
"""One demo run of a cat model, for the dashboard's Models tab.

    <python with torch> tools/catdemo/catdemo.py SPEC.json

Started by the dashboard for one dropped picture and gone when it has
answered: nothing stays loaded between two pictures, on the GPU or off it.

The dashboard chooses the device and says so in SPEC.json. "cpu" is always
possible; the dashboard starts it with CUDA_VISIBLE_DEVICES empty and this
script refuses to run otherwise. "cuda" is chosen only when the card has
room to spare, and then this process may not allocate more than `mem_mib`:
if it needs more it fails by itself, without touching anyone else's job, and
the dashboard runs the picture again on the CPU.

SPEC.json (written by the dashboard; this file holds no path):

    {"stage": "detect", "device": "cpu" | "cuda", "mem_mib": 2400,
     "image": ..., "out": ..., "out_dir": ..., "weights": ..., "imgsz": 1280,
     "conf": 0.05, "iou": 0.9, "max_det": 256, "keep": ["cat"] | null,
     "preview": 1600, "threads": 8, "yolo_cfg": ...}

    {"stage": "gate", "device": ..., "mem_mib": 3800, "image": ..., "out": ...,
     "out_dir": ..., "model_dir": ..., "boxes": [[x1, y1, x2, y2], ...],
     "paths": [<tools/catgate>], "threads": 8}

`detect` runs the detector's .pt weights (the sweep ran the TensorRT engine
exported from them) under the interpreter the sweep uses; `gate` runs the
cat pipeline's own catgate_vit under the gate's interpreter, on crops cut the
way the gate stage cuts them. The answer is one JSON document written to
`out`; on failure it is {"ok": false, "error": ...}, with "input": true when
the fault is the picture itself. Pictures it makes (the
preview of the frame, the crop the gate saw of each box) are written into
`out_dir` and named in the answer.

The picture is turned upright by its EXIF orientation first. The sweep does
not do that (street-level frames carry none); a phone photo dropped on the
page would otherwise reach the model on its side. Boxes are in the upright
picture's pixels, and both stages decode it the same way.
"""
import io
import json
import os
import sys
import time

T0 = time.time()


class BadPicture(Exception):
    """The file is not a picture this can read: no other device will help."""


def upright(path):
    """The picture as RGB, turned by its EXIF orientation."""
    from PIL import Image, ImageOps
    Image.MAX_IMAGE_PIXELS = 200_000_000
    try:
        with open(path, "rb") as fh:
            im = Image.open(io.BytesIO(fh.read()))
        im.load()
    except Exception:  # noqa: BLE001 -- PIL raises a dozen kinds for a bad file
        raise BadPicture("that file could not be read as a picture") from None
    im = ImageOps.exif_transpose(im)
    if im.mode != "RGB":
        im = im.convert("RGB")
    return im


def save_jpeg(im, path, side, quality=85):
    """Write the picture no larger than `side` on its long edge; its size."""
    from PIL import Image
    if not isinstance(im, Image.Image):
        im = Image.fromarray(im)
    im = im.convert("RGB")
    im.thumbnail((side, side))
    im.save(path, "JPEG", quality=quality)
    return list(im.size)


def detect(spec):
    import numpy as np
    os.environ["YOLO_CONFIG_DIR"] = spec["yolo_cfg"]     # never the shared settings file
    im = upright(spec["image"])
    w, h = im.size
    from ultralytics import YOLO
    try:
        from ultralytics import settings
        if settings.get("sync"):
            settings.update({"sync": False})             # no usage pings from a demo
    except Exception:  # noqa: BLE001
        pass
    t1 = time.time()
    net = YOLO(spec["weights"])
    names = dict(net.names)
    t2 = time.time()
    bgr = np.ascontiguousarray(np.asarray(im)[:, :, ::-1])
    r = net.predict(bgr, imgsz=int(spec["imgsz"]), conf=float(spec["conf"]),
                    iou=float(spec["iou"]), max_det=int(spec["max_det"]),
                    device=0 if spec["device"] == "cuda" else "cpu", verbose=False)[0]
    keep = set(spec.get("keep") or [])
    dets = []
    for b, c, k in zip(r.boxes.xyxy.cpu().tolist(), r.boxes.conf.cpu().tolist(),
                       r.boxes.cls.cpu().tolist()):
        name = names.get(int(k), str(int(k)))
        if keep and name not in keep:
            continue
        dets.append({"box": [round(v, 1) for v in b], "conf": round(float(c), 4), "cls": name})
    dets.sort(key=lambda d: -d["conf"])
    size = save_jpeg(im, os.path.join(spec["out_dir"], "preview.jpg"),
                     int(spec.get("preview") or 1600))
    return {"ok": True, "width": w, "height": h, "detections": dets,
            "preview": "preview.jpg", "preview_size": size,
            "timing": {"load": round(t2 - t1, 2), "run": round(time.time() - t2, 2)}}


def gate(spec):
    for p in spec.get("paths") or []:
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import catgate_vit as cv
    im = upright(spec["image"])
    w, h = im.size
    t1 = time.time()
    net, cfg, dev = cv.load(spec["model_dir"], spec["device"])
    fwd = cv.Forward(net, cfg, dev)
    if spec["device"] == "cpu":
        # the fixed batch of 32 padded crops exists to match the GPU's
        # half-precision batch shape; on the CPU it would be minutes for one box
        fwd.batch = min(fwd.batch, 4)
    t2 = time.time()
    crops = []
    for i, box in enumerate(spec["boxes"]):
        r = cv.rect_gate(box, w, h)
        if r is None:
            continue                                     # under the gate's smallest side
        cr = im.crop(r)
        cr.load()
        crops.append((i, cv.prep_crop(cr, fwd.res)))
    out = [None] * len(spec["boxes"])
    for s in range(0, len(crops), fwd.batch):
        part = crops[s:s + fwd.batch]
        p = fwd([a for _, a in part]).float().cpu().numpy()
        for (i, a), v in zip(part, p):
            name = "crop_%d.jpg" % i
            save_jpeg(a, os.path.join(spec["out_dir"], name), 224)
            out[i] = {"p": round(float(v), 4), "crop": name}
    return {"ok": True, "width": w, "height": h, "gate": out, "res": fwd.res,
            "timing": {"load": round(t2 - t1, 2), "run": round(time.time() - t2, 2)}}


def main():
    spec = json.load(open(sys.argv[1]))
    try:
        if spec["device"] not in ("cpu", "cuda"):
            raise RuntimeError("device must be cpu or cuda")
        if spec["device"] == "cpu" and os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
            raise RuntimeError("a CPU demo must be started with CUDA_VISIBLE_DEVICES "
                               "set to nothing")
        import torch
        torch.set_num_threads(max(1, int(spec.get("threads") or 8)))
        peak = None
        if spec["device"] == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("this Python does not see the GPU")
            total = torch.cuda.get_device_properties(0).total_memory / 2 ** 20
            torch.cuda.set_per_process_memory_fraction(
                min(0.95, float(spec["mem_mib"]) / total))
        doc = {"detect": detect, "gate": gate}[spec["stage"]](spec)
        if spec["device"] == "cuda":
            peak = int(torch.cuda.max_memory_reserved() / 2 ** 20)
        doc["device"] = spec["device"]
        doc["peak_mib"] = peak
        doc["timing"]["total"] = round(time.time() - T0, 2)
    except BadPicture as e:
        doc = {"ok": False, "error": str(e), "input": True}
    except Exception as e:  # noqa: BLE001 -- say why, then leave
        doc = {"ok": False, "error": "%s: %s" % (type(e).__name__, str(e)[:400])}
    tmp = spec["out"] + ".part"
    with open(tmp, "w") as fh:
        json.dump(doc, fh)
    os.replace(tmp, spec["out"])
    return 0 if doc.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
