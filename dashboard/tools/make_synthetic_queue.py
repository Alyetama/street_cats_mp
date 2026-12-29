#!/usr/bin/env python3
"""Build a synthetic queue that matches the interface contract exactly.

Used to develop and test the dashboard before the candidate-mining track
delivers real queue_*.parquet files. Writes frames, crops and the queue
parquet under <root>/ so nothing touches the real candidate directory.
"""
import os
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

Image.MAX_IMAGE_PIXELS = 400_000_000

REGIONS = ["EU_W", "AS_SE", "SA_E", "AF_N"]
CAMS = [("perspective", "perspective", 1920, 1080, False),
        ("pano", "spherical", 5632, 2816, True),
        ("pano_big", "spherical", 11000, 5500, True)]


def _frame(path, w, h, seed, n_animals):
    rng = random.Random(seed)
    im = Image.new("RGB", (w, h), (28 + rng.randint(0, 40), 32 + rng.randint(0, 40), 40))
    d = ImageDraw.Draw(im)
    for _ in range(24):
        x, y = rng.randint(0, w), rng.randint(0, h)
        d.rectangle([x, y, x + rng.randint(20, w // 8), y + rng.randint(20, h // 8)],
                    fill=(rng.randint(40, 120),) * 3)
    boxes = []
    for i in range(n_animals):
        bw = rng.randint(max(24, w // 90), max(40, w // 22))
        bh = int(bw * rng.uniform(0.6, 1.1))
        x1, y1 = rng.randint(0, w - bw - 1), rng.randint(h // 3, h - bh - 1)
        d.ellipse([x1, y1, x1 + bw, y1 + bh], fill=(210, 170, 90))
        boxes.append((x1, y1, x1 + bw, y1 + bh))
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, "JPEG", quality=80)
    return boxes


def build(root, n_crop=24, n_frame=6, seed=20260905):
    rng = random.Random(seed)
    root = Path(root)
    frames_dir = root / "frames"
    crops_dir = root / "crops"
    qdir = root / "data" / "candidates"
    qdir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)
    t0 = datetime(2022, 6, 1, 9, 0, tzinfo=timezone.utc)

    rows = []
    # --- crop_label tasks: several detections per frame, few frames per seq ---
    n_seq = max(3, n_crop // 5)
    made = 0
    fi = 0
    while made < n_crop:
        seqid = "seq_%03d" % (fi % n_seq)
        cam, ctype, W, H, pano = CAMS[fi % 2]           # keep the 11000px pano for frame tasks
        image_id = "img_c%04d" % fi
        fpath = frames_dir / (image_id + ".jpg")
        nb = rng.randint(1, 3)
        gt = _frame(fpath, W, H, seed + fi, nb)
        with Image.open(fpath) as im:
            for di, (x1, y1, x2, y2) in enumerate(gt):
                if made >= n_crop:
                    break
                cpath = crops_dir / ("%s_%d.jpg" % (image_id, di))
                im.crop((x1, y1, x2, y2)).save(cpath, "JPEG", quality=88)
                sc = rng.random()
                rows.append(dict(
                    cand_id="%s_%d" % (image_id, di), task_type="crop_label",
                    image_id=image_id, det_idx=di, crop_path=str(cpath),
                    frame_path=str(fpath), x1=float(x1), y1=float(y1), x2=float(x2),
                    y2=float(y2), box_px=float(((x2 - x1) * (y2 - y1)) ** 0.5),
                    siglip_cat=sc, siglip_top1=("cat" if sc > 0.5 else "dog"),
                    siglip_top1_p=max(sc, 1 - sc),
                    llm_verdict=(["cat", "dog", "other_animal", "not_animal", "unsure"]
                                 [rng.randrange(5)] if rng.random() < 0.6 else None),
                    llm_conf=(round(rng.uniform(0.4, 0.99), 3) if rng.random() < 0.6 else None),
                    priority=round(rng.uniform(0, 1), 4),
                    source_pool=["triage_cat", "hard_negatives", "nondog_gate",
                                 "other_animals"][rng.randrange(4)],
                    stratum="%s|%s" % (REGIONS[fi % len(REGIONS)], cam),
                    seq=seqid, cell="cell_%04d" % (fi % 7),
                    iso3=["DEU", "IDN", "BRA", "MAR"][fi % 4], cam_grp=cam,
                    camera_type=ctype, ts=t0 + timedelta(minutes=7 * fi + di),
                    is_pano=bool(pano), width=W, height=H))
                made += 1
        fi += 1

    # --- frame_boxes tasks: the exhaustive recall-calibration mode ---
    for k in range(n_frame):
        cam, ctype, W, H, pano = CAMS[2] if k == 0 else CAMS[k % 2]
        image_id = "img_f%04d" % k
        fpath = frames_dir / (image_id + ".jpg")
        nb = 0 if k % 3 == 0 else rng.randint(1, 3)     # some genuinely empty frames
        _frame(fpath, W, H, seed + 500 + k, nb)
        rows.append(dict(
            cand_id="%s_f" % image_id, task_type="frame_boxes", image_id=image_id,
            det_idx=-1, crop_path=None, frame_path=str(fpath), x1=None, y1=None,
            x2=None, y2=None, box_px=None, siglip_cat=None, siglip_top1=None,
            siglip_top1_p=None, llm_verdict=None, llm_conf=None,
            priority=round(rng.uniform(0, 1), 4), source_pool="stage_b_frame",
            stratum="%s|%s" % (REGIONS[k % len(REGIONS)], cam),
            seq="seq_f%02d" % (k % 3), cell="cell_%04d" % (k % 7),
            iso3=["DEU", "IDN", "BRA", "MAR"][k % 4], cam_grp=cam, camera_type=ctype,
            ts=t0 + timedelta(hours=3 * k), is_pano=bool(pano), width=W, height=H))

    schema = pa.schema([
        ("cand_id", pa.string()), ("task_type", pa.string()), ("image_id", pa.string()),
        ("det_idx", pa.int32()), ("crop_path", pa.string()), ("frame_path", pa.string()),
        ("x1", pa.float64()), ("y1", pa.float64()), ("x2", pa.float64()), ("y2", pa.float64()),
        ("box_px", pa.float64()), ("siglip_cat", pa.float64()), ("siglip_top1", pa.string()),
        ("siglip_top1_p", pa.float64()), ("llm_verdict", pa.string()), ("llm_conf", pa.float64()),
        ("priority", pa.float64()), ("source_pool", pa.string()), ("stratum", pa.string()),
        ("seq", pa.string()), ("cell", pa.string()), ("iso3", pa.string()),
        ("cam_grp", pa.string()), ("camera_type", pa.string()),
        ("ts", pa.timestamp("us", tz="UTC")), ("is_pano", pa.bool_()),
        ("width", pa.int32()), ("height", pa.int32())])
    tbl = pa.Table.from_pylist(rows, schema=schema)
    dest = qdir / "queue_synthetic_dev.parquet"
    pq.write_table(tbl, dest, compression="zstd")
    return {"queue": str(dest), "n_rows": len(rows),
            "n_crop_tasks": sum(1 for r in rows if r["task_type"] == "crop_label"),
            "n_frame_tasks": sum(1 for r in rows if r["task_type"] == "frame_boxes"),
            "n_sequences": len({r["seq"] for r in rows}),
            "frames_dir": str(frames_dir)}


if __name__ == "__main__":
    import json
    root = sys.argv[1] if len(sys.argv) > 1 else os.environ.get(
        "CATDASH_ROOT", os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "devdata"))
    print(json.dumps(build(root), indent=2))
