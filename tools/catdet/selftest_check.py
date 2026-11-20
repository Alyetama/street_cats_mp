#!/usr/bin/env python3
"""Mutation self-test for check_catdet.py: break each invariant in a temporary
copy of the built dataset and prove the matching check FAILS.

    python tools/catdet/selftest_check.py

The copy lives in data/detect/catdet_selftest_tmp/ (removed afterwards).
Images are HARD LINKS to the real build, so a mutation that changes an image
always unlinks it first and writes a new file -- never writes through a link.
Labels, manifests, the report, the yaml, the reservation and the hidden-cat
store are real copies (copy2, so mtimes survive). First an unmodified copy must
pass every check; then every mutation must make exit != 0 AND turn its target
check to FAIL. Checks run in --quick mode (manifest sha256, header-only image
open, no re-decode), except the mutations aimed at image decoding and pixels.

Besides the builder's own cases, it carries every mutation the 2026-11-18
reviews showed slipping past the first checker (label cy/w/h changed, a dog's
box written over a cat line, two images swapped, a test frame's pixels written
over a train background, a 640->1280 upscale, a 1280x1280 letterbox, an entry
removed from flagged.json, an EXIF rotation) and the fixes' own invariants
(test uploaders only, co-captures, the loose-merge and latest-redraw box rule,
the raw hidden-cat detections).
"""
import io
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import catdet_common as C  # noqa: E402
import check_catdet as K  # noqa: E402

TMP = C.DETECT / "catdet_selftest_tmp"


def clone(dst):
    ds, te = dst / C.NAME, dst / C.TEST_DIR.name
    for src, out in ((C.DATASET_DIR, ds), (C.TEST_DIR, te)):
        for root, dirs, files in os.walk(src):
            rel = Path(root).relative_to(src)
            (out / rel).mkdir(parents=True, exist_ok=True)
            for f in files:
                s, d = Path(root) / f, out / rel / f
                if s.suffix == ".jpg":
                    os.link(s, d)
                else:
                    shutil.copy2(s, d)
    y = (ds / "dataset.yaml").read_text().replace(str(C.DATASET_DIR), str(ds))
    st = os.stat(C.DATASET_DIR / "dataset.yaml")
    (ds / "dataset.yaml").write_text(y)
    os.utime(ds / "dataset.yaml", (st.st_atime, st.st_mtime))
    shutil.copy2(C.RESERVATION, dst / "reservation.json")
    os.chmod(dst / "reservation.json", 0o644)
    shutil.copy2(C.HIDDEN_STORE, dst / "hidden.json")
    return {"dst": dst, "ds": ds, "te": te, "res": dst / "reservation.json",
            "hid": dst / "hidden.json"}


def run_check(ctx, quick=True):
    args = ["--dataset", str(ctx["ds"]), "--test", str(ctx["te"]),
            "--reservation", str(ctx["res"]), "--hidden", str(ctx["hid"])]
    if quick:
        args.append("--quick")
    rc = K.main(args)
    return rc, [n for n, ok in K.RESULTS if not ok]


# ── helpers on a clone ──────────────────────────────────────────────────────

def manifest(ctx):
    import pyarrow.parquet as pq
    return pq.read_table(str(ctx["ds"] / "manifest.parquet")).to_pylist()


def write_manifest(ctx, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq
    pq.write_table(pa.Table.from_pylist(rows), str(ctx["ds"] / "manifest.parquet"))


def paths(ctx, row):
    sp = row["split"]
    base = ctx["te"] if sp == "test" else ctx["ds"]
    sub = "" if sp == "test" else sp
    i = row["image_id"]
    return base / "images" / sub / (i + ".jpg"), base / "labels" / sub / (i + ".txt")


def move(ctx, image_id, to):
    rows = manifest(ctx)
    for r in rows:
        if r["image_id"] == image_id:
            im, lb = paths(ctx, r)
            r["split"] = to
            im2, lb2 = paths(ctx, r)
            os.rename(im, im2)
            shutil.move(str(lb), str(lb2))
    write_manifest(ctx, rows)


def pick(ctx, split, cats=True):
    for r in sorted(manifest(ctx), key=lambda r: r["image_id"]):
        if r["split"] == split and (r["n_cats"] > 0) == cats:
            return r
    raise RuntimeError("no %s frame with cats=%s" % (split, cats))


def replace_image(path, data):
    os.unlink(path)                       # never write through the hard link
    with open(path, "wb") as fh:
        fh.write(data)


# ── mutations: (name, target check, function) ───────────────────────────────

def m_extra_line(ctx):
    _, lb = paths(ctx, pick(ctx, "train"))
    with open(lb, "a") as fh:
        fh.write("0 0.100000 0.100000 0.050000 0.050000\n")


def m_drop_cat_line(ctx):
    _, lb = paths(ctx, pick(ctx, "val"))
    lines = lb.read_text().splitlines(True)
    lb.write_text("".join(lines[1:]))


def m_box_from_dog(ctx):
    import pyarrow as pa
    import pyarrow.parquet as pq
    rows = manifest(ctx)
    bx = pq.read_table(str(ctx["ds"] / "boxes.parquet")).to_pylist()
    con = C.open_labels_ro()
    for r in rows:
        if r["n_cats"] and json.loads(r["others"]).get("dog"):
            ids = r["cand_ids"].split(",")
            q = "SELECT cand_id FROM labels WHERE label='dog' AND cand_id IN (%s)" % \
                ",".join("?" * len(ids))
            dog = con.execute(q, ids).fetchone()[0]
            for b in bx:
                if b["image_id"] == r["image_id"]:
                    b["cand_ids"] = dog
                    break
            break
    else:
        raise RuntimeError("no cat frame with a dog")
    pq.write_table(pa.Table.from_pylist(bx), str(ctx["ds"] / "boxes.parquet"))


def m_machine_src(ctx):
    rows = manifest(ctx)
    rows[0]["src"] = str(C.DETECT / "bootstrap_v1" / "images" / "train" / (rows[0]["image_id"] + "_0.jpg"))
    write_manifest(ctx, rows)


def m_test_into_train(ctx):
    move(ctx, pick(ctx, "test")["image_id"], "train")


def m_sha_cross(ctx):
    rows = manifest(ctx)
    t = next(r for r in rows if r["split"] == "train")
    v = next(r for r in rows if r["split"] == "val")
    v["sha256"] = t["sha256"]
    write_manifest(ctx, rows)


def m_dhash_cross(ctx):
    t = pick(ctx, "train")
    v = pick(ctx, "val")
    data = paths(ctx, t)[0].read_bytes()
    replace_image(paths(ctx, v)[0], data)


def m_near_dup_cross(ctx):
    """A train image re-encoded (JPEG q60, not byte-identical) as a val image."""
    from PIL import Image
    t = pick(ctx, "train")
    v = pick(ctx, "val")
    with Image.open(paths(ctx, t)[0]) as im:
        buf = io.BytesIO()
        im.convert("RGB").save(buf, "JPEG", quality=60)
    replace_image(paths(ctx, v)[0], buf.getvalue())


def m_capture_twin_cross(ctx):
    rows = manifest(ctx)
    tr = [r for r in rows if r["split"] == "train"]
    pairs = C.capture_twins([(r["image_id"], {"creator": r["creator"], "ts": r["ts"],
                                               "lon": r["lon"], "lat": r["lat"]}) for r in tr])
    if not pairs:
        raise RuntimeError("no capture-twin pair in train")
    move(ctx, pairs[0][1], "val")


def m_seq_cross(ctx):
    from collections import Counter
    rows = manifest(ctx)
    n = Counter(r["seq"] for r in rows if r["split"] == "train")
    r = next(r for r in rows if r["split"] == "train" and n[r["seq"]] >= 2)
    move(ctx, r["image_id"], "val")


def m_bg_share(ctx):
    rows = manifest(ctx)
    bgs = [r for r in rows if r["split"] == "train" and r["is_bg"]]
    drop = {r["image_id"] for r in bgs[: int(len(bgs) * 0.6)]}
    for r in rows:
        if r["image_id"] in drop:
            im, lb = paths(ctx, r)
            os.unlink(im)
            os.unlink(lb)
    write_manifest(ctx, [r for r in rows if r["image_id"] not in drop])


def m_bg_per_seq(ctx):
    """Turn cat frames of one sequence into backgrounds (empty label files)
    until that sequence holds BG_PER_SEQ + 1 backgrounds."""
    from collections import Counter
    rows = manifest(ctx)
    for sp in ("train", "val", "test"):
        rs = [r for r in rows if r["split"] == sp]
        nbg = Counter(r["seq"] for r in rs if r["is_bg"])
        nall = Counter(r["seq"] for r in rs)
        seq = next((q for q in sorted(nall) if nbg[q] >= 1 and nall[q] > C.BG_PER_SEQ), None)
        if seq is None:
            continue
        need = C.BG_PER_SEQ + 1 - nbg[seq]
        for r in rs:
            if need and r["seq"] == seq and not r["is_bg"]:
                paths(ctx, r)[1].write_text("")
                need -= 1
        return
    raise RuntimeError("no sequence with a background and %d+ frames" % (C.BG_PER_SEQ + 1))


def m_hidden_flag(ctx):
    doc = json.load(open(ctx["hid"]))
    r = pick(ctx, "val")
    doc["frames"][r["image_id"]] = {"role": "cat_frame", "boxes": [[0, 0, 10, 10, 0.9, 15]]}
    json.dump(doc, open(ctx["hid"], "w"))


def m_class_1(ctx):
    _, lb = paths(ctx, pick(ctx, "train"))
    lines = lb.read_text().splitlines(True)
    lines[0] = "1" + lines[0][1:]
    lb.write_text("".join(lines))


def m_bad_format(ctx):
    _, lb = paths(ctx, pick(ctx, "train"))
    lines = lb.read_text().splitlines(True)
    p = lines[0].split()
    p[3] = "1.300000"
    lines[0] = " ".join(p) + "\n"
    lb.write_text("".join(lines))


def m_not_1280(ctx):
    from PIL import Image
    import io
    im_path = paths(ctx, pick(ctx, "val"))[0]
    with Image.open(im_path) as im:
        small = im.resize((im.width * 1000 // max(im.size), im.height * 1000 // max(im.size)))
    buf = io.BytesIO()
    small.save(buf, "JPEG", quality=95)
    replace_image(im_path, buf.getvalue())


def m_unreadable(ctx):
    replace_image(paths(ctx, pick(ctx, "train", cats=False))[0], b"\xff\xd8not a jpeg" * 50)


def m_missing_label(ctx):
    os.unlink(paths(ctx, pick(ctx, "train"))[1])


def m_report_count(ctx):
    p = ctx["ds"] / "build_report.json"
    st = os.stat(p)
    doc = json.load(open(p))
    doc["splits"]["train"]["cats"] += 1
    json.dump(doc, open(p, "w"))
    os.utime(p, (st.st_atime, st.st_mtime))


def m_yaml_test_key(ctx):
    p = ctx["ds"] / "dataset.yaml"
    p.write_text(p.read_text() + "test: %s\n" % (ctx["te"] / "images"))


def m_yaml_val_is_test(ctx):
    p = ctx["ds"] / "dataset.yaml"
    p.write_text(p.read_text().replace("val: images/val", "val: ../%s/images" % ctx["te"].name))


def m_reservation_changed(ctx):
    with open(ctx["res"], "a") as fh:
        fh.write("\n")


def m_reservation_newer(ctx):
    t = time.time() + 3600
    os.utime(ctx["res"], (t, t))


# ── mutations from the reviews (each slipped past the first checker) ────────

def _first(ctx, pred):
    for r in sorted(manifest(ctx), key=lambda r: r["image_id"]):
        if pred(r):
            return r
    raise RuntimeError("no frame matches")


def _save_jpeg(img, path, **kw):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=95, **kw)
    replace_image(path, buf.getvalue())


def _set_line(ctx, r, k, values):
    lb = paths(ctx, r)[1]
    lines = lb.read_text().splitlines()
    p = lines[k].split()
    for idx, v in values.items():
        p[idx] = "%.6f" % v
    lines[k] = " ".join(p)
    lb.write_text("\n".join(lines) + "\n")


def m_label_y_wh_shift(ctx):
    r = _first(ctx, lambda r: r["split"] == "train" and r["n_cats"] == 1)
    p = paths(ctx, r)[1].read_text().split()
    _set_line(ctx, r, 0, {2: min(0.9, float(p[2]) + 0.3), 3: float(p[3]) * 3, 4: float(p[4]) * 0.3})


def m_dog_box_as_cat(ctx):
    """A cat frame that also holds a human dog: the cat line becomes the dog's
    box, keeping the cat's cx (the first checker compared only cx)."""
    con = C.open_labels_ro()
    for r in sorted(manifest(ctx), key=lambda r: r["image_id"]):
        if r["split"] != "train" or r["n_cats"] != 1 or not json.loads(r["others"]).get("dog"):
            continue
        ids = r["cand_ids"].split(",")
        row = con.execute("SELECT t.x1, t.y1, t.x2, t.y2 FROM tasks t JOIN labels l USING(cand_id) "
                          "WHERE l.label = 'dog' AND t.cand_id IN (%s)" % ",".join("?" * len(ids)),
                          ids).fetchone()
        x1, y1, x2, y2 = (v * k for v, k in zip(row, (r["scale"], r["scale_y"]) * 2))
        _set_line(ctx, r, 0, {2: 0.5 * (y1 + y2) / r["out_h"], 3: (x2 - x1) / r["out_w"],
                              4: (y2 - y1) / r["out_h"]})
        return
    raise RuntimeError("no train frame with one cat and a dog")


def m_dup_label_line(ctx):
    r = _first(ctx, lambda r: r["split"] == "train" and r["n_cats"] == 1)
    lb = paths(ctx, r)[1]
    lb.write_text(lb.read_text() * 2)


def m_upscaled_640(ctx):
    from PIL import Image
    p = paths(ctx, _first(ctx, lambda r: r["split"] == "train" and r["n_cats"] == 1))[0]
    with Image.open(p) as im:
        im.load()
        sz = im.size
        small = im.resize((sz[0] // 2, sz[1] // 2))
    _save_jpeg(small.resize(sz, Image.BILINEAR), p)


def m_letterboxed_square(ctx):
    from PIL import Image
    p = paths(ctx, _first(ctx, lambda r: r["split"] == "train" and r["n_cats"] == 1
                          and r["out_h"] < 1100))[0]
    with Image.open(p) as im:
        im.load()
        canvas = Image.new("RGB", (1280, 1280), (114, 114, 114))
        canvas.paste(im, (0, (1280 - im.size[1]) // 2))
    _save_jpeg(canvas, p)


def m_swap_two_train_images(ctx):
    by = {}
    for r in sorted(manifest(ctx), key=lambda r: r["image_id"]):
        if r["split"] == "train" and r["n_cats"] >= 1:
            by.setdefault((r["out_w"], r["out_h"]), []).append(r)
    a, b = next(v for v in by.values() if len(v) >= 2)[:2]
    pa, pb = paths(ctx, a)[0], paths(ctx, b)[0]
    da, db = pa.read_bytes(), pb.read_bytes()
    replace_image(pa, db)
    replace_image(pb, da)


def _disguise(ctx):
    """A test cat frame's pixels, cropped 4% and re-encoded, written over a
    same-size train background. Returns (train row, new bytes)."""
    from PIL import Image
    rows = manifest(ctx)
    tr = {(r["out_w"], r["out_h"]): r for r in rows if r["split"] == "train" and r["is_bg"]}
    t = next(r for r in sorted(rows, key=lambda r: r["image_id"])
             if r["split"] == "test" and r["n_cats"] and (r["out_w"], r["out_h"]) in tr)
    b = tr[(t["out_w"], t["out_h"])]
    with Image.open(paths(ctx, t)[0]) as im:
        im.load()
        W, H = im.size
        dx, dy = int(W * .04), int(H * .04)
        im2 = im.crop((dx, dy, W - dx, H - dy)).resize((W, H), Image.BILINEAR)
    _save_jpeg(im2, paths(ctx, b)[0])
    return b


def m_test_image_disguised_in_train(ctx):
    _disguise(ctx)


def m_disguised_and_manifest_updated(ctx):
    """The same, with the manifest's img_sha256/dhash rewritten to match, so
    only the fresh re-decode from the source can tell."""
    b = _disguise(ctx)
    p = paths(ctx, b)[0]
    rows = manifest(ctx)
    for r in rows:
        if r["image_id"] == b["image_id"]:
            r["img_sha256"] = C.sha256_file(p)
            r["dhash"] = "%016x" % C.dhash(str(p))
            r["dhash256"] = "%064x" % C.dhash256(str(p))
    write_manifest(ctx, rows)


def m_hidden_store_entry_removed(ctx):
    doc = json.load(open(ctx["hid"]))
    k = sorted(doc["frames"])[0]
    del doc["frames"][k]
    doc["n_flagged"] -= 1
    json.dump(doc, open(ctx["hid"], "w"))


def m_hidden_raw_new_detection(ctx):
    """A raw COCO cat detection far from every human box on an included frame
    (screen_raw.jsonl copied next to the clone's store and edited)."""
    r = _first(ctx, lambda r: r["split"] == "val" and r["n_cats"] >= 1)
    out = []
    with open(C.HIDDEN_RAW) as fh:
        for ln in fh:
            d = json.loads(ln)
            if d["image_id"] == r["image_id"]:
                d["dets"] = d.get("dets", []) + [[1.0, 1.0, 40.0, 40.0, 0.9, 15]]
            out.append(json.dumps(d))
    (ctx["hid"].with_name(C.HIDDEN_RAW.name)).write_text("\n".join(out) + "\n")


def m_exif_rotate(ctx):
    from PIL import Image
    p = paths(ctx, _first(ctx, lambda r: r["split"] == "train" and r["n_cats"] == 1))[0]
    with Image.open(p) as im:
        im.load()
        ex = Image.Exif()
        ex[0x0112] = 6
        img = im.copy()
    _save_jpeg(img, p, exif=ex.tobytes())


def m_nonreserved_seq_in_test(ctx):
    """A whole train sequence (a non-reserved uploader) moved into test."""
    from collections import Counter
    rows = manifest(ctx)
    n = Counter(r["seq"] for r in rows if r["split"] == "train")
    seq = next(r["seq"] for r in sorted(rows, key=lambda r: r["image_id"])
               if r["split"] == "train" and r["n_cats"] and n[r["seq"]] == 1)
    for r in rows:
        if r["seq"] == seq:
            move(ctx, r["image_id"], "test")


def m_co_capture_across(ctx):
    """One frame of a different-creator co-capture pair moved to another split."""
    rows = manifest(ctx)
    pairs = C.co_captures([(r["image_id"], {"creator": r["creator"], "ts": r["ts"],
                                            "lon": r["lon"], "lat": r["lat"]}) for r in rows])
    sp = {r["image_id"]: r["split"] for r in rows}
    x, y = next((x, y) for x, y in pairs if sp[x] == sp[y])
    move(ctx, y, "val" if sp[y] != "val" else "train")


def _rewrite_box(ctx, image_id, box_px, why):
    """Write `box_px` (source px) into boxes.parquet and the label line of the
    box whose rule is `why` on frame `image_id` -- consistently, so only the
    box rule itself can object."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    bp = ctx["ds"] / "boxes.parquet"
    bx = pq.read_table(str(bp)).to_pylist()
    r = next(r for r in manifest(ctx) if r["image_id"] == image_id)
    b = next(b for b in bx if b["image_id"] == image_id and b["rule"] == why)
    kx, ky = r["scale"], r["scale_y"]
    old = (0.5 * (b["x1"] + b["x2"]) * kx / r["out_w"], 0.5 * (b["y1"] + b["y2"]) * ky / r["out_h"])
    lb = paths(ctx, r)[1]
    lines = lb.read_text().splitlines()
    k = min(range(len(lines)), key=lambda i: abs(float(lines[i].split()[1]) - old[0])
            + abs(float(lines[i].split()[2]) - old[1]))
    x1, y1, x2, y2 = box_px
    lines[k] = "0 %.6f %.6f %.6f %.6f" % (0.5 * (x1 + x2) * kx / r["out_w"],
                                         0.5 * (y1 + y2) * ky / r["out_h"],
                                         (x2 - x1) * kx / r["out_w"], (y2 - y1) * ky / r["out_h"])
    lb.write_text("\n".join(lines) + "\n")
    b.update({"x1": x1, "y1": y1, "x2": x2, "y2": y2})
    pq.write_table(pa.Table.from_pylist(bx), str(bp))


def _member_rows(cand_ids):
    con = C.open_labels_ro()
    out = []
    for cid in cand_ids.split(","):
        x1, y1, x2, y2, cb, at = con.execute(
            "SELECT t.x1, t.y1, t.x2, t.y2, l.crop_box, l.labeled_at FROM tasks t "
            "JOIN labels l USING(cand_id) WHERE t.cand_id = ?", (cid,)).fetchone()
        box = (x1, y1, x2, y2)
        if cb:
            d = json.loads(cb)
            box = (d["x1"], d["y1"], d["x2"], d["y2"])
        out.append({"box": tuple(float(v) for v in box), "corrected": bool(cb), "labeled_at": at})
    return out


def m_loose_median_box(ctx):
    """A smallest_nested group written with detect_build's median instead."""
    import pyarrow.parquet as pq
    bx = pq.read_table(str(ctx["ds"] / "boxes.parquet")).to_pylist()
    b = next(b for b in sorted(bx, key=lambda b: b["image_id"])
             if b["rule"] == "smallest_nested" and b["split"] in ("train", "val"))
    mem = _member_rows(b["cand_ids"])
    med = tuple(C._median([m["box"][k] for m in mem]) for k in range(4))
    _rewrite_box(ctx, b["image_id"], med, "smallest_nested")


def m_redraw_not_latest(ctx):
    """Of two redraws, the EARLIER one written."""
    import pyarrow.parquet as pq
    bx = pq.read_table(str(ctx["ds"] / "boxes.parquet")).to_pylist()
    b = next(b for b in sorted(bx, key=lambda b: b["image_id"]) if b["rule"] == "redraw_latest")
    mem = [m for m in _member_rows(b["cand_ids"]) if m["corrected"]]
    early = min(mem, key=lambda m: m["labeled_at"])
    _rewrite_box(ctx, b["image_id"], early["box"], "redraw_latest")


MUTATIONS = [
    ("extra_box_line", "boxes_trace_to_human_rows", m_extra_line, True),
    ("human_cat_unboxed", "boxes_trace_to_human_rows", m_drop_cat_line, True),
    ("box_from_dog_row", "boxes_trace_to_human_rows", m_box_from_dog, True),
    ("machine_source_frame", "no_machine_only_source", m_machine_src, True),
    ("test_frame_in_train", "test_isolated", m_test_into_train, True),
    ("sha256_twin_across", "no_hash_twins_across_splits", m_sha_cross, True),
    ("dhash_twin_across", "no_hash_twins_across_splits", m_dhash_cross, True),
    ("near_dup_reencoded_across", "no_hash_twins_across_splits", m_near_dup_cross, True),
    ("capture_twin_across", "no_capture_twin_across_splits", m_capture_twin_cross, True),
    ("sequence_in_two_splits", "sequence_disjoint", m_seq_cross, True),
    ("background_share_low", "background_share_and_per_seq", m_bg_share, True),
    ("three_bg_in_one_seq", "background_share_and_per_seq", m_bg_per_seq, True),
    ("hidden_cat_flagged", "no_hidden_cat_frame", m_hidden_flag, True),
    ("second_class", "single_class_0", m_class_1, True),
    ("coord_out_of_range", "label_line_format", m_bad_format, True),
    ("image_not_1280", "images_1280_and_open", m_not_1280, True),
    ("image_unreadable", "images_1280_and_open", m_unreadable, False),
    ("label_missing", "image_label_1to1", m_missing_label, True),
    ("report_count_off", "counts_equal_build_report", m_report_count, True),
    ("yaml_lists_test", "test_dir_not_in_yaml", m_yaml_test_key, True),
    ("yaml_val_is_test", "dataset_yaml_train_val_only", m_yaml_val_is_test, True),
    ("reservation_edited", "reservation_older_and_unchanged", m_reservation_changed, True),
    ("reservation_newer", "reservation_older_and_unchanged", m_reservation_newer, True),
    # from the reviews
    ("label_y_wh_shift", "boxes_trace_to_human_rows", m_label_y_wh_shift, True),
    ("dog_box_as_cat_line", "boxes_trace_to_human_rows", m_dog_box_as_cat, True),
    ("dup_label_line", "boxes_trace_to_human_rows", m_dup_label_line, True),
    ("upscaled_640", "images_match_manifest", m_upscaled_640, True),
    ("letterboxed_square", "images_match_manifest", m_letterboxed_square, True),
    ("swap_two_train_images", "images_match_manifest", m_swap_two_train_images, True),
    ("test_pixels_in_train_bg", "images_match_manifest", m_test_image_disguised_in_train, True),
    ("test_pixels_manifest_forged", "pixels_match_sweep_decode", m_disguised_and_manifest_updated, False),
    ("hidden_store_entry_removed", "no_hidden_cat_frame", m_hidden_store_entry_removed, True),
    ("hidden_raw_new_detection", "no_hidden_cat_frame", m_hidden_raw_new_detection, True),
    ("exif_orientation_6", "images_match_manifest", m_exif_rotate, True),
    ("exif_orientation_6_pixels", "pixels_match_sweep_decode", m_exif_rotate, False),
    ("nonreserved_seq_in_test", "test_uploaders_reserved_only", m_nonreserved_seq_in_test, True),
    ("co_capture_across", "no_co_capture_across_splits", m_co_capture_across, True),
    ("loose_median_box", "boxes_trace_to_human_rows", m_loose_median_box, True),
    ("redraw_not_latest", "boxes_trace_to_human_rows", m_redraw_not_latest, True),
]


def main():
    if TMP.exists():
        shutil.rmtree(TMP)
    TMP.mkdir(parents=True)
    results = []
    try:
        ctx = clone(TMP / "control")
        rc, fails = run_check(ctx)
        results.append(("control (unmodified copy)", "all pass", rc == 0 and not fails, fails))
        shutil.rmtree(ctx["dst"])
        for name, target, fn, quick in MUTATIONS:
            ctx = clone(TMP / name)
            print("\n--- mutation %s (expect FAIL %s)" % (name, target), flush=True)
            try:
                fn(ctx)
                rc, fails = run_check(ctx, quick=quick)
                results.append((name, target, rc != 0 and target in fails, fails))
            except Exception as exc:  # noqa: BLE001 -- a mutation that cannot run is a failure
                results.append((name, target, False, ["mutation error: %s" % exc]))
            shutil.rmtree(ctx["dst"])
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print("\n=== selftest_check summary")
    bad = 0
    for name, target, ok, fails in results:
        bad += not ok
        print("%s %-28s target %-34s failing: %s" % ("ok  " if ok else "FAIL", name, target,
                                                     ",".join(fails) or "-"))
    print("%d cases, %d wrong" % (len(results), bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
