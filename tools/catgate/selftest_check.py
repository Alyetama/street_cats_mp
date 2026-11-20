#!/usr/bin/env python3
"""Mutation self-test for check_catgate.py: break each invariant in a temporary
copy of the built dataset (and, for the provenance checks, in a copy of
labels.sqlite) and prove the matching check FAILS.

    python tools/catgate/selftest_check.py [--only name,name]

The copy lives in data/.catgate_selftest_tmp/ -- outside data/gate, removed
afterwards. Crops are HARD LINKS to the real build (same filesystem, so a
clone costs nothing and the check's per-inode hash memo stays warm); every
mutation that changes a crop unlinks it first and writes a new file, never
writes through a link, and as a guard the selftest re-hashes every real
dataset file before and after and FAILS if any byte changed. The manifests,
build_report.json, the reservation, a sqlite backup of labels.sqlite (made
from a read-only connection) and, where needed, the catdet manifest and the
dog gate_store.py are real copies.

First an unmodified copy must pass every check; then every mutation must make
exit != 0 AND turn its target check(s) to FAIL, and where a mutation names a
detail fragment, the FAIL line of its target must contain it (so a target that
fails for a side effect does not count).

Most mutations are FORGED CONSISTENTLY: when they edit the manifest they also
rewrite the test manifest, the report's counts, drop reasons and manifest
sha256 (and the reservation and its recorded sha256, where a test crop
changes), so the bookkeeping checks stay quiet and only the check aimed at the
broken invariant can object. Checks run in --quick mode (manifest frame
sha256, no re-cut) except where a mutation names its crop with --recut-include,
and one FULL-mode case (every crop re-cut, every source frame re-hashed) that
names nothing.
"""
import io
import json
import os
import shutil
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import catgate_common as G  # noqa: E402
import check_catgate as K  # noqa: E402

C = G.C
TMP = C.DATA / ".catgate_selftest_tmp"


def backup_labels(dst):
    src = sqlite3.connect("file:%s?mode=ro" % C.LABELS_DB, uri=True)
    out = sqlite3.connect(str(dst))
    src.backup(out)
    out.close()
    src.close()


def clone(dst):
    ds, te = dst / G.NAME, dst / G.TEST_NAME
    for src, out in ((G.DATASET_DIR, ds), (G.TEST_DIR, te)):
        for root, dirs, files in os.walk(src):
            rel = Path(root).relative_to(src)
            (out / rel).mkdir(parents=True, exist_ok=True)
            for f in files:
                s, d = Path(root) / f, out / rel / f
                if s.suffix == ".jpg":
                    os.link(s, d)
                else:
                    shutil.copy2(s, d)
    shutil.copy2(G.RESERVATION, dst / "reservation.json")
    os.chmod(dst / "reservation.json", 0o644)
    shutil.copy2(TMP / "labels_base.sqlite", dst / "labels.sqlite")
    return {"dst": dst, "ds": ds, "te": te, "res": dst / "reservation.json", "db": dst / "labels.sqlite",
            "catdet_manifest": G.CATDET_MANIFEST, "gate_store": None, "recut": "", "full": False}


def run_check(ctx):
    args = ["--dataset", str(ctx["ds"]), "--test", str(ctx["te"]), "--reservation", str(ctx["res"]),
            "--labels-db", str(ctx["db"]), "--catdet-manifest", str(ctx["catdet_manifest"])]
    if not ctx.get("full"):
        args.append("--quick")
    if ctx.get("gate_store"):
        args += ["--dog-gate-store", str(ctx["gate_store"])]
    if ctx.get("recut"):
        args += ["--recut-include", ctx["recut"]]
    rc = K.main(args)
    return rc, K.failing(), {n: d for n, s, d in K.RESULTS if s == "FAIL"}


# ── helpers on a clone ──────────────────────────────────────────────────────

def manifest(ctx):
    import pyarrow.parquet as pq
    return pq.read_table(str(ctx["ds"] / "manifest.parquet")).to_pylist()


def edit_report(ctx, fn):
    p = ctx["ds"] / "build_report.json"
    st = os.stat(p)
    rep = json.load(open(p))
    fn(rep)
    json.dump(rep, open(p, "w"))
    os.utime(p, (st.st_atime, st.st_mtime))


def write_manifests(ctx, rows, fix_report=True):
    """Both manifests from `rows`, and (fix_report) the report's counts, drop
    reasons and sha256s made to agree with them."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import build_catgate as B
    sch = B.manifest_schema()
    pq.write_table(pa.Table.from_pylist(rows, schema=sch), str(ctx["ds"] / "manifest.parquet"))
    pq.write_table(pa.Table.from_pylist([r for r in rows if r["split"] == "test"], schema=sch),
                   str(ctx["te"] / "manifest.parquet"))
    if fix_report:
        def fx(rep):
            for sp in G.SPLITS:
                rep["splits"][sp]["crops"] = sum(1 for r in rows if r["split"] == sp)
                for k in G.CLASSES:
                    rep["splits"][sp][k] = sum(1 for r in rows if r["split"] == sp and r["class"] == k)
            rep["drops"]["by_reason"] = dict(Counter(r["drop_reason"] for r in rows if r["split"] == "dropped"))
            rep["manifest_sha256"] = C.sha256_file(ctx["ds"] / "manifest.parquet")
            rep["test_manifest_sha256"] = C.sha256_file(ctx["te"] / "manifest.parquet")
            rep["manifest_rows"] = len(rows)
        edit_report(ctx, fx)


def fix_reservation(ctx, rows):
    doc = json.load(open(ctx["res"]))
    tests = sorted((r for r in rows if r["split"] == "test"), key=lambda r: r["cand_id"])
    doc["cand_ids"] = [r["cand_id"] for r in tests]
    doc["image_ids"] = sorted({r["image_id"] for r in tests})
    doc["seqs"] = sorted({r["seq"] for r in tests})
    doc["creators"] = sorted({r["creator"] for r in tests})
    doc["crop_sha256"] = {r["cand_id"]: r["crop_sha256"] for r in tests}
    doc["classes"] = {k: sum(1 for r in tests if r["class"] == k) for k in G.CLASSES}
    write_reservation(ctx, doc)


def write_reservation(ctx, doc):
    json.dump(doc, open(ctx["res"], "w"))
    sha = C.sha256_file(ctx["res"])
    edit_report(ctx, lambda rep: rep["reservation"].__setitem__("sha256", sha))


def path_of(ctx, r, split=None, cls=None):
    sp = split or r["split"]
    k = cls or r["class"]
    if sp == "test":
        return ctx["te"] / k / ("%s.jpg" % r["cand_id"]), "%s/%s.jpg" % (k, r["cand_id"])
    return ctx["ds"] / sp / k / ("%s.jpg" % r["cand_id"]), "%s/%s/%s.jpg" % (sp, k, r["cand_id"])


def move_rows(ctx, cands, to, group=None, reservation=True):
    rows = manifest(ctx)
    cands = set(cands)
    for r in rows:
        if r["cand_id"] in cands:
            old, _ = path_of(ctx, r)
            new, rel = path_of(ctx, r, split=to)
            os.rename(old, new)
            r["split"], r["file"] = to, rel
            if group:
                r["group"] = group
    write_manifests(ctx, rows)
    if reservation:
        fix_reservation(ctx, rows)
    return rows


def restore_row(ctx, rows, r, sp):
    """A dropped row put back into split `sp` with its crop-cache file."""
    p, rel = path_of(ctx, r, split=sp)
    os.link(G.CROP_CACHE / ("%s.jpg" % r["cand_id"]), p)
    r.update({"split": sp, "drop_reason": None, "file": rel})
    write_manifests(ctx, rows)
    if sp == "test":
        fix_reservation(ctx, rows)


def replace_file(path, data):
    os.unlink(path)                       # never write through the hard link
    with open(path, "wb") as fh:
        fh.write(data)


def rehash_row(ctx, r, path):
    from PIL import Image
    r["crop_sha256"] = C.sha256_file(path)
    d, d2 = C.dhash(str(path)), C.dhash256(str(path))
    r["crop_dhash"] = None if d is None else "%016x" % d
    r["crop_dhash256"] = None if d2 is None else "%064x" % d2
    try:
        with Image.open(path) as im:
            r["crop_w"], r["crop_h"] = im.size
    except Exception:  # noqa: BLE001
        pass


def inc(rows, split=None, cls=None):
    return sorted((r for r in rows if r["split"] in G.SPLITS and (split is None or r["split"] == split)
                   and (cls is None or r["class"] == cls)), key=lambda r: r["cand_id"])


def jpeg(img, **kw):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=kw.pop("quality", 95), **kw)
    return buf.getvalue()


def db_exec(ctx, sql, args=()):
    con = sqlite3.connect(str(ctx["db"]))
    n = con.execute(sql, args).rowcount
    con.commit()
    con.close()
    if n < 1:
        raise RuntimeError("db mutation touched no row: %s" % sql)


# ── mutations: dataset files and manifest ──────────────────────────────────

def m_extra_file(ctx):
    r = inc(manifest(ctx), "val")[0]
    shutil.copyfile(path_of(ctx, r)[0], ctx["ds"] / "train" / r["class"] / "zz_extra_0.jpg")


def m_stray_root_file(ctx):
    (ctx["ds"] / "notes.txt").write_text("x")


def m_test_dir_in_dataset(ctx):
    rows = manifest(ctx)
    r = inc(rows, "test")[0]
    (ctx["ds"] / "test" / r["class"]).mkdir(parents=True)
    os.link(path_of(ctx, r)[0], ctx["ds"] / "test" / r["class"] / ("%s.jpg" % r["cand_id"]))


def m_symlinked_dir(ctx):
    """train/cat/more -> a directory of 5 TEST crops: os.walk without
    followlinks never sees them; ImageFolder (followlinks=True) trains on them."""
    rows = manifest(ctx)
    side = ctx["dst"] / "side"
    side.mkdir()
    for r in inc(rows, "test", "cat")[:5]:
        shutil.copyfile(path_of(ctx, r)[0], side / ("%s.jpg" % r["cand_id"]))
    os.symlink(side, ctx["ds"] / "train" / "cat" / "more")


def m_file_removed(ctx):
    os.unlink(path_of(ctx, inc(manifest(ctx), "train")[0])[0])


def m_dropped_row_has_file(ctx):
    r = next(r for r in sorted(manifest(ctx), key=lambda r: r["cand_id"])
             if r["drop_reason"] == "cap_per_sequence_class")
    os.link(G.CROP_CACHE / ("%s.jpg" % r["cand_id"]), ctx["ds"] / "train" / r["class"] / ("%s.jpg" % r["cand_id"]))


def m_class_folder_swapped(ctx):
    rows = manifest(ctx)
    r = next(x for x in rows if x["split"] == "train" and x["class"] == "cat")
    old = path_of(ctx, r)[0]
    new, rel = path_of(ctx, r, cls="not_cat")
    os.rename(old, new)
    r["class"], r["file"] = "not_cat", rel
    write_manifests(ctx, rows)


def m_manifest_label_edited(ctx):
    rows = manifest(ctx)
    r = next(x for x in rows if x["split"] == "train" and x["label"] == "dog")
    r["label"] = "not_animal"
    write_manifests(ctx, rows)


def m_unsure_included(ctx):
    rows = manifest(ctx)
    u = next(x for x in sorted(rows, key=lambda x: x["cand_id"]) if x["label"] == "unsure")
    donor = inc(rows, "train", "not_cat")[0]
    p, rel = path_of(ctx, u, split="train", cls="not_cat")
    shutil.copyfile(path_of(ctx, donor)[0], p)
    u.update({"split": "train", "class": "not_cat", "drop_reason": None, "file": rel})
    rehash_row(ctx, u, p)
    write_manifests(ctx, rows)


def m_fake_cand(ctx):
    rows = manifest(ctx)
    donor = inc(rows, "train", "cat")[0]
    r = dict(donor, cand_id="999999999999999_0", image_id="999999999999999", seq="fakeseq", group="g:fakeseq")
    p, rel = path_of(ctx, r)
    shutil.copyfile(path_of(ctx, donor)[0], p)
    r["file"] = rel
    rows.append(r)
    write_manifests(ctx, rows)


def m_manifest_row_deleted(ctx):
    rows = manifest(ctx)
    k = next(i for i, x in enumerate(rows) if x["split"] == "dropped" and x["label"] == "unsure")
    del rows[k]
    write_manifests(ctx, rows)


def m_row_deleted_backdated(ctx):
    """A manifest row deleted AND the report's cutoff/created_at back-dated, so
    a cutoff-based check would call the row 'new since the build'."""
    rows = manifest(ctx)
    k = next(i for i, x in enumerate(rows) if x["split"] == "dropped" and x["label"] == "unsure")
    at = rows[k]["labeled_at"]
    del rows[k]
    write_manifests(ctx, rows)

    def fx(rep):
        rep["created_at"] = "2000-01-01T00:00:00+00:00"
        rep["labels_max_labeled_at"] = at[:-1]
    edit_report(ctx, fx)


def m_test_crop_into_train(ctx):
    move_rows(ctx, [inc(manifest(ctx), "test")[0]["cand_id"]], "train")


def m_reserved_crop_into_val(ctx):
    rows = manifest(ctx)
    r = next(x for x in inc(rows, "test") if x["catdet_split"] != "test")
    move_rows(ctx, [r["cand_id"]], "val")


def m_seq_straddle(ctx):
    rows = manifest(ctx)
    n = Counter(r["seq"] for r in rows if r["split"] == "train")
    r = next(r for r in inc(rows, "train") if n[r["seq"]] >= 2)
    move_rows(ctx, [r["cand_id"]], "val")


def m_group_straddle(ctx):
    """A whole sequence of a multi-sequence train group moved to val, its
    manifest group renamed -- only the recomputed union-find can tell."""
    rows = manifest(ctx)
    tr = inc(rows, "train")
    gseq = defaultdict(set)
    for r in tr:
        gseq[r["group"]].add(r["seq"])
    g = next(g for g in sorted(gseq) if len(gseq[g]) >= 2)
    seq = sorted(gseq[g])[-1]
    move_rows(ctx, [r["cand_id"] for r in tr if r["seq"] == seq], "val", group="g:moved_" + seq)


def m_nonreserved_seq_into_test(ctx):
    rows = manifest(ctx)
    tr = inc(rows, "train")
    ng = Counter(r["group"] for r in tr)
    g = next(r["group"] for r in tr if ng[r["group"]] == 1 and
             sum(1 for x in rows if x["group"] == r["group"]) == 1)
    move_rows(ctx, [r["cand_id"] for r in tr if r["group"] == g], "test")


def m_catdet_val_group_in_train(ctx):
    rows = manifest(ctx)
    g = next(r["group"] for r in inc(rows, "val") if r["catdet_split"] == "val")
    move_rows(ctx, [r["cand_id"] for r in rows if r["group"] == g and r["split"] == "val"], "train")


def m_catdet_test_crop_dropped(ctx):
    rows = manifest(ctx)
    r = next(x for x in inc(rows, "test") if x["catdet_split"] == "test")
    os.unlink(path_of(ctx, r)[0])
    r.update({"split": "dropped", "drop_reason": "cap_per_sequence_class", "file": None})
    write_manifests(ctx, rows)
    fix_reservation(ctx, rows)


def _fake_crop_level_drop(ctx, why, big=False):
    rows = manifest(ctx)
    r = next(x for x in inc(rows, "test") if x["catdet_split"] == "test"
             and (not big or (x["short_side"] or 0) >= 200))
    os.unlink(path_of(ctx, r)[0])
    r.update({"split": "dropped", "drop_reason": why, "file": None})
    write_manifests(ctx, rows)
    fix_reservation(ctx, rows)


def m_test_crop_fake_same_box_duplicate(ctx):
    """A catdet-test-frame test crop moved out of test under a crop-level
    reason it does not meet; everything forged."""
    _fake_crop_level_drop(ctx, "same_box_duplicate")


def m_test_crop_fake_below_min_side(ctx):
    _fake_crop_level_drop(ctx, "below_min_side", big=True)


def m_kept_duplicate_restored(ctx):
    """A same_box_duplicate row put back next to the crop that was kept for it."""
    rows = manifest(ctx)
    by_img = defaultdict(list)
    for r in rows:
        by_img[r["image_id"]].append(r)
    r = next(r for r in sorted(rows, key=lambda r: r["cand_id"]) if r["drop_reason"] == "same_box_duplicate"
             and any(x["split"] in ("train", "val") for x in by_img[r["image_id"]]))
    sp = next(x["split"] for x in by_img[r["image_id"]] if x["split"] in ("train", "val"))
    restore_row(ctx, rows, r, sp)


def m_same_box_unsure_restored(ctx):
    """A crop whose box a human also called unsure, put back into training."""
    rows = manifest(ctx)
    by_img = defaultdict(list)
    for r in rows:
        by_img[r["image_id"]].append(r)
    cands = [r for r in sorted(rows, key=lambda r: r["cand_id"]) if r["drop_reason"] == "same_box_unsure"
             and r["crop_sha256"]]
    r = next((r for r in cands if any(x["split"] in ("train", "val") for x in by_img[r["image_id"]])), None)
    if r is None:
        r = next(r for r in cands if not r["test_creator"])
        sp = "train"
    else:
        sp = next(x["split"] for x in by_img[r["image_id"]] if x["split"] in ("train", "val"))
    restore_row(ctx, rows, r, sp)


def _same_class_pair(rows, big=False):
    tr = {r["class"]: r for r in inc(rows, "train") if not big or (r["short_side"] or 0) >= 96}
    va = [r for r in inc(rows, "val") if r["class"] in tr and (not big or (r["short_side"] or 0) >= 96)]
    v = va[0]
    return tr[v["class"]], v


def m_crop_bytes_twin_across(ctx):
    rows = manifest(ctx)
    t, v = _same_class_pair(rows)
    p = path_of(ctx, v)[0]
    replace_file(p, path_of(ctx, t)[0].read_bytes())
    vr = next(r for r in rows if r["cand_id"] == v["cand_id"])
    rehash_row(ctx, vr, p)
    write_manifests(ctx, rows)


def m_same_split_byte_dup(ctx):
    """A train crop's file replaced by another train crop's bytes (same size,
    same class, another sequence); hashes forged."""
    rows = manifest(ctx)
    tr = inc(rows, "train", "cat")
    by = defaultdict(list)
    for r in tr:
        by[(r["crop_w"], r["crop_h"])].append(r)
    a, b = next(v[:2] for k, v in sorted(by.items(), key=lambda kv: str(kv[0]))
                if len(v) >= 2 and v[0]["seq"] != v[1]["seq"])
    p = path_of(ctx, a)[0]
    replace_file(p, path_of(ctx, b)[0].read_bytes())
    rehash_row(ctx, a, p)
    write_manifests(ctx, rows)


def m_test_bytes_under_dropped_id(ctx):
    """A test crop's bytes shipped into train under a dropped cand_id."""
    rows = manifest(ctx)
    t = inc(rows, "test", "cat")[0]
    r = next(x for x in sorted(rows, key=lambda x: x["cand_id"])
             if x["drop_reason"] == "cap_per_sequence_class" and x["class"] == "cat")
    p, rel = path_of(ctx, r, split="train")
    shutil.copyfile(path_of(ctx, t)[0], p)
    r.update({"split": "train", "drop_reason": None, "file": rel})
    rehash_row(ctx, r, p)
    write_manifests(ctx, rows)


def m_near_dup_q60_across(ctx):
    from PIL import Image
    rows = manifest(ctx)
    t, v = _same_class_pair(rows, big=True)
    with Image.open(path_of(ctx, t)[0]) as im:
        data = jpeg(im.convert("RGB"), quality=60)
    p = path_of(ctx, v)[0]
    replace_file(p, data)
    vr = next(r for r in rows if r["cand_id"] == v["cand_id"])
    rehash_row(ctx, vr, p)
    write_manifests(ctx, rows)


def m_near_dup_trim_same_creator(ctx):
    """A val crop replaced by a 3%-trimmed, q60 re-encode of a train crop of
    the SAME creator, chosen so its dHash-64 is within 4 bits but the 256-bit
    confirmation fails -- only the same-creator unconfirmed edge sees it."""
    from PIL import Image
    rows = manifest(ctx)
    tr = defaultdict(list)
    for r in inc(rows, "train"):
        if (r["short_side"] or 0) >= 96:
            tr[(r["creator"], r["class"])].append(r)
    for v in inc(rows, "val"):
        if (v["short_side"] or 0) < 96:
            continue
        for t in tr.get((v["creator"], v["class"]), [])[:20]:
            with Image.open(path_of(ctx, t)[0]) as im:
                im = im.convert("RGB")
                W, H = im.size
                dx = max(1, int(0.03 * W))
                data = jpeg(im.crop((dx, 0, W, H)).resize((v["crop_w"], v["crop_h"])), quality=60)
            tmp = ctx["dst"] / "probe.jpg"
            tmp.write_bytes(data)
            th = (int(t["crop_dhash"], 16), int(t["crop_dhash256"], 16))
            d64, d256 = C.dhash(str(tmp)), C.dhash256(str(tmp))
            if bin(th[0] ^ d64).count("1") <= G.CROP_SAME_CREATOR_DHASH \
                    and bin(th[1] ^ d256).count("1") > C.DHASH_CONFIRM:
                p = path_of(ctx, v)[0]
                replace_file(p, data)
                vr = next(r for r in rows if r["cand_id"] == v["cand_id"])
                rehash_row(ctx, vr, p)
                write_manifests(ctx, rows)
                return
    raise RuntimeError("no same-creator train/val pair gives an unconfirmed dHash-64 near-duplicate")


def m_cap_exceeded(ctx):
    rows = manifest(ctx)
    capped = [r for r in rows if r["drop_reason"] == "cap_per_sequence_class"]
    where = {(r["seq"], r["class"]): r["split"] for r in inc(rows) if r["split"] in ("train", "val")}
    r = next(r for r in sorted(capped, key=lambda r: r["cand_id"]) if (r["seq"], r["class"]) in where)
    restore_row(ctx, rows, r, where[(r["seq"], r["class"])])


def m_report_count_off(ctx):
    edit_report(ctx, lambda doc: doc["splits"]["train"].__setitem__("cat", doc["splits"]["train"]["cat"] + 1))


def m_framing_test_recut(ctx):
    """A test crop blurred (same size, q95) with manifest + reservation forged:
    only the re-cut from the source frame can tell."""
    from PIL import Image, ImageFilter
    rows = manifest(ctx)
    r = next(x for x in inc(rows, "test") if (x["short_side"] or 0) >= 32)
    p = path_of(ctx, r)[0]
    with Image.open(p) as im:
        data = jpeg(im.convert("RGB").filter(ImageFilter.GaussianBlur(1.5)))
    replace_file(p, data)
    rehash_row(ctx, r, p)
    write_manifests(ctx, rows)
    fix_reservation(ctx, rows)
    ctx["recut"] = r["cand_id"]


def m_framing_unpadded(ctx):
    """A train crop replaced by the UNPADDED box cut (the review crop framing),
    resized to the padded size; manifest forged; re-cut names it."""
    from PIL import Image
    rows = manifest(ctx)
    r = next(x for x in inc(rows, "train") if (x["short_side"] or 0) >= 64)
    p = path_of(ctx, r)[0]
    with Image.open(p) as im:
        im = im.convert("RGB")
        W, H = im.size
        pad_x = (r["x1"] - r["rect_x1"]) if r["x1"] > r["rect_x1"] else 0
        pad_y = (r["y1"] - r["rect_y1"]) if r["y1"] > r["rect_y1"] else 0
        inner = im.crop((int(pad_x), int(pad_y), W - int(pad_x), H - int(pad_y))).resize((W, H))
    replace_file(p, jpeg(inner))
    rehash_row(ctx, r, p)
    write_manifests(ctx, rows)
    ctx["recut"] = r["cand_id"]


def m_full_mode_unnamed(ctx):
    """FULL mode, nothing named: a train crop blurred and forged (only a re-cut
    of EVERY train/val crop finds it) and another frame's manifest sha256
    forged (only the full source re-hash finds it)."""
    from PIL import Image, ImageFilter
    rows = manifest(ctx)
    tr = [x for x in inc(rows, "train") if (x["short_side"] or 0) >= 32]
    r = tr[len(tr) // 2]
    p = path_of(ctx, r)[0]
    with Image.open(p) as im:
        data = jpeg(im.convert("RGB").filter(ImageFilter.GaussianBlur(1.5)))
    replace_file(p, data)
    rehash_row(ctx, r, p)
    o = next(x for x in inc(rows, "val") if x["image_id"] != r["image_id"])
    for x in rows:
        if x["image_id"] == o["image_id"]:
            x["frame_sha256"] = "0" * 64
    write_manifests(ctx, rows)
    ctx["full"] = True


def m_rect_shifted(ctx):
    rows = manifest(ctx)
    r = inc(rows, "val")[0]
    r["rect_x1"] += 1
    write_manifests(ctx, rows)


def m_exif_orientation(ctx):
    from PIL import Image
    rows = manifest(ctx)
    r = inc(rows, "train")[1]
    p = path_of(ctx, r)[0]
    with Image.open(p) as im:
        ex = Image.Exif()
        ex[0x0112] = 6
        data = jpeg(im.convert("RGB"), exif=ex.tobytes())
    replace_file(p, data)
    rehash_row(ctx, r, p)
    write_manifests(ctx, rows)


def m_unreadable_file(ctx):
    rows = manifest(ctx)
    r = inc(rows, "train")[2]
    p = path_of(ctx, r)[0]
    replace_file(p, b"\xff\xd8not a jpeg" * 50)
    r["crop_sha256"] = C.sha256_file(p)
    write_manifests(ctx, rows)


def m_crop_bytes_changed(ctx):
    rows = manifest(ctx)
    a, b = inc(rows, "train", "cat")[:2]
    replace_file(path_of(ctx, a)[0], path_of(ctx, b)[0].read_bytes())


def m_tiny_crop(ctx):
    from PIL import Image
    rows = manifest(ctx)
    r = inc(rows, "val")[1]
    p = path_of(ctx, r)[0]
    replace_file(p, jpeg(Image.new("RGB", (6, 6), (90, 90, 90))))
    rehash_row(ctx, r, p)
    write_manifests(ctx, rows)


def m_reservation_edited(ctx):
    doc = json.load(open(ctx["res"]))
    doc["cand_ids"] = doc["cand_ids"][1:]
    json.dump(doc, open(ctx["res"], "w"))


def m_reservation_creators_tampered(ctx):
    """creators rotated + a fake one, a bogus crop_sha256 key, the rule
    rewritten -- and the recorded reservation sha256 forged to match."""
    doc = json.load(open(ctx["res"]))
    doc["creators"] = doc["creators"][1:] + ["123"]
    doc["crop_sha256"]["999_0"] = "0" * 64
    doc["rule"] = "anything"
    write_reservation(ctx, doc)


def m_reservation_file_swapped(ctx):
    """The reservation content kept but re-serialised (different bytes): the
    pinned sha256 in build_report no longer matches."""
    doc = json.load(open(ctx["res"]))
    json.dump(doc, open(ctx["res"], "w"), indent=4)


def _pair_move(ctx, pairs_fn, keep=lambda x, y, meta: True):
    rows = manifest(ctx)
    fr = defaultdict(list)
    for r in inc(rows):
        fr[int(r["image_id"])].append(r)
    meta = C.ga_meta(set(fr))
    items = [(i, {"creator": meta[i]["creator"], "ts": meta[i]["ts"], "lon": meta[i]["lon"],
                  "lat": meta[i]["lat"]}) for i in sorted(fr) if i in meta]
    for x, y in pairs_fn(items):
        sx, sy = {r["split"] for r in fr[x]}, {r["split"] for r in fr[y]}
        if sx == sy and len(sx) == 1 and sx != {"test"} and fr[x][0]["seq"] != fr[y][0]["seq"] \
                and keep(x, y, meta):
            seq = fr[y][0]["seq"]
            to = "val" if sx == {"train"} else "train"
            move_rows(ctx, [r["cand_id"] for r in rows if r["seq"] == seq and r["split"] in sx], to,
                      group="g:moved_" + seq)
            return
    raise RuntimeError("no cross-sequence pair in one train/val split")


def _dt(x, y, meta):
    return abs(float(meta[x]["ts"]) - float(meta[y]["ts"]))


def m_capture_twin_across(ctx):
    _pair_move(ctx, C.capture_twins)


def m_co_capture_across(ctx):
    _pair_move(ctx, C.co_captures)


def m_tz_co_capture_across(ctx):
    """A frame of a time-zone-offset co-capture pair (one capture, two
    accounts, clocks hours apart) moved across splits."""
    _pair_move(ctx, G.tz_co_captures, keep=lambda x, y, m: _dt(x, y, m) > 3600)


def m_revisit_across(ctx):
    """A same-creator revisit (same spot, minutes later, another sequence,
    outside the 60 s twin window) moved across splits."""
    _pair_move(ctx, G.revisits, keep=lambda x, y, m: _dt(x, y, m) > C.TWIN_SECONDS)


def m_frame_sha_twin_across(ctx):
    rows = manifest(ctx)
    t = inc(rows, "train")[0]
    v = inc(rows, "val")[0]
    for r in rows:
        if r["image_id"] == v["image_id"]:
            r["frame_sha256"] = t["frame_sha256"]
    write_manifests(ctx, rows)


# ── mutations: labels.sqlite copy ───────────────────────────────────────────

def _inc_row(ctx, split="train", cls=None, crop_box=False):
    rows = manifest(ctx)
    return next(r for r in inc(rows, split, cls) if (r["box_source"] == "crop_box") == crop_box)


def m_db_source_non_human(ctx):
    db_exec(ctx, "UPDATE labels SET label_source = 'llm' WHERE cand_id = ?", (_inc_row(ctx)["cand_id"],))


def m_db_task_type(ctx):
    db_exec(ctx, "UPDATE labels SET task_type = 'frame_boxes' WHERE cand_id = ?", (_inc_row(ctx)["cand_id"],))


def m_db_relabel_old_ts(ctx):
    db_exec(ctx, "UPDATE labels SET label = 'dog' WHERE cand_id = ?", (_inc_row(ctx, cls="cat")["cand_id"],))


def m_db_relabel_after_build(ctx):
    db_exec(ctx, "UPDATE labels SET label = 'dog', labeled_at = '2099-01-01T00:00:00+00:00' WHERE cand_id = ?",
            (_inc_row(ctx, cls="cat")["cand_id"],))


def m_db_row_deleted(ctx):
    db_exec(ctx, "DELETE FROM labels WHERE cand_id = ?", (_inc_row(ctx, "val")["cand_id"],))


def m_db_crop_box_added(ctx):
    r = _inc_row(ctx, "val")
    box = {"x1": r["x1"] + 7, "y1": r["y1"] + 5, "x2": r["x2"] + 7, "y2": r["y2"] + 5}
    db_exec(ctx, "UPDATE labels SET crop_box = ? WHERE cand_id = ?", (json.dumps(box), r["cand_id"]))


def m_db_frame_rotated(ctx):
    """One labelled frame's task pointed at a copy of it carrying EXIF
    orientation 6 (the source drives are never written)."""
    from PIL import Image
    r = _inc_row(ctx, "val")
    src = r["frame_path"]
    dst = ctx["dst"] / ("%s_rot.jpg" % r["image_id"])
    with Image.open(src) as im:
        ex = Image.Exif()
        ex[0x0112] = 6
        im.convert("RGB").save(dst, "JPEG", quality=90, exif=ex.tobytes())
    db_exec(ctx, "UPDATE tasks SET frame_path = ? WHERE image_id = ?", (str(dst), r["image_id"]))


# ── mutations: other inputs ─────────────────────────────────────────────────

def m_catdet_train_frame_in_test(ctx):
    """A copy of the catdet manifest in which a gate-test frame is catdet TRAIN."""
    import pyarrow.parquet as pq
    rows = manifest(ctx)
    r = next(x for x in inc(rows, "test") if x["catdet_split"] == "test")
    t = pq.read_table(str(G.CATDET_MANIFEST))
    d = t.to_pylist()
    for x in d:
        if str(x["image_id"]) == r["image_id"]:
            x["split"] = "train"
    import pyarrow as pa
    out = ctx["dst"] / "catdet_manifest.parquet"
    pq.write_table(pa.Table.from_pylist(d, schema=t.schema), str(out))
    ctx["catdet_manifest"] = out


def m_gate_store_drift(ctx):
    """A copy of the dog repo's gate_store.py whose cut_crops pads one pixel
    more (the original is only read)."""
    src = Path(G.gate_local()["dog_gate_store"]).read_text()
    old = "        pad = int(PAD_FRAC * max(x2 - x1, y2 - y1)) + PAD_PX\n        a, b = max(0, x1 - pad), max(0, y1 - pad)\n        c, d = min(w, x2 + pad), min(h, y2 + pad)\n        if c - a < MIN_SIDE or d - b < MIN_SIDE:\n            continue\n        # a crop"
    if src.count(old) != 1:
        raise RuntimeError("gate_store.cut_crops text not found")
    out = ctx["dst"] / "gate_store.py"
    out.write_text(src.replace(old, old.replace("+ PAD_PX\n", "+ PAD_PX + 1\n", 1)))
    ctx["gate_store"] = out


# (name, target check(s), mutation, fragment the target's FAIL line must contain or None)
MUTATIONS = [
    ("extra_file_in_train", "files_match_manifest", m_extra_file, "zz_extra_0"),
    ("stray_root_file", "split_layout", m_stray_root_file, "notes.txt"),
    ("test_dir_inside_dataset", "split_layout", m_test_dir_in_dataset, "want train, val only"),
    ("symlinked_dir_in_train", "split_layout", m_symlinked_dir, "symlinked dir"),
    ("file_removed", "files_match_manifest", m_file_removed, "has no file"),
    ("dropped_row_has_file", "files_match_manifest", m_dropped_row_has_file, "but manifest says dropped"),
    ("class_folder_swapped", "class_folder_equals_label", m_class_folder_swapped, None),
    ("manifest_label_edited", "label_agrees_with_db", m_manifest_label_edited, "manifest not_animal, db dog"),
    ("unsure_included", "no_unsure", m_unsure_included, None),
    ("fake_cand_id", "provenance_human_only", m_fake_cand, "does not know"),
    ("manifest_row_deleted", "manifest_covers_human_rows", m_manifest_row_deleted, "are missing"),
    ("row_deleted_cutoff_backdated", "manifest_covers_human_rows", m_row_deleted_backdated, None),
    ("test_crop_into_train", "test_creators_reserved", m_test_crop_into_train, "reserved creators in train/val"),
    ("reserved_creator_crop_into_val", "test_creators_reserved", m_reserved_crop_into_val,
     "reserved creators in train/val"),
    ("sequence_straddle", "no_straddle", m_seq_straddle, "seq in two splits"),
    ("group_straddle_renamed", "groups_recomputed_disjoint", m_group_straddle, "span two splits"),
    ("nonreserved_seq_into_test", "test_creators_reserved", m_nonreserved_seq_into_test, "not reserved"),
    ("catdet_val_group_in_train", "catdet_consistency", m_catdet_val_group_in_train, "train crop in a group"),
    ("catdet_test_crop_dropped", "catdet_consistency", m_catdet_test_crop_dropped, "not in test"),
    ("test_crop_fake_same_box_duplicate", ["drop_reasons_rederived", "catdet_consistency", "test_creators_reserved"],
     m_test_crop_fake_same_box_duplicate, "same_box_duplicate, re-derived None"),
    ("test_crop_fake_below_min_side", ["drop_reasons_rederived", "catdet_consistency"],
     m_test_crop_fake_below_min_side, "below_min_side, re-derived None"),
    ("kept_duplicate_restored", "drop_reasons_rederived", m_kept_duplicate_restored,
     "re-derived same_box_duplicate"),
    ("same_box_unsure_restored", "drop_reasons_rederived", m_same_box_unsure_restored,
     "re-derived same_box_unsure"),
    ("catdet_train_frame_in_test", "catdet_consistency", m_catdet_train_frame_in_test, "test crop"),
    ("crop_bytes_twin_across", "crop_hash_disjoint", m_crop_bytes_twin_across, "across splits"),
    ("same_split_byte_dup", ["crop_hash_disjoint", "drop_reasons_rederived"], m_same_split_byte_dup,
     "1 duplicate-bytes sets (0 across splits)"),
    ("test_bytes_under_dropped_id", "crop_hash_disjoint", m_test_bytes_under_dropped_id, "(1 across splits)"),
    ("near_dup_q60_across", "crop_hash_disjoint", m_near_dup_q60_across, "1 confirmed dHash pairs"),
    ("near_dup_trim_same_creator", "crop_hash_disjoint", m_near_dup_trim_same_creator,
     "1 same-creator dHash-64"),
    ("cap_exceeded", "cap_per_sequence_class", m_cap_exceeded, "over 3"),
    ("report_count_off", "counts_equal", m_report_count_off, "train/cat"),
    ("test_crop_blurred_forged", "framing_recut", m_framing_test_recut, "re-cut differs"),
    ("train_crop_unpadded_forged", "framing_recut", m_framing_unpadded, "re-cut differs"),
    ("full_mode_unnamed_blur_and_frame_sha", ["framing_recut", "frame_sources_unchanged"], m_full_mode_unnamed,
     None),
    ("rect_shifted", "min_side_and_rect", m_rect_shifted, "!= recomputed"),
    ("exif_orientation_6", "images_open_clean", m_exif_orientation, "EXIF orientation 6"),
    ("unreadable_file", "images_open_clean", m_unreadable_file, None),
    ("crop_bytes_changed", "crop_bytes_match_manifest", m_crop_bytes_changed, "sha256 != manifest"),
    ("tiny_crop", "min_side_and_rect", m_tiny_crop, "!= rect size"),
    ("reservation_edited", "reservation_matches", m_reservation_edited, "cand_ids differs"),
    ("reservation_creators_tampered", "reservation_matches", m_reservation_creators_tampered,
     "creators differs"),
    ("reservation_file_reserialised", "reservation_matches", m_reservation_file_swapped, "!= build_report's"),
    ("capture_twin_across", "no_capture_twin_across_splits", m_capture_twin_across, "twin pairs across"),
    ("co_capture_across", "no_co_capture_across_splits", m_co_capture_across, "co-capture pairs across"),
    ("tz_co_capture_across", "no_tz_co_capture_across_splits", m_tz_co_capture_across, "pairs across splits"),
    ("revisit_across", "no_revisit_across_splits", m_revisit_across, "revisit pairs across"),
    ("frame_sha_twin_across", "frame_hash_disjoint", m_frame_sha_twin_across, "1 sha256"),
    ("db_source_non_human", "provenance_human_only", m_db_source_non_human, "llm/crop_label/crop_label"),
    ("db_labels_task_type", "provenance_human_only", m_db_task_type, "human/frame_boxes/crop_label"),
    ("db_relabel_cat_to_dog_old_ts", "label_agrees_with_db", m_db_relabel_old_ts, "manifest cat, db dog"),
    ("db_relabel_after_build", ["label_agrees_with_db", "manifest_covers_human_rows"], m_db_relabel_after_build,
     "rebuild with --replace"),
    ("db_row_deleted", "provenance_human_only", m_db_row_deleted, "no labels row"),
    ("db_crop_box_added", "min_side_and_rect", m_db_crop_box_added, "!= recomputed"),
    ("db_frame_rotated", "source_frames_unrotated", m_db_frame_rotated, "orientation [6]"),
    ("gate_store_drift", "gate_store_unchanged", m_gate_store_drift, "cut_crops"),
]


def real_dataset_hashes():
    out = {}
    for base in (G.DATASET_DIR, G.TEST_DIR):
        for root, dirs, files in os.walk(base):
            for f in files:
                p = Path(root) / f
                out[str(p)] = C.sha256_file(p)
    out[str(G.RESERVATION)] = C.sha256_file(G.RESERVATION)
    return out


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", default="", help="comma-separated mutation names")
    a = ap.parse_args(argv)
    only = {x for x in a.only.split(",") if x}
    if TMP.exists():
        shutil.rmtree(TMP)
    TMP.mkdir(parents=True)
    results = []
    t0 = time.time()
    before = real_dataset_hashes()
    try:
        backup_labels(TMP / "labels_base.sqlite")
        ctx = clone(TMP / "control")
        rc, fails, _ = run_check(ctx)
        results.append(("control (unmodified copy)", "all pass", rc == 0 and not fails, fails))
        shutil.rmtree(ctx["dst"])
        for name, target, fn, frag in MUTATIONS:
            if only and name not in only:
                continue
            targets = [target] if isinstance(target, str) else list(target)
            ctx = clone(TMP / name)
            print("\n--- mutation %s (expect FAIL %s%s)" % (name, ",".join(targets),
                                                          "" if not frag else " with %r" % frag), flush=True)
            try:
                fn(ctx)
                rc, fails, det = run_check(ctx)
                ok = rc != 0 and all(t in fails for t in targets)
                if ok and frag:
                    ok = frag in det.get(targets[0], "")
                results.append((name, ",".join(targets), ok, fails))
            except Exception as exc:  # noqa: BLE001 -- a mutation that cannot run is a failure
                results.append((name, ",".join(targets), False, ["mutation error: %r" % exc]))
            shutil.rmtree(ctx["dst"])
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    after = real_dataset_hashes()
    intact = before == after
    print("\n=== selftest_check summary (%.0f s)" % (time.time() - t0))
    bad = 0
    for name, target, ok, fails in results:
        bad += not ok
        print("%s %-36s target %-60s failing: %s" % ("ok  " if ok else "FAIL", name, target,
                                                     ",".join(fails) or "-"))
    print("%s real dataset untouched (%d files re-hashed before and after)"
          % ("ok  " if intact else "FAIL", len(after)))
    print("%d cases (%d mutations), %d wrong" % (len(results), len(results) - 1, bad))
    return 1 if bad or not intact else 0


if __name__ == "__main__":
    sys.exit(main())
