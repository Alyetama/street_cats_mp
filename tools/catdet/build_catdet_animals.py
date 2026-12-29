#!/usr/bin/env python3
"""Add another project's "this is a cow / goat / sheep ..." labels to the cat
tile dataset as background, and hold the reserved uploaders' ones out as a
test. The cat counterpart of the dog project's build_dogdet_animals.py.

    python tools/catdet/build_catdet_animals.py build \\
        --labels OTHER_ANIMALS/labels.sqlite --stage STAGE --base TILE_SET \\
        --out ADDON_DIR --tests-out TEST_DIR

WHY. A second review project labels livestock and monkeys on boxes of the
same first-generation detector. Each label is a person saying "not a cat" of
a box, which is what the tile build turns into a background view. The cat
project's own labels hold few other animals (245 in training, 41 in the
frozen tests), so this is most of what a cat detector can be shown and
tested on.

NOT A CLASS. An animal is never a label: its view is cut with nothing in it.
The same rule as everywhere else decides what can be cut: a view never holds
a box in doubt (an unreviewed proposal, an unjudged box of the dog detector
or of catdet_v1), so a cat nobody labelled is not taught as background.

WHAT A LABEL MEANS HERE
  cow, goat, sheep, ..., other_animal    -> "not a cat": background (other_animal)
  not_animal                             -> background (not_animal)
  cat, dog, unsure, anything unknown     -> a doubt: no view holds it. The cat
                                            and dog labels of the tile set come
                                            from the cat project's own review.

WHAT IS LEFT OUT. Frames the cat project already judged (the tile set knows
them), frames no cat model looked at, and for training: every frame of a
reserved uploader, of a group that touches one, or of a validation group.

THE TEST (`catdet_tests_oa_v1`) is the reserved uploaders' frames, the same
167 uploaders the frozen cat tests use, so no new uploader is set aside and
nothing of theirs was ever trained on. It is written once.

THE ADD-ON TOUCHES NOTHING THAT EXISTS. New views go to --out under the tile
set's own layout with one new list, `train_animals` (the base `train` list
plus the new views), and `dataset_train_animals.yaml`. Unpacked over the tile
set it adds files and replaces none. Val is unchanged.
"""
import argparse
import collections
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "catgate"))
import build_catdet_tiles as B  # noqa: E402
import catdet_common as C  # noqa: E402
import frame_moves  # noqa: E402

# the other project's vocabulary, by what it means for a cat detector
ANIMALS = frozenset((
    "cow", "water_buffalo", "goat", "sheep", "pig", "horse", "donkey", "camel", "chicken",
    "vervet", "macaque", "baboon", "langur", "other_monkey", "other_animal"))
PER_GROUP = 3            # background views one group may add
HARD_CONF = 0.25         # catdet_v1 "draws" an animal from this confidence
TEST_NAME = "catdet_tests_oa_v1"
TESTS = C.DETECT / (TEST_NAME + ".json")
FACTS = "facts_animals.json"


def role_of(label):
    """The cat build's label for one of the other project's."""
    if label in ANIMALS:
        return "other_animal"
    return "not_animal" if label == "not_animal" else "unsure"


def read_labels(path):
    """({image_id: [row]}, n, {(image_id, det_idx): their label}) of the other
    project's human crop verdicts, shaped like C.load_human_rows. Read-only:
    the file is live."""
    import sqlite3
    con = sqlite3.connect("file:%s?mode=ro" % path, uri=True)
    frames, said, n = collections.defaultdict(list), {}, 0
    for (cid, iid, di, seq, fp, w, h, x1, y1, x2, y2, pano, label, crop, at) in con.execute(
            "SELECT t.cand_id, t.image_id, t.det_idx, t.seq, t.frame_path, t.width, t.height, "
            "t.x1, t.y1, t.x2, t.y2, t.is_pano, l.label, l.crop_box, l.labeled_at "
            "FROM tasks t JOIN labels l ON l.cand_id = t.cand_id "
            "WHERE t.task_type = 'crop_label' AND l.label_source = 'human'"):
        box, corrected = (x1, y1, x2, y2), False
        if crop:
            try:
                c = json.loads(crop)
                box, corrected = (c["x1"], c["y1"], c["x2"], c["y2"]), True
            except (ValueError, KeyError, TypeError):
                pass
        if None in box:
            continue
        box = tuple(float(v) for v in box)
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        frames[int(iid)].append({
            "cand_id": cid, "det_idx": int(di), "seq": seq, "frame_path": fp, "width": w,
            "height": h, "is_pano": bool(pano), "label": role_of(label), "box": box,
            "corrected": corrected, "labeled_at": at})
        said[(str(iid), int(di))] = label
        n += 1
    con.close()
    return frames, n, said


def drawn_by_v1(fr, box, conf):
    return any(c >= conf and B.same_thing(tuple(b), box) for _di, c, b in fr.get("cat1") or [])


def sort_frames(new, base, plan_views, grouping):
    """{image_id: 'train' | 'test' | why it is left out} for the new frames.
    grouping: B.grouping over the base and the new frames together."""
    group, test, dropped, _info = grouping
    val_ids = {v["image_id"] for v in plan_views if v["split"] == "val"}
    val_groups = {group[k] for k in val_ids if k in group}
    # groups holding a frame the tile set may train or validate on
    seen_groups = {group[k] for k in base if k not in test}
    out = {}
    for k in new:
        if k in test:
            # a reserved uploader's frame: a test, unless something the tile
            # set holds is a twin of it
            out[k] = "test_frame_twin_in_tile_set" if group[k] in seen_groups else "test"
        elif k in dropped:
            out[k] = dropped[k]
        elif group[k] in val_groups:
            out[k] = "val_group"
        else:
            out[k] = "train"
    return out


def choose(views, per_group, seed):
    """At most `per_group` views a group: those of animals catdet_v1 draws
    first, then tiles before whole frames."""
    took, per = [], collections.Counter()
    for v in sorted(views, key=lambda v: (not v["hard"], v["kind"] != "tile", C.hkey(seed, v["name"]))):
        if per[v["group"]] < per_group:
            per[v["group"]] += 1
            took.append(v)
    return took


def build(a):
    import multiprocessing as mp
    rows, n, their = read_labels(a.labels)
    base_doc = B.load_facts(a.stage)
    base = base_doc["frames"]
    counts = collections.Counter()
    counts["their_labelled_frames"] = len(rows)
    rows = {i: r for i, r in rows.items() if str(i) not in base}
    counts["already_judged_by_the_cat_project"] = counts["their_labelled_frames"] - len(rows)
    facts_path = os.path.join(a.stage, FACTS)
    if a.refresh or not os.path.exists(facts_path):
        B.facts(a, rows=(rows, sum(len(r) for r in rows.values())), out_name=FACTS)
    with open(facts_path) as fh:
        new_doc = json.load(fh)
    new = {k: f for k, f in new_doc["frames"].items() if k not in base}
    for why, k in (new_doc.get("left_out") or {}).items():
        counts["left_out_" + why] += k
    with open(os.path.join(a.stage, "plan.json")) as fh:
        plan_views = json.load(fh)["views"]
    both = dict(base)
    both.update(new)
    grouping = B.grouping(both)
    group = grouping[0]
    kind = sort_frames(new, base, plan_views, grouping)
    known = {k: B.resolve(f) for k, f in new.items()}

    # what catdet_v1 does with these animals today, over every usable frame
    v1 = collections.Counter()
    for k, f in new.items():
        if known[k]["bad"]:
            continue
        for b, role in known[k]["nots"]:
            if role == "other_animal":
                v1["animals"] += 1
                v1["drawn_at_%.2f" % HARD_CONF] += drawn_by_v1(f, b, HARD_CONF)
                v1["drawn_at_0.50"] += drawn_by_v1(f, b, 0.5)

    # ── the held-out test ──
    items, tc = [], collections.Counter()
    for k in sorted(k for k in new if kind[k] == "test"):
        f, kn = new[k], known[k]
        if kn["bad"]:
            tc["left_out_" + kn["bad"]] += 1
            continue
        boxes = [{"box": list(b), "role": role, "px1280": B.size1280(b, f["w"], f["h"])}
                 for b, role in kn["nots"]]
        if not any(b["role"] == "other_animal" for b in boxes):
            tc["left_out_no_animal"] += 1
            continue
        for b in boxes:
            tc["boxes_" + b["role"]] += 1
        tc["frames"] += 1
        items.append({"set": "other_animals", "image_id": k, "w": f["w"], "h": f["h"], "seq": f["seq"],
                      "group": "c:%s" % f["creator"], "pano": bool(f["pano"]),
                      "complete": not kn["doubts"], "boxes": boxes,
                      "doubts": [list(d) for d in kn["doubts"]]})
    tests_doc = {
        "name": TEST_NAME, "reservation": os.path.basename(str(C.RESERVATION)),
        "reservation_sha256": C.sha256_file(C.RESERVATION),
        "purpose": "other animals a cat detector must not draw: another review project's "
                   "labels on frames of the uploaders reserved for the cat tests. Nothing of "
                   "these uploaders is trained or validated on.",
        "sets": {"other_animals": "frames with at least one box a person called another animal"},
        "roles": {"other_animal": "a cow, goat, sheep, horse, ...: the share drawn as a cat",
                  "not_animal": "a box a person called not an animal"},
        "counts": dict(tc), "items": items}
    if os.path.exists(a.tests) and not a.force:
        with open(a.tests) as fh:
            old = json.load(fh)
        if [i["image_id"] for i in old["items"]] != [i["image_id"] for i in items]:
            raise SystemExit("%s exists and holds other frames: a test set is cut once. --force "
                             "only if nothing has been scored on it." % a.tests)
        print("tests unchanged: %s" % a.tests)
    else:
        with open(str(a.tests) + ".tmp", "w") as fh:
            json.dump(tests_doc, fh)
        os.replace(str(a.tests) + ".tmp", a.tests)
    os.makedirs(os.path.join(a.tests_out, "images"), exist_ok=True)
    want = set()
    for it in items:
        dst = os.path.join(a.tests_out, "images", it["image_id"] + ".jpg")
        want.add(it["image_id"] + ".jpg")
        if not os.path.exists(dst):
            with open(dst + ".part", "wb") as fh:
                fh.write(frame_moves.read_bytes(new[it["image_id"]]["src"]))
            os.replace(dst + ".part", dst)
    for fn in os.listdir(os.path.join(a.tests_out, "images")):
        if fn not in want:
            os.remove(os.path.join(a.tests_out, "images", fn))
    with open(os.path.join(a.tests_out, "tests.json"), "w") as fh:
        json.dump(tests_doc, fh)

    # ── the training add-on ──
    views = []
    for k in sorted(k for k in new if kind[k] == "train"):
        f, kn = new[k], known[k]
        if kn["bad"]:
            counts["left_out_" + kn["bad"]] += 1
            continue
        if kn["cats"] or kn["dogs"]:
            raise SystemExit("frame %s: the other project's labels made a cat or dog label" % k)
        animals = [b for b, role in kn["nots"] if role == "other_animal"]
        got = B.plan_frame(f, kn, B.frame_rng(k))
        if not got:
            counts["nothing_cuttable"] += 1
            continue
        for v in got:
            tile = [int(round(x)) for x in v["tile"]]
            inside = [b for b in animals if B.visible(b, v["tile"]) >= B.KEEP_VISIBLE]
            if not inside and v["kind"] == "tile":
                # a tile round a non-animal only: the tile set has thousands
                counts["views_without_an_animal_skipped"] += 1
                continue
            name = "%s_f" % k if v["kind"] == "full" else "%s_t%d_%d_%d" % (k, tile[0], tile[1],
                                                                            tile[2] - tile[0])
            views.append({"name": name, "image_id": k, "split": "train", "kind": v["kind"],
                          "why": "other_animal", "tile": tile, "labels": [], "has": "bg",
                          "group": group[k], "src": f["src"], "w": f["w"], "h": f["h"],
                          "pano": bool(f["pano"]),
                          "hard": any(drawn_by_v1(f, b, HARD_CONF) for b in inside)})
    counts["views_planned"] = len(views)
    took = choose(views, a.per_group, a.seed)
    root = os.path.join(a.out, os.path.basename(os.path.normpath(a.base)))
    for sub in ("images/train", "labels/train"):
        os.makedirs(os.path.join(root, sub), exist_ok=True)
    by_frame = collections.defaultdict(list)
    for v in took:
        by_frame[v["image_id"]].append(v)
    bad = {}
    with mp.Pool(a.workers) as pool:
        for res in pool.imap_unordered(B._cut_frame, [(root, r) for _, r in sorted(by_frame.items())],
                                       chunksize=8):
            for name, err in res:
                if err:
                    bad[name] = err
    took = [v for v in took if v["name"] not in bad]
    keep = {v["name"] for v in took}
    for sub, ext in (("images/train", ".jpg"), ("labels/train", ".txt")):
        for fn in os.listdir(os.path.join(root, sub)):
            if fn[:-len(ext)] not in keep:
                os.remove(os.path.join(root, sub, fn))
    with open(os.path.join(a.base, "train.txt")) as fh:
        lines = [l.strip() for l in fh if l.strip()]
    add = ["./images/train/%s.jpg" % v["name"] for v in took]
    if set(lines) & set(add):
        raise SystemExit("%d new views are already in the tile set" % len(set(lines) & set(add)))
    with open(os.path.join(root, "train_animals.txt"), "w") as fh:
        for l in sorted(lines + add):
            fh.write(l + "\n")
    with open(os.path.join(root, "dataset_train_animals.yaml"), "w") as fh:
        fh.write("train: train_animals.txt\nval: val.txt\n\nnames:\n"
                 + "".join("  %d: %s\n" % (i, n_) for i, n_ in enumerate(B.NAMES)))
    report = {
        "created": C.now_iso(), "base": os.path.basename(os.path.normpath(a.base)),
        "labels_rows_read": n, "their_labels": dict(collections.Counter(their.values()).most_common()),
        "counts": dict(counts),
        "frames_by_use": dict(collections.Counter(kind.values())),
        "catdet_v1_on_these_animals": dict(v1),
        "tests": {"name": TEST_NAME, **dict(tc)},
        "addon": {"views": len(took), "hard": sum(1 for v in took if v["hard"]),
                  "tiles": sum(1 for v in took if v["kind"] == "tile"),
                  "whole_frames": sum(1 for v in took if v["kind"] == "full"),
                  "groups": len({v["group"] for v in took}), "failed": dict(collections.Counter(bad.values())),
                  "train_animals_list": len(lines) + len(add)},
        "params": {"per_group": a.per_group, "hard_conf": HARD_CONF, "seed": a.seed}}
    with open(os.path.join(root, "animals_manifest.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    with open(os.path.join(root, "animals_views.jsonl"), "w") as fh:
        for v in took:
            fh.write(json.dumps({k: v[k] for k in v if k != "src"}) + "\n")
    print(json.dumps(report, indent=1))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--labels", required=True, help="the other project's labels.sqlite")
    b.add_argument("--stage", required=True, help="the tile set's stage directory (facts.json, plan.json)")
    b.add_argument("--base", required=True, help="the tile set the add-on extends")
    b.add_argument("--out", required=True, help="where the add-on is written, under the tile set's name")
    b.add_argument("--tests", default=str(TESTS))
    b.add_argument("--tests-out", required=True, help="the packed test directory")
    b.add_argument("--gen1")
    b.add_argument("--gen2")
    b.add_argument("--gate")
    b.add_argument("--memory", default="8GB")
    b.add_argument("--workers", type=int, default=6)
    b.add_argument("--per-group", type=int, default=PER_GROUP)
    b.add_argument("--seed", type=int, default=B.SEED)
    b.add_argument("--refresh", action="store_true", help="gather the facts again")
    b.add_argument("--force", action="store_true", help="overwrite the test set")
    a = ap.parse_args(argv)
    return build(a)


if __name__ == "__main__":
    sys.exit(main())
