"""What the exports are, and what the next one would be.

`export.export_all` is the only thing in this project that builds a dataset,
and it has been reachable from the CLI and from one button since before this
module existed. What was missing is the answer to the two questions anyone
actually has before pressing it: what is already built, and what would come out
if I built one now.

THE REGISTRY IS THE REPORTS, NOT A DIRECTORY SCAN. Every export writes
`export_report_<date>.json` beside its products, carrying every count, path and
parameter of the run that produced it. Globbing those is exact and cheap. The
dogs dashboard infers its dataset list from the SHAPE of directories on disk --
images/{train,val} beside labels/{train,val} means `detect`, and so on -- which
it has to do, because nothing over there writes a manifest. Doing that here
would re-derive worse numbers from the same products the report already
describes, and would have to guess at `crops_<date>/`, whose class directories
are not a shape it recognises.

A REPORT OUTLIVES ITS PRODUCTS, AND THAT IS USEFUL. The layouts are big --
mostly symlinks, but the re-cut crops are real files -- and someone reclaiming
disk will delete `crops_20261013/` long before they delete a 4 KB JSON. The
report is then the only record that the export happened, so it is still a row,
marked for what it is. The same rule as the dogs page's "the directory is
gone", reached from the other direction.

WHAT THE NEXT EXPORT WOULD CONTAIN is computed from the database, never by
dry-running the export: the labels that would go in, how they split, and the
two things that quietly spoil an export and are invisible in its report
afterwards --

  * the detection layout is built only from `frame_boxes` labels, and there are
    none, so `yolo_<date>/` comes out as four empty directories beside a
    valid-looking dataset.yaml. Point a trainer at it and you get a dataset
    error rather than a clue. The backlog is reported here instead.

  * a corrected crop has to be re-cut from its source frame, and the frames
    live on four external drives. With one unmounted, those re-cuts silently
    degrade to a link of the detector's original rectangle and are counted only
    as `n_recut_failed` in the report, after the fact. Reachability is checked
    per drive BEFORE the build.

THE TRAINING SETS OF THE TWO MODELS are a second, separate thing on the same
page: what the cat detector and the cat gate were trained on. Each build
leaves its own record and the page is read off those, never off a list kept
here. See `model_sets` below for the four shapes a set has had so far. They
are built from the command line (tools/catdet, tools/catgate), one stage at a
time; this module starts none of them.
"""
import json
import os
import re
from pathlib import Path

from . import sweep as swmod
from .export import SPLIT_SALT, seq_split

REPORT_GLOB = "export_report_*.json"

# What a crop export calls the classes it files crops under, and what a
# detection export needs before it can contain anything at all.
DETECTION_TASK_TYPE = "frame_boxes"


def _report_date(path):
    name = Path(path).name
    return name[len("export_report_"):-len(".json")]


# A measured layout, keyed on the directory's own mtime. An export is written
# once and then read on every poll of the page -- every 3 seconds while a build
# is running -- and re-walking 15,400 entries each time to re-derive a number
# that only changes when a build ends is pure waste. The mtime moves when the
# directory is rewritten, which is exactly when the answer is stale.
_SIZE_CACHE = {}
_SIZE_CACHE_MAX = 64


def _dir_bytes_cached(path):
    try:
        key = (str(path), os.stat(path).st_mtime_ns)
    except OSError:
        return _dir_bytes(path)
    hit = _SIZE_CACHE.get(key)
    if hit is None:
        if len(_SIZE_CACHE) >= _SIZE_CACHE_MAX:
            _SIZE_CACHE.clear()
        hit = _SIZE_CACHE[key] = _dir_bytes(path)
    return hit


def _dir_bytes(path, cap=200_000):
    """Size and file count of a layout, following nothing.

    Symlinks are counted as entries and NOT followed: an export is mostly links
    into the crop store, and following them would report the whole corpus as
    the size of every export. `cap` stops a pathological tree turning a page
    load into a filesystem walk.
    """
    total, files, links, capped = 0, 0, 0, False
    stack = [Path(path)]
    while stack:
        d = stack.pop()
        try:
            with os.scandir(d) as it:
                for e in it:
                    if files + links >= cap:
                        capped = True
                        stack = []
                        break
                    try:
                        if e.is_symlink():
                            links += 1
                        elif e.is_dir(follow_symlinks=False):
                            stack.append(Path(e.path))
                        else:
                            files += 1
                            total += e.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return {"bytes": total, "files": files, "links": links, "capped": capped}


def list_exports(cfg, measure=True):
    """Every export that has ever been reported, newest first."""
    out = []
    try:
        reports = sorted(Path(cfg.export_dir).glob(REPORT_GLOB), reverse=True)
    except OSError:
        return out
    for rp in reports:
        try:
            rec = json.loads(rp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        paths = rec.get("paths") or {}
        present = {}
        for key in ("verified_parquet", "automated_parquet", "yolo_dir",
                    "crop_dir", "split_assignment", "yolo_dataset_yaml",
                    "crop_manifest"):
            p = paths.get(key)
            present[key] = bool(p) and os.path.exists(p)
        row = {
            "date": rec.get("date") or _report_date(rp),
            "report_path": str(rp),
            "generated_at": rec.get("generated_at"),
            "n_labels": rec.get("n_labels", 0),
            "n_sequences": rec.get("n_sequences", 0),
            "n_sequences_val": rec.get("n_sequences_val", 0),
            "val_frac": rec.get("val_frac"),
            "seq_straddles_split": rec.get("seq_straddles_split"),
            "yolo": rec.get("yolo") or {},
            "crops": rec.get("crops") or {},
            "paths": paths,
            "present": present,
            # A report whose products are all gone is still a record that the
            # export happened; it just cannot be trained from.
            "products_present": any(present.values()),
            "sizes": {},
        }
        if measure:
            for key in ("yolo_dir", "crop_dir"):
                p = paths.get(key)
                if p and present[key]:
                    row["sizes"][key] = _dir_bytes_cached(p)
        out.append(row)
    return out


def _reachable(prefix):
    try:
        return os.path.isdir(prefix)
    except OSError:
        return False


def frame_reachability(store):
    """Frame counts per MOUNT, with whether that mount is there.

    The queues point at four external drives. When one is unmounted, every
    corrected crop whose frame lives on it silently stops being re-cut and the
    export reports that only as a number afterwards.

    Rolled up to the mount and not left per directory: frame_path_roots()
    returns one row per grid cell, which is several hundred of them, and the
    question is never "is this cell there" -- cells do not disappear one at a
    time, drives do. Reachability is still tested on a real directory under
    each mount rather than on the mount point itself, because an unmounted
    drive usually leaves its empty mount point behind.
    """
    agg = {}
    for r in store.frame_path_roots():
        prefix = r["prefix"]
        parts = Path(prefix).parts
        mount = str(Path(*parts[:4])) if len(parts) >= 4 else prefix
        cur = agg.setdefault(mount, {"mount": mount, "n": 0, "n_dirs": 0,
                                     "example": prefix, "queues": set()})
        cur["n"] += r["n"]
        cur["n_dirs"] += 1
        cur["queues"].add(r["queue_name"])
        if r["n"] > 0 and not _reachable(cur["example"]):
            cur["example"] = prefix        # prefer a directory that is there
    out = []
    for rec in agg.values():
        rec["queues"] = sorted(rec["queues"])
        rec["reachable"] = _reachable(rec["example"])
        out.append(rec)
    return sorted(out, key=lambda d: -d["n"])


def preview(store, cfg, val_frac=0.2, queue=None):
    """What an export run now would contain, without running one."""
    val_frac = max(0.0, min(1.0, float(val_frac)))
    rows = store.conn().execute(
        "SELECT t.task_type, t.seq, l.label FROM tasks t "
        "JOIN labels l ON l.cand_id = t.cand_id" +
        (" WHERE t.queue_name = ?" if queue and queue != "all" else ""),
        [queue] if queue and queue != "all" else []).fetchall()

    by_label, by_task, seqs, val_seqs = {}, {}, set(), set()
    for r in rows:
        by_label[r["label"]] = by_label.get(r["label"], 0) + 1
        by_task[r["task_type"]] = by_task.get(r["task_type"], 0) + 1
        seq = r["seq"]
        if seq is None:
            continue
        seqs.add(seq)
        if seq_split(seq, val_frac) == "val":
            val_seqs.add(seq)

    # The detection layout needs frame_boxes labels and there may be none.
    backlog = store.conn().execute(
        "SELECT COUNT(*) n FROM tasks t LEFT JOIN labels l ON l.cand_id = t.cand_id "
        "WHERE t.task_type = ? AND l.cand_id IS NULL", (DETECTION_TASK_TYPE,)
    ).fetchone()["n"]

    reach = frame_reachability(store)
    unreachable = sum(r["n"] for r in reach if not r["reachable"])

    return {
        "val_frac": val_frac,
        "queue": queue or "all",
        "n_labels": len(rows),
        "by_label": by_label,
        "by_task_type": by_task,
        "n_sequences": len(seqs),
        "n_sequences_val": len(val_seqs),
        "split_salt": SPLIT_SALT,
        # The two things an export cannot tell you afterwards.
        "detection_backlog": backlog,
        "detection_labels": by_task.get(DETECTION_TASK_TYPE, 0),
        "frame_roots": reach,
        "frames_unreachable": unreachable,
        "frames_total": sum(r["n"] for r in reach),
    }


# ── the training sets of the two models ────────────────────────────────────
#
# Four shapes so far, each found by the record its builder leaves:
#
#   detector  tiles         <detect>/<name>/tiles_manifest.json
#                           (tools/catdet/build_catdet_tiles.py; an add-on of
#                           other animals sits at <detect>/<name>_animals/<name>/)
#   detector  whole frames  <detect>/catdet_vN/build_report.json
#                           (tools/catdet/build_catdet.py)
#   gate      pack          <gate>/<name>.pack.json
#                           (tools/catgate/build_gate2.py local; the pack itself
#                           is large and is kept wherever --out pointed, so this
#                           record is all the repository holds of it)
#   gate      crops         <gate>/catbin_vN/build_report.json
#                           (tools/catgate/build_catgate.py)
#
# Which run was trained on a set, and which sweep that run served, are read
# off disk too: a run's SOURCE.json, the build report filed beside a run, a
# cross-validation's folds.json, and each sweep store's catsweep.json.

TILES_MANIFEST = "tiles_manifest.json"
ANIMALS_MANIFEST = "animals_manifest.json"
PACK_SUFFIX = ".pack.json"
_WHOLE_RE = re.compile(r"^catdet_v(\d+)$")
_CROPS_RE = re.compile(r"^catbin_v(\d+)$")

_STEPS = {
    "tiles": [
        ["tools/catdet/build_catdet_tiles.py facts",
         "gathers every answer a person gave on the labelled frames, and what the dog "
         "detectors and the first cat detector drew there"],
        ["tools/catdet/build_catdet_tiles.py tests",
         "writes the frozen tests, once: every judged frame of the uploaders kept for testing"],
        ["tools/catdet/build_catdet_tiles.py plan",
         "chooses the views. A view that touches a box in doubt is left out, and all "
         "frames of one group go to the same side, train or val"],
        ["tools/catdet/build_catdet_tiles.py cut", "writes the pictures and their label files"],
        ["tools/catdet/build_catdet_tiles.py pack-tests",
         "copies the test frames beside their list"],
    ],
    "tiles_animals": [
        ["tools/catdet/build_catdet_animals.py",
         "adds frames from the other-animals project as views with no label on them, "
         "and writes their own held-out test"],
    ],
    "whole": [
        ["tools/catdet/hidden_cats.py", "screens the frames for cats nobody labelled"],
        ["tools/catdet/build_catdet.py", "writes the frames, their labels and the test set"],
        ["tools/catdet/check_catdet.py", "the checks before training"],
    ],
    "pack": [
        ["tools/catgate/gate2_v2boxes.py",
         "runs the second cat detector over the labelled frames, for the boxes it draws"],
        ["tools/catgate/build_gate2.py facts",
         "gathers people's answers from the cat, dog and other-animals projects, and "
         "the cat detectors' boxes on the same things"],
        ["tools/catgate/build_gate2.py tests",
         "writes the frozen tests, once: whole uploaders, in a working half and a sealed half"],
        ["tools/catgate/build_gate2.py rows",
         "chooses the training crops. None is from a test uploader, a test frame, or a "
         "frame taken beside one"],
        ["tools/catgate/build_gate2.py cut", "cuts the crops from the frames"],
        ["tools/catgate/build_gate2.py pack", "writes the pack and its list"],
        ["tools/catgate/build_gate2.py local", "writes the record this page reads"],
    ],
    "crops": [
        ["tools/catgate/build_catgate.py", "cuts the crops and writes the test list"],
        ["tools/catgate/check_catgate.py", "the checks before training"],
    ],
}


def _json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# A frozen-test file is megabytes of items and a cross-validation's folds are
# most of a megabyte, and this page polls. What is wanted from each is a few
# numbers, so those are kept against the file's mtime.
_PICK_CACHE = {}


def _picked(path, pick):
    try:
        key = (str(path), os.stat(path).st_mtime_ns, pick.__name__)
    except OSError:
        return None
    if key not in _PICK_CACHE:
        if len(_PICK_CACHE) >= 64:
            _PICK_CACHE.clear()
        doc = _json(path)
        _PICK_CACHE[key] = pick(doc) if isinstance(doc, dict) else None
    return _PICK_CACHE[key]


def _test_counts(doc):
    return {"counts": doc.get("counts") or {}, "items": len(doc.get("items") or [])}


def _pool_build(doc):
    return (doc.get("pool") or {}).get("dataset_build_id")


def _n(v):
    return "?" if not isinstance(v, (int, float)) else f"{int(v):,}"


def _day(v):
    return str(v or "")[:10] or None


def _runs_in_use(cfg):
    """{run: [sweep label]}: the detector and the gate each full sweep ran with."""
    out = {}
    for s in swmod.stores(cfg):
        if s["sample"]:
            continue
        prov = _json(Path(s["dir"]) / "catsweep.json") or {}
        for ref in ((prov.get("detector") or {}).get("weights"),
                    (prov.get("gate") or {}).get("model_dir")):
            parts = Path(str(ref or "")).parts
            if "runs" in parts[:-1]:
                run = parts[parts.index("runs") + 1]
                if s["label"] not in out.setdefault(run, []):
                    out[run].append(s["label"])
    return out


def _runs_trained(cfg):
    """{build id or set name: [run]}, from what each run recorded about its data."""
    out = {}
    try:
        entries = sorted(Path(cfg.runs_dir).iterdir())
    except OSError:
        return out
    for p in entries:
        if p.is_dir():
            # SOURCE.json opens its sentence with the set's name
            words = str((_json(p / "SOURCE.json") or {}).get("trained_on") or "").split()
            refs = [words[0] if words else None, _picked(p / "folds.json", _pool_build)]
        elif p.name.endswith("_build_report.json") and "." in p.name:
            refs, p = [(_json(p) or {}).get("build_id")], Path(p.name.split(".", 1)[0])
        else:
            continue
        for ref in refs:
            if ref and p.name not in out.setdefault(ref, []):
                out[ref].append(p.name)
    return out


def _used(runs, in_use, part):
    """One sentence per run trained on a set, with the sweeps it served."""
    out = []
    for run in runs:
        gens = in_use.get(run) or []
        out.append({"run": run, "in_use": bool(gens),
                    "text": ("the %s of the %s sweep%s" % (
                        part, " and ".join(gens), "s" if len(gens) > 1 else ""))
                    if gens else "not the %s of any sweep" % part})
    return out


def _tile_set(d, man, detect_dir):
    lists, p = man.get("lists") or {}, man.get("params") or {}

    def views(key):
        row = lists.get(key) or {}
        return "%s views: %s with a cat, %s with dogs only, %s with neither" % (
            _n(row.get("views")), _n(row.get("cat")), _n(row.get("dog_only")),
            _n(row.get("background")))

    rows = [["train", views("train")], ["val", views("val")],
            ["frames", "%s labelled frames gave at least one view, of %s read"
             % (_n(man.get("frames_with_a_view")), _n(man.get("frames_in")))]]
    steps = list(_STEPS["tiles"])
    tests = []
    name = man.get("tests")
    got = _picked(Path(detect_dir) / ("%s.json" % name), _test_counts) if name else None
    if got:
        c = got["counts"]
        tests.append({"name": name, "text": "%s frames: %s cats, %s dogs, %s other animals, "
                      "%s things that are not an animal" % (
                          _n(got["items"]), _n(c.get("boxes_cat")), _n(c.get("boxes_dog")),
                          _n(c.get("boxes_other_animal")), _n(c.get("boxes_not_animal")))})
    # the add-on is written as a tree to lay over the set: <name>_animals/<name>/
    add = _json(Path(detect_dir) / ("%s_animals" % d.name) / d.name / ANIMALS_MANIFEST)
    if add:
        a, t = add.get("addon") or {}, add.get("tests") or {}
        rows.insert(2, ["added", "%s views of other animals, with no label on them; "
                                 "train with them is %s views"
                        % (_n(a.get("views")), _n(a.get("train_animals_list")))])
        steps += _STEPS["tiles_animals"]
        if t.get("name"):
            tests.append({"name": t["name"], "text": "%s frames: %s other animals"
                          % (_n(t.get("frames")), _n(t.get("boxes_other_animal")))})
    return {
        "name": d.name, "kind": "detector", "shape": "tiles", "built": _day(man.get("created")),
        "what": "Each labelled frame gives two kinds of view: a %s px square cut at the "
                "file's own size round every judged box, and the whole frame shrunk to "
                "%s px. Classes: %s. A box a person called another animal or not an "
                "animal is background. Labels are people's answers only."
                % (_n(p.get("TILE")), _n(p.get("FULL_LONG")),
                   " and ".join(man.get("names") or []) or "?"),
        "rows": rows, "tests": tests, "steps": steps,
        "files": "on this disk" if (d / "images").is_dir() else "the record only: its pictures are gone",
        "refs": [d.name],
    }


def _whole_set(d, rep, detect_dir):
    sp = rep.get("splits") or {}

    def frames(key):
        row = sp.get(key) or {}
        return "%s frames, %s cats" % (_n(row.get("frames")), _n(row.get("cats")))

    pipe = _json(Path(detect_dir) / ("%s.pipeline.json" % d.name))
    rows = [["train", frames("train")], ["val", frames("val")], ["test", frames("test")]]
    if pipe is not None:
        rows.append(["checks", "passed" if pipe.get("ok") else
                     "FAILED: %s" % (pipe.get("failed_step") or "?")])
    classes = rep.get("classes")
    return {
        "name": d.name, "kind": "detector", "shape": "whole", "built": _day(rep.get("created_at")),
        "what": "Whole frames shrunk to %s px. %s%s"
                % (_n(rep.get("imgsz")),
                   ("Classes: %s. " % ", ".join(str(c) for c in (
                       classes.values() if isinstance(classes, dict) else classes)))
                   if classes else "",
                   "Labels are people's answers only."
                   if str(rep.get("label_rule") or rep.get("label_source") or "")
                   .startswith("human labels only") else ""),
        "rows": rows, "tests": [], "steps": list(_STEPS["whole"]),
        "files": "on this disk" if (d / "dataset.yaml").is_file() else "the record only",
        "refs": [rep.get("build_id"), d.name],
    }


def _pack_set(path, doc):
    pack, tdoc = doc.get("pack") or {}, doc.get("tests") or {}

    def crops(key):
        row = pack.get(key) or {}
        return "%s crops: %s cat, %s not a cat" % (
            _n(sum(v for v in row.values() if isinstance(v, int))),
            _n(row.get("cat")), _n(row.get("not_cat")))

    k = pack.get("kinds") or {}
    # The record's own labels were written when the first detector was "the
    # one in use"; said by generation they stay true.
    said = {"v1_hits": "on boxes of the first cat detector",
            "v2_hits": "on boxes of the second cat detector",
            "animals": "of livestock and other animals",
            "old_test": "from the first gate's own test"}
    parts, total = [], 0
    for key, s in (tdoc.get("sets") or {}).items():
        n = sum(v for half in ("dev", "sealed", "continuity")
                for v in (s.get(half) or {}).values() if isinstance(v, int))
        total += n
        parts.append("%s %s" % (_n(n), said.get(key) or "in the set %s" % key))
    tests = [{"name": tdoc.get("name") or "?",
              "text": "%s crops of uploaders never trained on: %s"
                      % (_n(total), ", ".join(parts))}] if parts else []
    tr = doc.get("trained") or {}
    return {
        "name": pack.get("name") or path.name[:-len(PACK_SUFFIX)], "kind": "gate",
        "shape": "pack", "built": _day(pack.get("created") or doc.get("built")),
        "what": "Crops of single boxes, each with a person's answer: cat or not a cat. "
                "Besides the first gate's own crops it holds the boxes the cat detectors "
                "drew on things a person labelled, dogs from the dog project and "
                "livestock from the other-animals project.",
        "rows": [["train", crops("train")], ["val", crops("val")],
                 ["what is in them", "%s cats, %s dogs, %s other animals, %s objects" % (
                     _n(k.get("cat")), _n(k.get("dog")), _n(k.get("other_animal")),
                     _n(k.get("object")))]],
        "tests": tests, "steps": list(_STEPS["pack"]),
        "files": "kept outside this repository (%s GiB); this is its record"
                 % pack.get("size_gib") if pack.get("size_gib") else "kept outside this repository",
        "refs": [pack.get("name")],
        "used": [{"run": None, "in_use": bool(tr.get("in_use")),
                  "text": ". ".join(str(v).rstrip(".") for v in (tr.get("what"), tr.get("note"))
                                    if v) + "."}]
        if tr.get("what") or tr.get("note") else [],
    }


def _crops_set(d, rep):
    sp = rep.get("splits_summary") or {}

    def crops(key):
        row = sp.get(key) or {}
        return "%s crops: %s cat, %s not a cat" % (
            _n(row.get("crops")), _n(row.get("cat")), _n(row.get("not_cat")))

    return {
        "name": d.name, "kind": "gate", "shape": "crops", "built": _day(rep.get("created_at")),
        "what": "Crops of the first dog detector's boxes that a person labelled: cat, or "
                "not a cat (a dog, another animal, an object).%s"
                % (" Labels are people's answers only."
                   if str(rep.get("label_rule") or "").startswith("human labels only") else ""),
        "rows": [["train", crops("train")], ["val", crops("val")], ["test", crops("test")]],
        "tests": [], "steps": list(_STEPS["crops"]),
        "files": "on this disk" if (d / "train").is_dir() else "the record only",
        "refs": [rep.get("build_id"), d.name],
    }


def model_sets(cfg):
    """{"detector": [...], "gate": [...]}: every training set that left a
    record, newest first, the first of each marked `latest`."""
    detect_dir, gate_dir = Path(cfg.detect_dir), Path(cfg.data_dir) / "gate"
    found = []
    try:
        entries = sorted(detect_dir.iterdir())
    except OSError:
        entries = []
    for d in entries:
        if not d.is_dir() or d.name.startswith("."):
            continue                    # a dot-directory is a build in progress
        man = _json(d / TILES_MANIFEST)
        if isinstance(man, dict):
            found.append(_tile_set(d, man, detect_dir))
        elif _WHOLE_RE.match(d.name):
            rep = _json(d / "build_report.json")
            if isinstance(rep, dict):
                found.append(_whole_set(d, rep, detect_dir))
    try:
        entries = sorted(gate_dir.iterdir())
    except OSError:
        entries = []
    for d in entries:
        if d.name.startswith("."):
            continue
        if d.is_file() and d.name.endswith(PACK_SUFFIX):
            doc = _json(d)
            if isinstance(doc, dict) and isinstance(doc.get("pack"), dict):
                found.append(_pack_set(d, doc))
        elif d.is_dir() and _CROPS_RE.match(d.name):
            rep = _json(d / "build_report.json")
            if isinstance(rep, dict):
                found.append(_crops_set(d, rep))

    trained, in_use = _runs_trained(cfg), _runs_in_use(cfg)
    out = {"detector": [], "gate": []}
    for s in sorted(found, key=lambda r: (r["built"] or "", r["name"]), reverse=True):
        runs = []
        for ref in s.pop("refs"):
            runs += [r for r in trained.get(ref, []) if r not in runs]
        s["used"] = s.get("used", []) + _used(
            runs, in_use, "detector" if s["kind"] == "detector" else "cat gate")
        s["latest"] = not out[s["kind"]]
        out[s["kind"]].append(s)
    return out
