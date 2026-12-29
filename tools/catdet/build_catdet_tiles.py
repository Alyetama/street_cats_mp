#!/usr/bin/env python3
"""Build the cat detector's native-resolution tile dataset and its frozen tests.

    python tools/catdet/build_catdet_tiles.py facts --stage DIR
    python tools/catdet/build_catdet_tiles.py tests --stage DIR
    python tools/catdet/build_catdet_tiles.py plan  --stage DIR
    python tools/catdet/build_catdet_tiles.py cut   --stage DIR --out DIR
    python tools/catdet/build_catdet_tiles.py pack-tests --stage DIR --out DIR

Runs under mp14 (duckdb, pyarrow, PIL, numpy). CPU only.

WHY. catdet_v1 trained on whole frames at 1280 with one class. Measured on its
sweep (docs/catdet_v1_sweep_review.md): half of the labelled cats are under
32 px in front of the model, it draws a cat box on about a third of unseen
dogs, and it saw 811 of the roughly 5,000 reviewed frames with no cat. This
build is the dog project's tile build (its tools/detect/build_dogdet_tiles.py)
for the cat labels:

  * two classes, 0 cat and 1 dog, both from HUMAN verdicts only. A dog is a
    thing with a name, not something to ignore. A run that wants one class
    trains with `classes=0`: the dog boxes then count as background.
  * views at the file's own resolution (a square TILE cut round every judged
    box) beside the whole frame downscaled to FULL_LONG.
  * every reviewed frame can give views, not a capped share of them.

A VIEW IS TAKEN WHEN EVERYTHING IN IT IS KNOWN. Every box in a view must be

  * a box a person called a cat or a dog           -> a label
  * a box a person called not_animal/other_animal  -> background, on purpose

and a view never touches a DOUBT: a box people marked unsure or disagreed on,
a first-generation dog-detector proposal nobody reviewed, a box of the newer
dog detector its gate scores at DOUBT_P or over, any catdet_v1 sweep box and
any COCO-screen cat box that no judged box covers. A model's opinion is never
a label here. It only decides which views are left out.

THE SPLIT IS BY GROUP, with catdet_v1's rules: sequences joined by capture
twins, co-captures, near-duplicate frames (dHash) and the dedup map. The test
creators are the v1 reservation (data/detect/catdet_test_v1.json): their
frames are tests only, and whatever shares a group with them is dropped.

Nothing here writes labels.sqlite or an earlier dataset. Outputs go to
--stage and --out, and `tests` writes data/detect/catdet_tests_v2.json once.
"""
import argparse
import collections
import glob
import hashlib
import json
import os
import random
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "tools" / "catgate"))
import catdet_common as C  # noqa: E402
import frame_moves  # noqa: E402

NAMES = ("cat", "dog")
NOT_LABELS = frozenset({"not_animal", "other_animal"})
TILE = 1280          # the square cut, in the file's own pixels
SHRINK = (1280, 960, 640)   # sizes tried, largest first
MATCH_IOU = 0.5      # two boxes are one thing ...
CONTAIN = 0.8        # ... or one lies this much inside the other,
CONTAIN_IOU = 0.2    # while still overlapping this much
DOUBT_P = 0.2        # an unjudged gen-2 dog box the dog gate scores at or over this
DOUBT_CONF2 = 0.25   # ... or, with no gate score, at this detector confidence
CAT_DOUBT_CONF = 0.05   # an unjudged catdet_v1 sweep box (the store's own floor)
COCO_CONF = 0.5      # an unjudged COCO-screen cat box (the v1 screen's own bar)
KEEP_VISIBLE = 0.6   # a labelled box cut by the tile edge is a label from here
DROP_VISIBLE = 0.1   # ... and ignorable under here; between is a bad cut
FULL_LONG = 1920     # long side of the downscaled whole-frame view
SEED = 0
TESTS = C.DETECT / "catdet_tests_v2.json"
BANDS = ((0, 16), (16, 32), (32, 64), (64, 1e9))


# ── geometry (the dog tile build's) ─────────────────────────────────────────

def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0.0


def same_thing(a, b):
    """One object under two boxes: overlap, or one inside the other while
    they are still of a size."""
    i = inter(a, b)
    if i <= 0:
        return False
    u = area(a) + area(b) - i
    if u > 0 and i / u >= MATCH_IOU:
        return True
    small = min(area(a), area(b))
    return small > 0 and i / small >= CONTAIN and u > 0 and i / u >= CONTAIN_IOU


def visible(box, tile):
    a = area(box)
    return inter(box, tile) / a if a > 0 else 0.0


def clip(box, tile):
    return (max(box[0], tile[0]), max(box[1], tile[1]), min(box[2], tile[2]), min(box[3], tile[3]))


def tile_ok(tile, labelled, doubts):
    """Usable when no doubt touches it and no labelled box is cut in two by
    its edge. Returns [(clipped box, class)] or None. labelled: [(box, class)]."""
    for d in doubts:
        if inter(d, tile) > 0:
            return None
    out = []
    for b, cls in labelled:
        v = visible(b, tile)
        if v >= KEEP_VISIBLE:
            out.append((clip(b, tile), cls))
        elif v > DROP_VISIBLE:
            return None
    return out


def place(target, w, h, labelled, doubts, rng, size=TILE, tries=24):
    """A tile of `size` holding all of `target`, or None. The first try
    centres the target; the rest move it about the tile."""
    sw, sh = min(size, w), min(size, h)
    if target[2] - target[0] > sw or target[3] - target[1] > sh:
        return None
    lo_x, hi_x = max(0.0, target[2] - sw), min(target[0], w - sw)
    lo_y, hi_y = max(0.0, target[3] - sh), min(target[1], h - sh)
    if lo_x > hi_x or lo_y > hi_y:
        return None
    for k in range(tries):
        if k == 0:
            x = min(max((target[0] + target[2]) / 2 - sw / 2, lo_x), hi_x)
            y = min(max((target[1] + target[3]) / 2 - sh / 2, lo_y), hi_y)
        else:
            x, y = rng.uniform(lo_x, hi_x), rng.uniform(lo_y, hi_y)
        x, y = float(int(x)), float(int(y))
        tile = (x, y, x + sw, y + sh)
        if visible(target, tile) < 0.999:
            continue
        got = tile_ok(tile, labelled, doubts)
        if got is not None:
            return tile, got
    return None


def size1280(box, w, h):
    """The box's short side as a 1280 sweep sees it."""
    return min(box[2] - box[0], box[3] - box[1]) * min(1.0, 1280.0 / max(w, h, 1))


def frame_rng(iid):
    return random.Random(int(hashlib.sha256(("%d:%s" % (SEED, iid)).encode()).hexdigest()[:12], 16))


# ── what is known about a frame ─────────────────────────────────────────────

def resolve(fr):
    """Sort a frame's boxes into cats, dogs, not-cats and doubts.

    fr: a facts row. Returns {'cats': [box], 'dogs': [box],
    'nots': [(box, role)], 'doubts': [box], 'why': {reason: n}, 'bad': why|None}.
    """
    w, h = float(fr["w"]), float(fr["h"])
    why = collections.Counter()
    if fr.get("unlocated"):
        return {"cats": [], "dogs": [], "nots": [], "doubts": [], "why": why, "bad": "unreviewed_box_not_found"}

    def fit(b):
        c = (max(0.0, b[0]), max(0.0, b[1]), min(w, b[2]), min(h, b[3]))
        return c if c[2] - c[0] >= 1 and c[3] - c[1] >= 1 else None

    rows = [{"cand_id": r[0], "det_idx": r[1], "label": r[2], "box": tuple(r[3]),
             "corrected": bool(r[4]), "labeled_at": r[5]} for r in fr["rows"]]
    for r in rows:
        b = r["box"]
        if b[0] < -1 or b[1] < -1 or b[2] > w + 1 or b[3] > h + 1 or fit(b) is None:
            return {"cats": [], "dogs": [], "nots": [], "doubts": [], "why": why, "bad": "box_outside"}
    cats, dogs, nots, doubts = [], [], [], []
    for members in C.cluster_rows(rows):
        labels = {m["label"] for m in members}
        boxes = [fit(m["box"]) for m in members]
        if labels == {"cat"} or labels == {"dog"}:
            b, _rule = C.box_rule(members)
            if b is None:
                doubts += boxes
                why["loose_merge"] += 1
            else:
                (cats if labels == {"cat"} else dogs).append(fit(b))
        elif labels <= NOT_LABELS:
            b, _rule = C.box_rule(members)
            if b is None:           # boxes of one non-animal that do not nest: its extent
                b = (min(x[0] for x in boxes), min(x[1] for x in boxes),
                     max(x[2] for x in boxes), max(x[3] for x in boxes))
            nots.append((fit(b), "other_animal" if labels == {"other_animal"} else "not_animal"))
        else:
            doubts += boxes
            why["unsure" if "unsure" in labels else "people_disagree"] += 1
    settled = cats + dogs + [b for b, _ in nots] + doubts

    def model_box(box, reason):
        b = fit(box)
        if b is None or any(same_thing(b, s) for s in settled):
            return
        doubts.append(b)
        settled.append(b)
        why[reason] += 1

    for _di, box in fr.get("unrev") or []:
        model_box(box, "unreviewed_proposal")
    for _di, conf, box, p in fr.get("dog2") or []:
        if (p is not None and p >= DOUBT_P) or (p is None and conf >= DOUBT_CONF2):
            model_box(box, "dog_detector_gen2")
    for _di, conf, box in fr.get("cat1") or []:
        if conf >= CAT_DOUBT_CONF:
            model_box(box, "catdet_v1")
    for conf, box in fr.get("coco") or []:
        if conf >= COCO_CONF:
            model_box(box, "coco_screen")
    return {"cats": cats, "dogs": dogs, "nots": nots, "doubts": doubts, "why": why, "bad": None}


def plan_frame(fr, known, rng):
    """The views cut from one frame: [{'kind', 'tile', 'labels', 'why'}].

    'full'  the whole frame, downscaled: only when nothing in it is in doubt
    'tile'  a native-resolution square round a judged box
    """
    w, h = fr["w"], fr["h"]
    labelled = [(b, 0) for b in known["cats"]] + [(b, 1) for b in known["dogs"]]
    nots = [b for b, _ in known["nots"]]
    doubts = known["doubts"]
    out = []
    whole = (0.0, 0.0, float(w), float(h))
    if not doubts and (labelled or nots):
        out.append({"kind": "full", "tile": whole, "labels": list(labelled), "why": "complete"})
    if max(w, h) <= TILE:
        return out
    done = []
    for kind, boxes in (("cat", known["cats"]), ("dog", known["dogs"]), ("not", nots)):
        for b in boxes:
            if any(visible(b, t) >= 0.999 for t in done):
                continue
            got = None
            for size in SHRINK:
                got = place(b, w, h, labelled, doubts, rng, size=size)
                if got:
                    break
            if not got:
                continue
            tile, labels = got
            done.append(tile)
            out.append({"kind": "tile", "tile": tile, "labels": labels, "why": kind})
    return out


def yolo_lines(labels, tile):
    tw, th = tile[2] - tile[0], tile[3] - tile[1]
    out = []
    for b, cls in labels:
        x1, y1 = max(0.0, b[0] - tile[0]), max(0.0, b[1] - tile[1])
        x2, y2 = min(tw, b[2] - tile[0]), min(th, b[3] - tile[1])
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        out.append("%d %.6f %.6f %.6f %.6f\n" % (cls, (x1 + x2) / 2 / tw, (y1 + y2) / 2 / th,
                                                 (x2 - x1) / tw, (y2 - y1) / th))
    return "".join(out)


# ── facts: everything the labels and the stores say, one row per frame ──────

def dog_data_dir():
    dog = frame_moves._dog_repo()
    return os.path.join(dog, "data") if dog else None


def _first_line(path):
    try:
        with open(path) as fh:
            return fh.readline().strip() or None
    except OSError:
        return None


def _hashes(path):
    """(dHash-64, dHash-256) of a frame, as hex. The decode is reduced by the
    JPEG decoder itself (draft), so a 12 MP frame costs a few milliseconds."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    try:
        im = Image.open(path)
        im.draft("L", (272, 272))
        im = im.convert("L")
    except Exception:  # noqa: BLE001
        return None
    out = []
    for size in (8, 16):
        px = list(im.resize((size + 1, size), Image.BILINEAR).getdata())
        bits = 0
        for r in range(size):
            row = px[r * (size + 1):(r + 1) * (size + 1)]
            for c in range(size):
                bits = (bits << 1) | (1 if row[c] < row[c + 1] else 0)
        out.append("%x" % bits)
    return out


def facts(a, rows=None, out_name="facts.json"):
    """Everything the build needs to know about each judged frame. `rows`
    ({image_id: [row]}, n) replaces the cat project's own human verdicts: the
    other-animals add-on passes another project's, shaped the same way."""
    import duckdb
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(a.stage, exist_ok=True)
    dd = dog_data_dir()
    gen1 = a.gen1 or (dd and _first_line(os.path.join(dd, "detect_root.txt.gen1")))
    gen2 = a.gen2 or (dd and _first_line(os.path.join(dd, "detect_root.txt")))
    gate = a.gate or (dd and os.path.join(dd, "gate"))
    for name, p in (("--gen1", gen1), ("--gen2", gen2), ("--gate", gate)):
        if not p or not os.path.isdir(p):
            raise SystemExit("%s: the dog project's store is not at %r; name it" % (name, p))
    sweep = Path(os.environ.get("CATSWEEP_STORE") or (C.DATA / "sweep"))

    rows_by_frame, n_rows = rows if rows is not None else C.load_human_rows()
    ids = sorted(rows_by_frame)
    print("human crop verdicts: %d rows on %d frames" % (n_rows, len(ids)), flush=True)

    def probe(iid):
        p = rows_by_frame[iid][0]["frame_path"]
        if not os.path.isfile(p):
            p = frame_moves.resolve(p)
        return iid, p, C.header_dims(p)
    with ThreadPoolExecutor(32) as ex:
        where = {i: (p, d) for i, p, d in ex.map(probe, ids)}
    meta = C.ga_meta(ids)
    print("frame headers read: %d, ga_meta rows: %d" % (
        sum(1 for p, d in where.values() if d), len(meta)), flush=True)

    con = duckdb.connect()
    con.execute("SET memory_limit='%s'" % a.memory)
    con.execute("PRAGMA threads=4")
    con.execute("CREATE TEMP TABLE want(image_id UBIGINT)")
    con.executemany("INSERT INTO want VALUES (?)", [(i,) for i in ids])

    def det(root):
        g = os.path.join(root, "shards", "*", "*", "*", "*", "*.det.parquet").replace("'", "''")
        return con.execute(
            "SELECT d.image_id, d.det_idx, any_value(d.conf), any_value(d.x1), any_value(d.y1), "
            "any_value(d.x2), any_value(d.y2) FROM read_parquet('%s', hive_partitioning=true) d "
            "SEMI JOIN want w ON w.image_id = d.image_id GROUP BY 1, 2" % g).fetchall()

    dog1 = collections.defaultdict(dict)
    for iid, di, conf, x1, y1, x2, y2 in det(gen1):
        dog1[int(iid)][int(di)] = [float(x1), float(y1), float(x2), float(y2)]
    print("dog gen-1 store: boxes on %d frames" % len(dog1), flush=True)
    pdog = {}
    shards = sorted(glob.glob(os.path.join(gate, "gate-*.parquet")))
    if not shards:
        raise SystemExit("%s holds no gate shards" % gate)
    for iid, di, p in con.execute(
            "SELECT g.image_id, g.det_idx, any_value(g.p_dog) FROM read_parquet(%r) g "
            "SEMI JOIN want w ON w.image_id = CAST(g.image_id AS UBIGINT) GROUP BY 1, 2" % (shards,)).fetchall():
        pdog[(int(iid), int(di))] = None if p is None else float(p)
    dog2 = collections.defaultdict(list)
    for iid, di, conf, x1, y1, x2, y2 in det(gen2):
        dog2[int(iid)].append([int(di), round(float(conf), 4),
                               [float(x1), float(y1), float(x2), float(y2)],
                               pdog.get((int(iid), int(di)))])
    print("dog gen-2 store: boxes on %d frames, %d with a gate score" % (
        len(dog2), sum(1 for v in dog2.values() for r in v if r[3] is not None)), flush=True)
    cat1 = collections.defaultdict(list)
    for iid, di, conf, x1, y1, x2, y2 in det(str(sweep)):
        cat1[int(iid)].append([int(di), round(float(conf), 4),
                               [float(x1), float(y1), float(x2), float(y2)]])
    g = str(sweep / "shards" / "*" / "*" / "*" / "*" / "*.img.parquet").replace("'", "''")
    swept = {int(r[0]) for r in con.execute(
        "SELECT DISTINCT i.image_id FROM read_parquet('%s', hive_partitioning=true) i "
        "SEMI JOIN want w ON w.image_id = i.image_id" % g).fetchall()}
    print("catdet_v1 sweep: %d of the frames swept, boxes on %d" % (len(swept), len(cat1)), flush=True)
    # first-generation dog proposals nobody reviewed (catdet_v1's own exclusion rule)
    reviewed = {(i, r["det_idx"]) for i, rs in rows_by_frame.items() for r in rs}
    unrev = collections.defaultdict(list)
    for iid, di in con.execute(
            "SELECT DISTINCT p.image_id, p.det_idx FROM read_parquet('%s') p SEMI JOIN want w "
            "ON w.image_id = p.image_id" % str(C.DET_POOL).replace("'", "''")).fetchall():
        if (int(iid), int(di)) not in reviewed:
            unrev[int(iid)].append([int(di), dog1.get(int(iid), {}).get(int(di))])
    print("unreviewed proposals: %d on %d frames (%d with no box in the gen-1 store)" % (
        sum(len(v) for v in unrev.values()), len(unrev),
        sum(1 for v in unrev.values() for r in v if r[1] is None)), flush=True)
    coco, screened = collections.defaultdict(list), set()
    for path in sorted(glob.glob(str(C.HIDDEN_DIR / "screen_raw*.jsonl"))):
        with open(path) as fh:
            for line in fh:
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                iid = int(d["image_id"])
                screened.add(iid)
                for x1, y1, x2, y2, conf, _cls in d.get("dets") or []:
                    coco[iid].append([round(float(conf), 4), [float(x1), float(y1), float(x2), float(y2)]])
    v1 = {}
    for sub in ("catdet_v1", "catdet_test_v1"):
        mp = C.DETECT / sub / "manifest.parquet"
        if mp.exists():
            for iid, sp in con.execute("SELECT image_id, split FROM read_parquet('%s')"
                                       % str(mp).replace("'", "''")).fetchall():
                v1[int(iid)] = sp
    dedup = collections.defaultdict(list)
    dm = C.QUEUE_DIR / "dedup_map.parquet"
    if dm.exists():
        cand_frame = {r["cand_id"]: i for i, rs in rows_by_frame.items() for r in rs}
        for cid, cl in con.execute("SELECT cand_id, cluster FROM read_parquet('%s')"
                                   % str(dm).replace("'", "''")).fetchall():
            if cid in cand_frame:
                dedup[cand_frame[cid]].append(str(cl))

    out, left = {}, collections.Counter()
    for iid in ids:
        rows = rows_by_frame[iid]
        r0 = rows[0]
        src, dims = where[iid]
        m = meta.get(iid)
        if iid in C.ROTATED_DROP:
            left["rotated_frame"] += 1
        elif dims is None:
            left["frame_unreadable"] += 1
        elif not r0["width"] or not r0["height"]:
            left["no_frame_size"] += 1
        elif (abs(dims[0] - int(r0["width"])) > C.SIZE_TOL * int(r0["width"])
              or abs(dims[1] - int(r0["height"])) > C.SIZE_TOL * int(r0["height"])):
            left["size_mismatch"] += 1
        elif not m or not m.get("creator"):
            left["no_creator"] += 1
        elif m["seq"] != r0["seq"]:
            left["seq_mismatch"] += 1
        elif iid not in swept and iid not in screened:
            left["no_cat_model_looked"] += 1
        else:
            ur = unrev.get(iid, [])
            out[str(iid)] = {
                "w": dims[0], "h": dims[1], "src": src, "seq": r0["seq"], "creator": m["creator"],
                "ts": m["ts"], "lon": m["lon"], "lat": m["lat"],
                "pano": bool(r0["is_pano"]) or dims[0] >= 1.9 * dims[1],
                "rows": [[r["cand_id"], r["det_idx"], r["label"], list(r["box"]), r["corrected"],
                          r["labeled_at"]] for r in rows],
                "unrev": [r for r in ur if r[1] is not None],
                "unlocated": any(r[1] is None for r in ur),
                "dog2": dog2.get(iid, []), "cat1": cat1.get(iid, []), "coco": coco.get(iid, []),
                "swept": iid in swept, "screened": iid in screened, "v1": v1.get(iid),
                "dedup": sorted(set(dedup.get(iid, []))),
            }
    print("frames kept: %d; left out %s" % (len(out), dict(left)), flush=True)
    keys = sorted(out)
    with ThreadPoolExecutor(a.workers) as ex:
        for k, hh in zip(keys, ex.map(lambda k: _hashes(out[k]["src"]), keys)):
            out[k]["dhash"] = hh
    bad = [k for k in keys if out[k]["dhash"] is None]
    for k in bad:
        del out[k]
    left["hash_failed"] = len(bad)
    print("frames hashed: %d (%d could not be decoded)" % (len(out), len(bad)), flush=True)
    doc = {"created": C.now_iso(), "labels_rows": n_rows, "left_out": dict(left),
           "params": {"gen1": os.path.basename(gen1.rstrip("/")), "gen2": os.path.basename(gen2.rstrip("/")),
                      "gate": os.path.basename(gate.rstrip("/")),
                      "det_gate_pool_sha256": C.sha256_file(C.DET_POOL),
                      "reservation_sha256": C.sha256_file(C.RESERVATION)},
           "frames": out}
    path = os.path.join(a.stage, out_name)
    with open(path + ".tmp", "w") as fh:
        json.dump(doc, fh)
    os.replace(path + ".tmp", path)
    print("wrote %s" % path, flush=True)
    return 0


def load_facts(stage):
    with open(os.path.join(stage, "facts.json")) as fh:
        return json.load(fh)


# ── groups and the test closure (catdet_v1's rules) ─────────────────────────

class UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return 0
        self.p[max(ra, rb)] = min(ra, rb)
        return 1


def grouping(fr):
    """{iid: group}, the test frames, the frames dropped for touching them,
    and the counts. fr: facts['frames']."""
    with open(C.RESERVATION) as fh:
        test_creators = set(json.load(fh)["creators"])
    keys = sorted(fr)
    uf, unions = UF(), collections.Counter()
    for k in keys:
        uf.union("f:" + k, "s:" + str(fr[k]["seq"]))
        for cl in fr[k].get("dedup") or []:
            unions["dedup_map"] += uf.union("f:" + k, "d:" + cl)
    caps = [(k, {"creator": fr[k]["creator"], "ts": fr[k]["ts"], "lon": fr[k]["lon"], "lat": fr[k]["lat"]})
            for k in keys]
    for x, y in C.capture_twins(caps):
        unions["capture_twin"] += uf.union("f:" + x, "f:" + y)
    cocap = C.co_captures(caps)
    for x, y in cocap:
        unions["co_capture"] += uf.union("f:" + x, "f:" + y)
    for x, y in C.confirmed_dhash_pairs([(k, int(fr[k]["dhash"][0], 16), int(fr[k]["dhash"][1], 16))
                                         for k in keys]):
        unions["dhash"] += uf.union("f:" + x, "f:" + y)
    croot = C.linked_creators(cocap, {k: fr[k]["creator"] for k in keys})
    reserved_roots = {croot[c] for c in test_creators if c in croot}
    linked = {c for c, r in croot.items() if r in reserved_roots and c not in test_creators}
    names = collections.defaultdict(set)
    for k in keys:
        names[uf.find("f:" + k)].add(str(fr[k]["seq"]))
    group = {k: "g:" + min(names[uf.find("f:" + k)]) for k in keys}
    members = collections.defaultdict(list)
    for k in keys:
        members[group[k]].append(k)
    test, dropped = set(), {}
    for g, lst in members.items():
        if any(fr[k]["creator"] in test_creators for k in lst):
            for k in lst:
                if fr[k]["creator"] in test_creators:
                    test.add(k)
                else:
                    dropped[k] = "test_group_other_creator"
    for k in keys:
        if fr[k]["creator"] in linked and k not in dropped and k not in test:
            dropped[k] = "co_capture_linked_creator"
    return group, test, dropped, {"unions": dict(unions), "groups": len(members),
                                  "test_creators": len(test_creators), "linked_creators": sorted(linked)}


# ── tests: frozen before anything is trained ────────────────────────────────

def tests(a):
    fr = load_facts(a.stage)["frames"]
    if os.path.exists(a.out) and not a.force:
        raise SystemExit("%s exists: a test set is cut once. --force only if nothing has been "
                         "scored on it." % a.out)
    group, test, _dropped, ginfo = grouping(fr)
    items, counts = [], collections.Counter()
    for k in sorted(test):
        f = fr[k]
        known = resolve(f)
        if known["bad"]:
            counts["left_out_" + known["bad"]] += 1
            continue
        boxes = ([{"box": list(b), "role": "cat"} for b in known["cats"]]
                 + [{"box": list(b), "role": "dog"} for b in known["dogs"]]
                 + [{"box": list(b), "role": role} for b, role in known["nots"]])
        if not boxes:
            counts["left_out_nothing_judged"] += 1
            continue
        for b in boxes:
            b["px1280"] = size1280(b["box"], f["w"], f["h"])
            counts["boxes_" + b["role"]] += 1
        name = "cat_frames" if known["cats"] else "no_cat_frames"
        complete = not known["doubts"]
        counts[name] += 1
        counts[name + ("_complete" if complete else "_with_doubts")] += 1
        items.append({"set": name, "image_id": k, "w": f["w"], "h": f["h"], "seq": f["seq"],
                      "group": "c:%s" % f["creator"], "pano": bool(f["pano"]), "complete": complete,
                      "in_v1_test": f.get("v1") == "test", "boxes": boxes,
                      "doubts": [list(d) for d in known["doubts"]]})
    out = {
        "name": "catdet_tests_v2", "reservation": os.path.basename(str(C.RESERVATION)),
        "reservation_sha256": C.sha256_file(C.RESERVATION),
        "purpose": "frozen cat-detector tests: every judged frame of the creators reserved for "
                   "catdet_v1. Nothing of these creators, or of a group they touch, is trained or "
                   "validated on.",
        "sets": {
            "cat_frames": "frames with at least one box a person called a cat. Cats found, by size.",
            "no_cat_frames": "frames where a person judged boxes and none is a cat.",
        },
        "roles": {"cat": "a cat to find",
                  "dog": "a box a person called a dog: the share a model draws as a cat is its dog "
                         "firing rate",
                  "not_animal": "a box a person called not an animal",
                  "other_animal": "a box a person called another animal"},
        "complete": "true when nothing on the frame is in doubt: only then are a model's other "
                    "boxes counted as false boxes. Doubts are listed so a scorer can ignore boxes "
                    "on them.",
        "counts": dict(counts), "grouping": ginfo, "items": items,
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out + ".tmp", "w") as fh:
        json.dump(out, fh)
    os.replace(a.out + ".tmp", a.out)
    print(json.dumps(out["counts"], indent=1, sort_keys=True))
    print("%d test frames -> %s" % (len(items), a.out))
    return 0


# ── plan: the split and every view ──────────────────────────────────────────

def plan(a):
    doc = load_facts(a.stage)
    fr = doc["frames"]
    with open(a.tests) as fh:
        tdoc = json.load(fh)
    group, test, dropped, ginfo = grouping(fr)
    if {i["image_id"] for i in tdoc["items"]} - test:
        raise SystemExit("the frozen tests hold frames this grouping does not call test: the "
                         "labels or the reservation changed since they were cut")
    why_out = collections.Counter()
    for why in dropped.values():
        why_out[why] += 1
    why_out["test_frame"] = len(test)
    usable = {k: f for k, f in fr.items() if k not in test and k not in dropped}
    known = {k: resolve(f) for k, f in usable.items()}
    by_group = collections.defaultdict(list)
    for k in usable:
        by_group[group[k]].append(k)

    def cats_in(g):
        return sum(len(known[k]["cats"]) for k in by_group[g] if not known[k]["bad"])
    # val: the groups catdet_v1 validated on, then whole groups holding no
    # catdet_v1 TRAINING frame, until val holds val_frac of the cats. So val
    # stays unseen by a run that starts from catdet_v1's weights.
    val_groups = {g for g, lst in by_group.items() if any(usable[k].get("v1") == "val" for k in lst)}
    total_cats = sum(cats_in(g) for g in by_group)
    n_val = sum(cats_in(g) for g in val_groups)
    cands = sorted((g for g, lst in by_group.items() if g not in val_groups
                    and not any(usable[k].get("v1") == "train" for k in lst)),
                   key=lambda g: C.hkey(a.seed, g))
    for g in cands:
        if n_val >= a.val_frac * total_cats:
            break
        val_groups.add(g)
        n_val += cats_in(g)

    views, stats, doubt_why = [], collections.Counter(), collections.Counter()
    for k in sorted(usable):
        f, kn = usable[k], known[k]
        if kn["bad"]:
            why_out[kn["bad"]] += 1
            continue
        doubt_why.update(kn["why"])
        got = plan_frame(f, kn, frame_rng(k))
        if not got:
            why_out["nothing_cuttable" if (kn["cats"] or kn["dogs"] or kn["nots"])
                    else "nothing_judged"] += 1
            continue
        split = "val" if group[k] in val_groups else "train"
        for v in got:
            tile = [int(round(x)) for x in v["tile"]]
            name = "%s_f" % k if v["kind"] == "full" else "%s_t%d_%d_%d" % (k, tile[0], tile[1],
                                                                            tile[2] - tile[0])
            labels = [[round(x, 2) for x in b] + [cls] for b, cls in v["labels"]]
            has = "cat" if any(l[4] == 0 for l in labels) else "dog" if labels else "bg"
            views.append({"name": name, "image_id": k, "split": split, "kind": v["kind"],
                          "why": v["why"], "tile": tile, "labels": labels, "has": has,
                          "group": group[k], "src": f["src"], "w": f["w"], "h": f["h"],
                          "pano": bool(f["pano"]), "v1": f.get("v1")})
            stats["%s/%s/%s" % (split, v["kind"], has)] += 1
    val_v1_train = sum(1 for k in usable if group[k] in val_groups and usable[k].get("v1") == "train")
    out = {"name": a.name, "tests": tdoc["name"], "seed": a.seed, "names": list(NAMES),
           "params": {"TILE": TILE, "SHRINK": SHRINK, "DOUBT_P": DOUBT_P, "DOUBT_CONF2": DOUBT_CONF2,
                      "CAT_DOUBT_CONF": CAT_DOUBT_CONF, "COCO_CONF": COCO_CONF,
                      "KEEP_VISIBLE": KEEP_VISIBLE, "DROP_VISIBLE": DROP_VISIBLE,
                      "FULL_LONG": FULL_LONG, "val_frac": a.val_frac},
           "facts": doc["params"], "grouping": ginfo,
           "frames_in": len(fr), "frames_usable": len(usable),
           "frames_with_a_view": len({v["image_id"] for v in views}),
           "left_out": dict(why_out), "doubt_boxes_by_reason": dict(doubt_why),
           "views_by": dict(sorted(stats.items())),
           "val": {"groups": len(val_groups), "cats": n_val, "cats_all": total_cats,
                   "frames_that_were_catdet_v1_training": val_v1_train},
           "views": views}
    path = os.path.join(a.stage, "plan.json")
    with open(path + ".tmp", "w") as fh:
        json.dump(out, fh)
    os.replace(path + ".tmp", path)
    print(json.dumps({k: v for k, v in out.items() if k != "views"}, indent=1))
    return 0


# ── cut: write the views ────────────────────────────────────────────────────

def _labels_of(r):
    return [(l[:4], int(l[4])) for l in r["labels"]]


def _cut_frame(job):
    out, rows = job
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None

    def paths(r):
        return (os.path.join(out, "images", r["split"], r["name"] + ".jpg"),
                os.path.join(out, "labels", r["split"], r["name"] + ".txt"))

    def label(r):
        with open(paths(r)[1], "w") as fh:
            fh.write(yolo_lines(_labels_of(r), r["tile"]))

    # a name is the file and the cut, so a picture already there is the same
    # picture: a second run only cuts what is missing
    if all(os.path.exists(paths(r)[0]) for r in rows):
        for r in rows:
            label(r)
        return [(r["name"], None) for r in rows]
    try:
        raw = frame_moves.read_bytes(rows[0]["src"])
        import io
        im = Image.open(io.BytesIO(raw))
        im.load()
    except Exception as e:  # noqa: BLE001 -- counted, not lost
        return [(r["name"], "unreadable: %s" % type(e).__name__) for r in rows]
    if im.size != (rows[0]["w"], rows[0]["h"]):
        return [(r["name"], "size_changed") for r in rows]
    if im.mode != "RGB":
        im = im.convert("RGB")
    done = []
    for r in rows:
        x1, y1, x2, y2 = r["tile"]
        di = paths(r)[0]
        label(r)
        if not os.path.exists(di):
            if r["kind"] == "full":
                w, h = im.size
                s = min(1.0, FULL_LONG / float(max(w, h)))
                view = im if s >= 1.0 else im.resize(
                    (max(1, int(round(w * s))), max(1, int(round(h * s)))), Image.LANCZOS)
            else:
                view = im.crop((x1, y1, x2, y2))
            view.save(di + ".part", "JPEG", quality=93)
            os.replace(di + ".part", di)
        done.append((r["name"], None))
    return done


def cut(a):
    import multiprocessing as mp
    with open(os.path.join(a.stage, "plan.json")) as fh:
        pl = json.load(fh)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    by_frame = collections.defaultdict(list)
    for v in pl["views"]:
        by_frame[v["image_id"]].append(v)
    jobs = [(a.out, rows) for _, rows in sorted(by_frame.items())]
    bad, n = {}, 0
    with mp.Pool(a.workers) as pool:
        for res in pool.imap_unordered(_cut_frame, jobs, chunksize=8):
            for name, err in res:
                n += 1
                if err:
                    bad[name] = err
            if n % 2000 < len(res):
                print("PROGRESS %d/%d views" % (n, len(pl["views"])), flush=True)
    views = [v for v in pl["views"] if v["name"] not in bad]
    want = {(v["split"], v["name"]) for v in views}
    stale = 0
    for kind, ext in (("images", ".jpg"), ("labels", ".txt")):
        for split in ("train", "val"):
            d = os.path.join(a.out, kind, split)
            for fn in os.listdir(d):
                if not fn.endswith(ext) or (split, fn[:-len(ext)]) not in want:
                    os.remove(os.path.join(d, fn))
                    stale += kind == "images"
    for fn in os.listdir(os.path.join(a.out, "labels")):
        if fn.endswith(".cache"):
            os.remove(os.path.join(a.out, "labels", fn))
    print("%d views written, %d failed %s, %d stale removed" % (
        len(views), len(bad), dict(collections.Counter(bad.values())), stale), flush=True)
    lists = write_lists(a.out, views, a.bg_frac, a.bg_per_group, a.seed)
    with open(os.path.join(a.out, "views.jsonl"), "w") as fh:
        for v in views:
            fh.write(json.dumps({k: v[k] for k in v if k != "src"}) + "\n")
    man = {k: v for k, v in pl.items() if k != "views"}
    man.update({"written": len(views), "failed": dict(collections.Counter(bad.values())),
                "lists": lists, "created": C.now_iso()})
    with open(os.path.join(a.out, "tiles_manifest.json"), "w") as fh:
        json.dump(man, fh, indent=1)
    return 0


def write_lists(out, views, bg_frac, bg_per_group, seed):
    """The lists a run trains on. Every list is a subset of the same files,
    so runs differ by a text file and nothing else."""
    tr = [v for v in views if v["split"] == "train"]
    va = [v for v in views if v["split"] == "val"]

    def capped(sub):
        """Labelled views, and background views up to bg_frac of the list."""
        lab = [v for v in sub if v["has"] != "bg"]
        bgs = sorted((v for v in sub if v["has"] == "bg"), key=lambda v: C.hkey(seed, v["name"]))
        want = int(round(bg_frac / (1.0 - bg_frac) * len(lab)))
        took, per = [], collections.Counter()
        for v in bgs:
            if len(took) >= want:
                break
            if per[v["group"]] < bg_per_group:
                per[v["group"]] += 1
                took.append(v)
        return lab + took
    lists = {"train": tr,
             "train_tiles": [v for v in tr if v["kind"] == "tile"],
             "train_full": [v for v in tr if v["kind"] == "full"],
             "train_bgcap": capped(tr),
             "val": va}
    names = "names:\n" + "".join("  %d: %s\n" % (i, n) for i, n in enumerate(NAMES))
    summary = {}
    for name, rows in lists.items():
        with open(os.path.join(out, name + ".txt"), "w") as fh:
            for v in sorted(rows, key=lambda v: v["name"]):
                fh.write("./images/%s/%s.jpg\n" % (v["split"], v["name"]))
        by = collections.Counter(v["has"] for v in rows)
        summary[name] = {"views": len(rows), "cat": by["cat"], "dog_only": by["dog"], "background": by["bg"]}
        print("%-12s %6d views: %d with a cat, %d with dogs only, %d background" % (
            name, len(rows), by["cat"], by["dog"], by["bg"]), flush=True)
        if name != "val":
            yml = "dataset.yaml" if name == "train" else "dataset_%s.yaml" % name
            with open(os.path.join(out, yml), "w") as fh:
                fh.write("train: %s.txt\nval: val.txt\n\n%s" % (name, names))
    return summary


def pack_tests(a):
    """The test frames as a directory a scorer can be handed: tests.json and
    images/<image_id>.jpg, the files as they are on disk (no re-encode)."""
    fr = load_facts(a.stage)["frames"]
    with open(a.tests) as fh:
        tdoc = json.load(fh)
    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    want = set()
    for it in tdoc["items"]:
        dst = os.path.join(a.out, "images", it["image_id"] + ".jpg")
        want.add(it["image_id"] + ".jpg")
        if not os.path.exists(dst):
            with open(dst + ".part", "wb") as fh:
                fh.write(frame_moves.read_bytes(fr[it["image_id"]]["src"]))
            os.replace(dst + ".part", dst)
    for fn in os.listdir(os.path.join(a.out, "images")):
        if fn not in want:
            os.remove(os.path.join(a.out, "images", fn))
    with open(os.path.join(a.out, "tests.json"), "w") as fh:
        json.dump(tdoc, fh)
    print("%d test frames -> %s" % (len(want), a.out))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("facts")
    f.add_argument("--stage", required=True)
    f.add_argument("--gen1", help="the dog project's gen-1 detector store (default: its detect_root.txt.gen1)")
    f.add_argument("--gen2", help="its gen-2 detector store (default: its detect_root.txt)")
    f.add_argument("--gate", help="its gate shards over the gen-2 store (default: its data/gate)")
    f.add_argument("--memory", default="8GB")
    f.add_argument("--workers", type=int, default=8, help="threads hashing frames")
    t = sub.add_parser("tests")
    t.add_argument("--stage", required=True)
    t.add_argument("--out", default=str(TESTS))
    t.add_argument("--force", action="store_true")
    p = sub.add_parser("plan")
    p.add_argument("--stage", required=True)
    p.add_argument("--tests", default=str(TESTS))
    p.add_argument("--name", default="catdet_tiles_v2")
    p.add_argument("--val-frac", type=float, default=0.15, help="share of the cats val should hold")
    p.add_argument("--seed", type=int, default=SEED)
    c = sub.add_parser("cut")
    c.add_argument("--stage", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--workers", type=int, default=6)
    c.add_argument("--bg-frac", type=float, default=0.25, help="background share of train_bgcap")
    c.add_argument("--bg-per-group", type=int, default=3)
    c.add_argument("--seed", type=int, default=SEED)
    k = sub.add_parser("pack-tests")
    k.add_argument("--stage", required=True)
    k.add_argument("--tests", default=str(TESTS))
    k.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"facts": facts, "tests": tests, "plan": plan, "cut": cut, "pack-tests": pack_tests}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
