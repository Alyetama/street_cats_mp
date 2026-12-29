"""Score cat-detector weights on the frozen cat tests, at the resolutions a
sweep could run at.

    python score_cat.py score --weights W.pt --tests DIR --out report.json \
        [--modes full1280,full1920,full2560,tiles1280] [--cat-class 0]
    python score_cat.py compare A.json B.json [--mode full1280]

The dog project's score.py (tools/detect/docker there) for a model that may
have two classes. --tests is the directory `build_catdet_tiles.py pack-tests`
writes: tests.json and images/<image_id>.jpg. Needs ultralytics, torch and
cv2, nothing else.

MODES. fullN runs the whole frame with its long side at N (catdet_v1's sweep
ran at 1280). tilesN cuts the frame into N-pixel squares at the file's own
resolution (20% overlap), adds the full1280 pass, and merges. Every mode ends
with one NMS over all classes at IoU 0.7, so a cat box and a dog box on one
animal do not both stand: the surer one wins. Only boxes of the cat class are
then counted.

WHAT IS MEASURED, per test set, at confidence 0.05, 0.25 and 0.5:
  cats_found          the share of boxes a person called a cat that the model
                      draws as a cat (IoU >= 0.5; "tolerant" also takes one box
                      inside the other), by size as a 1280 sweep sees it and by
                      panorama or not
  <role>_drawn_as_cat the share of boxes a person called a dog, another animal
                      or not an animal that the model draws as a cat. For dogs
                      this is the dog firing rate (catdet_v1: about a third).
  false_cat_boxes     on frames where nothing is in doubt: cat boxes on no
                      labelled cat, per frame
  dogs_drawn_as_dog   two-class models only, for information
with 95% intervals from resampling uploaders. The set "all" is every test
frame together.

One number to choose by, over all sets together (`operating_point`): the cats
found at the lowest confidence that still draws at most 5% of the dogs as
cats. The target written down before training: 80% or more.

The report keeps every item's raw matches, so `compare` can test two models
on the same frames, paired.
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time

CONF_MIN = 0.05
NMS_IOU = 0.7
MATCH_IOU = 0.5
CONTAIN = 0.8
CONTAIN_IOU = 0.2
OVERLAP = 0.2
THRESHOLDS = (0.05, 0.25, 0.5)
BANDS = ((0, 16), (16, 32), (32, 64), (64, 1e9))
NOT_ROLES = ("dog", "other_animal", "not_animal")
DOG_BUDGET = 0.05


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0.0


def iou(a, b):
    i = inter(a, b)
    u = area(a) + area(b) - i
    return i / u if u > 0 else 0.0


def tolerant(a, b):
    i = inter(a, b)
    if i <= 0:
        return False
    u = area(a) + area(b) - i
    if u > 0 and i / u >= MATCH_IOU:
        return True
    small = min(area(a), area(b))
    return small > 0 and i / small >= CONTAIN and u > 0 and i / u >= CONTAIN_IOU


def tile_origins(size, tile, overlap=OVERLAP):
    """Left edges of tiles covering [0, size): evenly spread, each
    overlapping the next by at least `overlap` of a tile."""
    if size <= tile:
        return [0]
    step = tile * (1.0 - overlap)
    n = int(-(-(size - tile) // step)) + 1
    return [int(round(i * (size - tile) / (n - 1))) for i in range(n)]


def nms(dets, thr=NMS_IOU):
    """dets: [(box, conf, cls)]. One NMS over all classes."""
    import torch
    import torchvision
    if not dets:
        return dets
    keep = torchvision.ops.nms(torch.tensor([d[0] for d in dets], dtype=torch.float32),
                               torch.tensor([d[1] for d in dets], dtype=torch.float32), thr).tolist()
    return [dets[i] for i in keep]


class Runner:
    def __init__(self, weights, device=None, batch=8):
        from ultralytics import YOLO
        from ultralytics.cfg import DEFAULT_CFG_DICT
        self.model = YOLO(weights)
        # half precision: newer ultralytics names it quantize=16 and warns on half
        self.fp16 = {"quantize": 16} if "quantize" in DEFAULT_CFG_DICT else {"half": True}
        self.device = device
        self.batch = batch
        self.names = dict(self.model.names)

    def _predict(self, src, imgsz):
        out = []
        for r in self.model.predict(src, imgsz=imgsz, conf=CONF_MIN, iou=NMS_IOU, max_det=300,
                                    verbose=False, device=self.device, **self.fp16):
            out.append(list(zip(r.boxes.xyxy.cpu().tolist(), r.boxes.conf.cpu().tolist(),
                                [int(c) for c in r.boxes.cls.cpu().tolist()])))
        return out

    def full(self, img, imgsz):
        return nms(self._predict(img, imgsz)[0])

    def tiles(self, img, tile):
        h, w = img.shape[:2]
        dets = list(self._predict(img, 1280)[0])
        crops, offs = [], []
        for y in tile_origins(h, tile):
            for x in tile_origins(w, tile):
                crops.append(img[y:y + tile, x:x + tile])
                offs.append((x, y))
        for i in range(0, len(crops), self.batch):
            for got, (ox, oy) in zip(self._predict(crops[i:i + self.batch], tile), offs[i:i + self.batch]):
                dets += [([b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy], c, k) for b, c, k in got]
        return nms(dets)

    def run(self, img, mode):
        if mode.startswith("full"):
            return self.full(img, int(mode[4:]))
        if mode.startswith("tiles"):
            return self.tiles(img, int(mode[5:]))
        raise SystemExit("unknown mode %r" % (mode,))


def judge(item, dets, cat_class, dog_class):
    """What the predictions did on one test frame: for each labelled box the
    best confidence of a CAT box on it (0 when none), and the confidences of
    cat boxes on no labelled cat."""
    cats = [(b, c) for b, c, k in dets if k == cat_class]
    dogs = [(b, c) for b, c, k in dets if dog_class is not None and k == dog_class]
    targets = []
    for t in item["boxes"]:
        strict = [c for b, c in cats if iou(b, t["box"]) >= MATCH_IOU]
        tol = [c for b, c in cats if tolerant(b, t["box"])]
        as_dog = [c for b, c in dogs if tolerant(b, t["box"])]
        targets.append({"role": t["role"], "px1280": t["px1280"],
                        "hit": max(strict) if strict else 0.0,
                        "hit_tol": max(tol) if tol else 0.0,
                        "as_dog": max(as_dog) if as_dog else 0.0})
    real = [t["box"] for t in item["boxes"] if t["role"] == "cat"]
    false = [c for b, c in cats if not any(tolerant(b, d) for d in real)]
    return {"image_id": item["image_id"], "set": item["set"],
            "group": item.get("group") or item["image_id"], "pano": item["pano"],
            "complete": item["complete"], "targets": targets,
            "false": false if item["complete"] else None}


def _boot(per, n=1000, seed=0):
    """95% interval of sum(num)/sum(den) from resampling uploaders. per:
    [(num, den)], one per uploader, in a fixed order."""
    if len(per) < 2:
        return None
    rng = random.Random(seed)
    k = len(per)
    vals = []
    for _ in range(n):
        sn = sd = 0
        for _i in range(k):
            x = per[int(rng.random() * k)]
            sn += x[0]
            sd += x[1]
        if sd:
            vals.append(sn / sd)
    if not vals:
        return None
    vals.sort()
    return [vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]]


def metric(rows, num, den):
    per = {}
    for r in rows:
        g = per.setdefault(r["group"], [0, 0])
        g[0] += num(r)
        g[1] += den(r)
    n = sum(g[0] for g in per.values())
    d = sum(g[1] for g in per.values())
    return {"value": n / d if d else None, "n": n, "of": d,
            "ci95": _boot([per[k] for k in sorted(per)])}


def _hits(r, t, key="hit", role="cat", f=lambda x: True):
    return sum(1 for x in r["targets"] if x["role"] == role and f(x) and x[key] >= t)


def _count(r, role="cat", f=lambda x: True):
    return sum(1 for x in r["targets"] if x["role"] == role and f(x))


def summarise(rows, two_class):
    out = {}
    op = operating_point(rows)
    for name in sorted({r["set"] for r in rows}) + ["all"]:
        sub = rows if name == "all" else [r for r in rows if r["set"] == name]
        s = {"frames": len(sub)}
        for t in THRESHOLDS:
            d = {}
            if any(_count(r) for r in sub):
                d["cats_found"] = metric(sub, lambda r: _hits(r, t), _count)
                d["cats_found_tolerant"] = metric(sub, lambda r: _hits(r, t, "hit_tol"), _count)
                for lo, hi in BANDS:
                    f = (lambda x, lo=lo, hi=hi: lo <= x["px1280"] < hi)
                    d["cats_found_tolerant_%g-%gpx" % (lo, min(hi, 999))] = metric(
                        sub, lambda r, f=f: _hits(r, t, "hit_tol", f=f), lambda r, f=f: _count(r, f=f))
                for tag, want in (("pano", True), ("flat", False)):
                    ss = [r for r in sub if r["pano"] == want]
                    d["cats_found_tolerant_%s" % tag] = metric(
                        ss, lambda r: _hits(r, t, "hit_tol"), _count)
            for role in NOT_ROLES:
                if any(_count(r, role) for r in sub):
                    d["%s_drawn_as_cat" % role] = metric(
                        sub, lambda r, role=role: _hits(r, t, "hit_tol", role),
                        lambda r, role=role: _count(r, role))
            if two_class and any(_count(r, "dog") for r in sub):
                d["dogs_drawn_as_dog"] = metric(
                    sub, lambda r: _hits(r, t, "as_dog", "dog"), lambda r: _count(r, "dog"))
            comp = [r for r in sub if r["complete"]]
            if comp:
                d["false_cat_boxes_per_frame"] = metric(
                    comp, lambda r: sum(1 for c in r["false"] if c >= t), lambda r: 1)
            if name == "all" and op:
                # the same number under every threshold: it has its own
                d["cats_found_at_5pct_dogs"] = dict(op["cats_found_tolerant"], conf=op["conf"])
            s["conf%.2f" % t] = d
        out[name] = s
    return out


def operating_point(rows, budget=DOG_BUDGET):
    """Over every set: the lowest confidence at which at most `budget` of the
    dog boxes are drawn as cats, and the cats found there."""
    dogs = sorted((x["hit_tol"] for r in rows for x in r["targets"] if x["role"] == "dog"), reverse=True)
    n_cats = sum(_count(r) for r in rows)
    if not dogs or not n_cats:
        return None
    allowed = int(budget * len(dogs))        # this many dogs may be drawn
    # the confidence just above the (allowed+1)-th surest dog hit
    t = max(CONF_MIN, dogs[allowed] + 1e-6) if dogs[allowed] > 0 else CONF_MIN
    return {"dog_budget": budget, "conf": round(t, 4), "dogs": len(dogs),
            "dogs_drawn_as_cat": metric(rows, lambda r: _hits(r, t, "hit_tol", "dog"),
                                        lambda r: _count(r, "dog")),
            "cats_found_tolerant": metric(rows, lambda r: _hits(r, t, "hit_tol"), _count)}


def _sha(path):
    if not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def score(a):
    import cv2
    with open(os.path.join(a.tests, "tests.json")) as f:
        doc = json.load(f)
    items = doc["items"][:a.limit] if a.limit else doc["items"]
    runner = Runner(a.weights, device=a.device, batch=a.batch)
    names = runner.names
    two_class = len(names) > 1
    dog_class = next((k for k, v in names.items() if v == "dog"), None) if two_class else None
    print("[score] classes %s; counting class %d (%s) as cat" % (
        names, a.cat_class, names.get(a.cat_class)), flush=True)
    modes = a.modes.split(",")
    raw = {m: [] for m in modes}
    secs = {m: 0.0 for m in modes}
    missing = 0
    for n, it in enumerate(items):
        img = cv2.imread(os.path.join(a.tests, "images", it["image_id"] + ".jpg"),
                         cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if img is None:
            missing += 1
            continue
        for m in modes:
            t0 = time.time()
            dets = runner.run(img, m)
            secs[m] += time.time() - t0
            raw[m].append(judge(it, dets, a.cat_class, dog_class))
        if (n + 1) % 200 == 0:
            print("[score] %d/%d frames" % (n + 1, len(items)), flush=True)
    if missing:
        print("[score] %d test frames could not be read" % missing, flush=True)
    report = {"tests": doc["name"], "weights": os.path.basename(a.weights),
              "weights_sha256": _sha(a.weights), "frames": len(items), "unreadable": missing,
              "classes": {str(k): v for k, v in names.items()}, "cat_class": a.cat_class,
              "rules": {"conf_min": CONF_MIN, "nms_iou": NMS_IOU, "match_iou": MATCH_IOU,
                        "contain": CONTAIN, "contain_iou": CONTAIN_IOU, "tile_overlap": OVERLAP,
                        "dog_budget": DOG_BUDGET},
              "seconds_per_frame": {m: secs[m] / max(1, len(raw[m])) for m in modes},
              "modes": {m: {"summary": summarise(raw[m], two_class),
                            "operating_point": operating_point(raw[m]), "items": raw[m]}
                        for m in modes}}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".part", "w") as f:
        json.dump(report, f)
    os.replace(a.out + ".part", a.out)
    show(report)
    return 0


def _fmt(m):
    if not m or m["value"] is None:
        return "      -"
    ci = m.get("ci95")
    return "%.3f %s (%d/%d)" % (m["value"], "[%.3f, %.3f]" % tuple(ci) if ci else "", m["n"], m["of"])


def show(report):
    print("%s on %s" % (report["weights"], report["tests"]))
    for mode, body in report["modes"].items():
        print("\n== %s  (%.2f s/frame here)" % (mode, report["seconds_per_frame"][mode]))
        op = body.get("operating_point")
        if op:
            print("  at conf >= %.3f (at most %d%% of dogs drawn as cats): cats found %s" % (
                op["conf"], round(100 * op["dog_budget"]), _fmt(op["cats_found_tolerant"])))
        for name, s in body["summary"].items():
            print("  %s  (%d frames)" % (name, s["frames"]))
            for t in THRESHOLDS:
                for k, m in s["conf%.2f" % t].items():
                    print("    conf>=%.2f  %-34s %s" % (t, k, _fmt(m)))


def compare(a):
    with open(a.a) as f:
        ra = json.load(f)
    with open(a.b) as f:
        rb = json.load(f)
    ma = ra["modes"][a.mode]["items"]
    mb = rb["modes"][a.mode_b or a.mode]["items"]
    ib = {(r["set"], r["image_id"]): r for r in mb}
    pairs = [(r, ib[(r["set"], r["image_id"])]) for r in ma if (r["set"], r["image_id"]) in ib]
    print("A %s [%s]  vs  B %s [%s]: %d shared frames" % (
        ra["weights"], a.mode, rb["weights"], a.mode_b or a.mode, len(pairs)))
    rng = random.Random(0)
    groups = {}
    for x, y in pairs:
        groups.setdefault(x["group"], []).append((x, y))
    keys = sorted(groups)
    for t in THRESHOLDS:
        for label, role in (("cats found (tolerant)", "cat"), ("dogs drawn as cats", "dog"),
                            ("other animals drawn as cats", "other_animal"),
                            ("non-animals drawn as cats", "not_animal")):
            def rate(rows, side):
                n = d = 0
                for pr in rows:
                    for x in pr[side]["targets"]:
                        if x["role"] == role:
                            d += 1
                            n += x["hit_tol"] >= t
                return n, d
            na, d = rate(pairs, 0)
            nb, _ = rate(pairs, 1)
            if not d:
                continue
            only_a = only_b = 0
            for x, y in pairs:
                for u, v in zip(x["targets"], y["targets"]):
                    if u["role"] == role:
                        ha, hb = u["hit_tol"] >= t, v["hit_tol"] >= t
                        only_a += ha and not hb
                        only_b += hb and not ha
            per = {}
            for k in keys:
                xa, dd = rate(groups[k], 0)
                xb, _ = rate(groups[k], 1)
                per[k] = (xb - xa, dd)
            diffs = []
            for _ in range(1000):
                sn = sd = 0
                for k in (rng.choice(keys) for _ in keys):
                    sn += per[k][0]
                    sd += per[k][1]
                if sd:
                    diffs.append(sn / sd)
            diffs.sort()
            print("  conf>=%.2f %-28s A %.3f  B %.3f  B-A %+.3f [%+.3f, %+.3f]  only A %d, only B %d" % (
                t, label, na / d, nb / d, (nb - na) / d, diffs[int(0.025 * len(diffs))],
                diffs[int(0.975 * len(diffs)) - 1], only_a, only_b))
        comp = [(x, y) for x, y in pairs if x["complete"]]
        if comp:
            fa = sum(sum(1 for c in x["false"] if c >= t) for x, _ in comp) / len(comp)
            fb = sum(sum(1 for c in y["false"] if c >= t) for _, y in comp) / len(comp)
            print("  conf>=%.2f %-28s A %.3f  B %.3f" % (t, "false cat boxes per frame", fa, fb))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--weights", required=True)
    s.add_argument("--tests", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--modes", default="full1280,full1920,full2560,tiles1280")
    s.add_argument("--cat-class", type=int, default=0)
    s.add_argument("--device", default=None)
    s.add_argument("--batch", type=int, default=8)
    s.add_argument("--limit", type=int, default=0)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--mode", default="full1280")
    c.add_argument("--mode-b", default=None, help="B's mode when it differs")
    a = ap.parse_args(argv)
    return {"score": score, "compare": compare}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
