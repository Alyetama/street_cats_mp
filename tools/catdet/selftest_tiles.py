#!/usr/bin/env python3
"""Checks of build_catdet_tiles.py's rules on made-up frames (no data read).

    python tools/catdet/selftest_tiles.py

Each check is a case the build must get right for a view to be trustworthy:
what becomes a label, what stays background on purpose, and what keeps a
view from being cut at all.
"""
import random
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_catdet_tiles as B  # noqa: E402

W, H = 4000, 3000
N = [0, 0]


def check(name, ok):
    N[0] += 1
    N[1] += bool(ok)
    print("%s %s" % ("PASS" if ok else "FAIL", name))


def row(i, label, box, corrected=False, at="2026-11-01"):
    return ["c%d" % i, i, label, list(box), corrected, at]


def frame(rows, **kw):
    f = {"w": W, "h": H, "rows": rows, "unrev": [], "dog2": [], "cat1": [], "coco": []}
    f.update(kw)
    return f


CAT, DOG, ROCK = (1000, 1000, 1100, 1080), (2500, 1500, 2700, 1650), (300, 2500, 400, 2600)

k = B.resolve(frame([row(0, "cat", CAT), row(1, "dog", DOG), row(2, "not_animal", ROCK)]))
check("cat, dog and a non-animal are sorted apart", len(k["cats"]) == 1 and len(k["dogs"]) == 1
      and k["nots"] == [(tuple(float(v) for v in ROCK), "not_animal")] and not k["doubts"] and not k["bad"])
views = B.plan_frame(frame([]) | {"w": W, "h": H}, k, random.Random(0))
kinds = [v["kind"] for v in views]
check("a frame with no doubt gives its whole-frame view and a tile per judged box",
      kinds.count("full") == 1 and kinds.count("tile") == 3)
full = next(v for v in views if v["kind"] == "full")
check("the whole-frame view labels the cat as class 0 and the dog as class 1",
      sorted(c for _, c in full["labels"]) == [0, 1])
lines = B.yolo_lines(full["labels"], full["tile"]).split("\n")
check("label lines are normalised to the view", lines[0].startswith("0 0.262500 0.346667"))
t_not = next(v for v in views if v["why"] == "not")
check("the tile round a non-animal is an empty view", t_not["labels"] == [])

k = B.resolve(frame([row(0, "cat", CAT), row(1, "unsure", DOG)]))
check("an unsure box is a doubt, not background", len(k["doubts"]) == 1 and k["why"]["unsure"] == 1)
views = B.plan_frame({"w": W, "h": H}, k, random.Random(0))
check("a frame with a doubt gives no whole-frame view", all(v["kind"] != "full" for v in views))
check("... but still a tile round its cat, clear of the doubt",
      len(views) == 1 and all(B.inter(d, views[0]["tile"]) == 0 for d in k["doubts"]))

k = B.resolve(frame([row(0, "cat", CAT), row(1, "dog", (1005, 1002, 1098, 1079))]))
check("people who disagree about one box make it a doubt", not k["cats"] and not k["dogs"] and len(k["doubts"]) == 2)

k = B.resolve(frame([row(0, "cat", CAT)], unrev=[[5, [1900, 900, 2000, 1000]]]))
check("an unreviewed proposal is a doubt", k["why"]["unreviewed_proposal"] == 1)
k = B.resolve(frame([row(0, "cat", CAT)], unrev=[[5, [1002, 1001, 1099, 1081]]]))
check("... unless a judged box already covers it", not k["doubts"])
k = B.resolve(frame([row(0, "cat", CAT)], unlocated=True))
check("a frame whose unreviewed proposal cannot be placed is not used", k["bad"] == "unreviewed_box_not_found")

far = [2000, 2000, 2080, 2060]
k = B.resolve(frame([row(0, "dog", DOG)], cat1=[[0, 0.06, far]]))
check("a catdet_v1 box nobody judged is a doubt, however unsure", k["why"]["catdet_v1"] == 1)
k = B.resolve(frame([row(0, "dog", DOG)], cat1=[[0, 0.9, list(DOG)]]))
check("a catdet_v1 box on a judged dog is not", not k["doubts"])
k = B.resolve(frame([row(0, "cat", CAT)], dog2=[[0, 0.6, far, 0.1], [1, 0.6, [3000, 200, 3100, 300], 0.5],
                                                 [2, 0.3, [3500, 200, 3600, 300], None], [3, 0.1, [100, 100, 200, 200], None]]))
check("an unjudged gen-2 dog box is a doubt at gate p >= 0.2, or unscored at conf >= 0.25",
      k["why"]["dog_detector_gen2"] == 2)
k = B.resolve(frame([row(0, "dog", DOG)], coco=[[0.4, far], [0.7, [600, 600, 700, 700]]]))
check("a COCO-screen cat box is a doubt from 0.5", k["why"]["coco_screen"] == 1)
k = B.resolve(frame([row(0, "cat", (3990, 100, 4100, 200))]))
check("a box outside the frame drops the frame", k["bad"] == "box_outside")

big = (500, 500, 2400, 2200)
check("a box bigger than a tile gets no tile", B.place(big, W, H, [(big, 0)], [], random.Random(0)) is None)
near = (1500, 1000, 1600, 1080)        # inside the tile centred on the cat
got = B.place(CAT, W, H, [(CAT, 0), (near, 1)], [], random.Random(0))
check("a tile labels every labelled box it holds", got is not None and sorted(c for _, c in got[1]) == [0, 1])
half = (1640 - 40, 1000, 1640 + 40, 1080)        # straddles the centred tile's right edge
got = B.place(CAT, W, H, [(CAT, 0), (half, 1)], [], random.Random(0))
check("a tile never cuts a labelled box in two", got is not None and all(
    B.visible(half, got[0]) >= B.KEEP_VISIBLE or B.visible(half, got[0]) <= B.DROP_VISIBLE for _ in [0]))
wall = [(x, 0, x + 50, H) for x in (400, 1700)]     # doubts either side, 1,250 px apart
got = B.place(CAT, W, H, [(CAT, 0)], wall, random.Random(0), size=1280)
check("a 1280 tile that cannot avoid the doubts is refused", got is None)
got = B.place(CAT, W, H, [(CAT, 0)], wall, random.Random(0), size=960)
check("... and a smaller one fits between them", got is not None and all(B.inter(d, got[0]) == 0 for d in wall))
k = {"cats": [], "dogs": [], "nots": [((10.0, 10.0, 60.0, 60.0), "not_animal")], "doubts": []}
views = B.plan_frame({"w": 1000, "h": 800}, k, random.Random(0))
check("a frame no bigger than a tile is only ever a whole-frame view", [v["kind"] for v in views] == ["full"])
check("same_thing: a small box deep inside a big one is another object",
      not B.same_thing((0, 0, 1000, 1000), (400, 400, 450, 450)) and B.same_thing((0, 0, 100, 100), (5, 5, 100, 100)))
print("%d of %d" % (N[1], N[0]))
sys.exit(0 if N[0] == N[1] else 1)
