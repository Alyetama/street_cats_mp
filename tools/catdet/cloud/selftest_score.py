#!/usr/bin/env python3
"""Checks of score_cat.py's counting on made-up predictions (no model, no GPU).

    python tools/catdet/cloud/selftest_score.py
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_cat as S  # noqa: E402

N = [0, 0]


def check(name, ok):
    N[0] += 1
    N[1] += bool(ok)
    print("%s %s" % ("PASS" if ok else "FAIL", name))


CAT, DOG, ROCK = [100, 100, 200, 180], [500, 500, 700, 650], [900, 100, 950, 150]


def item(i, boxes, complete=True, name="cat_frames"):
    return {"image_id": str(i), "set": name, "group": "c:%d" % (i % 7), "pano": False, "complete": complete,
            "boxes": [{"box": b, "role": r, "px1280": 20.0} for b, r in boxes]}


it = item(1, [(CAT, "cat"), (DOG, "dog"), (ROCK, "not_animal")])
r = S.judge(it, [(CAT, 0.9, 0), (DOG, 0.6, 0), ([1000, 600, 1100, 700], 0.3, 0)], 0, 1)
t = {x["role"]: x for x in r["targets"]}
check("a cat box on the cat is a hit at its confidence", t["cat"]["hit"] == 0.9 and t["cat"]["hit_tol"] == 0.9)
check("a cat box on a dog is counted against the dog", t["dog"]["hit_tol"] == 0.6)
check("... and as a false cat box, with the one on nothing", sorted(r["false"]) == [0.3, 0.6])
check("nothing drawn on the non-animal", t["not_animal"]["hit_tol"] == 0.0)
r = S.judge(it, [(CAT, 0.9, 1), (DOG, 0.8, 1)], 0, 1)
t = {x["role"]: x for x in r["targets"]}
check("a dog-class box on the cat is not a cat found", t["cat"]["hit"] == 0.0 and r["false"] == [])
check("a dog-class box on the dog is the dog drawn as a dog", t["dog"]["as_dog"] == 0.8 and t["dog"]["hit_tol"] == 0.0)
r = S.judge(item(2, [(CAT, "cat")], complete=False), [([600, 600, 700, 700], 0.9, 0)], 0, None)
check("false boxes are not counted where the frame holds doubts", r["false"] is None)
small = [130, 120, 170, 160]                      # inside the cat, IoU 0.2
r = S.judge(item(3, [(CAT, "cat")]), [(small, 0.7, 0)], 0, None)
check("a box inside the cat is a tolerant hit, not a strict one",
      r["targets"][0]["hit"] == 0.0 and r["targets"][0]["hit_tol"] == 0.7)
check("class-agnostic NMS keeps the surer of a cat and a dog box on one animal",
      S.nms([(CAT, 0.4, 0), ([c + 2 for c in CAT], 0.8, 1)]) == [([c + 2 for c in CAT], 0.8, 1)])

# 100 cats, 100 dogs: cat i found at confidence i/100, dog i drawn as a cat at (i-70)/100 or not at all
rows = []
for i in range(100):
    dets = [(CAT, max(0.06, i / 100.0), 0)]
    if i >= 80:
        dets.append((DOG, (i - 70) / 100.0, 0))
    rows.append(S.judge(item(i, [(CAT, "cat"), (DOG, "dog")]), dets, 0, None))
op = S.operating_point(rows)
check("the operating point lets 5 of 100 dogs through",
      op["dogs_drawn_as_cat"]["n"] == 5 and abs(op["conf"] - 0.24) < 1e-3)
check("... and counts the cats found at that confidence", op["cats_found_tolerant"]["n"] == 75)
clean = [S.judge(item(i, [(CAT, "cat"), (DOG, "dog")]), [(CAT, 0.5, 0)], 0, None) for i in range(20)]
op = S.operating_point(clean)
check("a model that never draws a dog works from the lowest confidence",
      op["conf"] == S.CONF_MIN and op["cats_found_tolerant"]["value"] == 1.0)
s = S.summarise(rows, False)
check("the summary has the set and 'all', with the operating-point row",
      set(s) == {"cat_frames", "all"} and s["all"]["conf0.50"]["cats_found_at_5pct_dogs"]["n"] == 75
      and s["all"]["conf0.50"]["cats_found_tolerant"]["n"] == 50
      and s["all"]["conf0.25"]["dog_drawn_as_cat"]["n"] == 5
      and "cats_found_tolerant_16-32px" in s["all"]["conf0.05"])
check("tile origins cover the frame with overlap", S.tile_origins(4000, 1280) == [0, 907, 1813, 2720]
      and S.tile_origins(1000, 1280) == [0])
print("%d of %d" % (N[1], N[0]))
sys.exit(0 if N[0] == N[1] else 1)
