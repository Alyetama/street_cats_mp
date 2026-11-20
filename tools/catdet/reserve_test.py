#!/usr/bin/env python3
"""Reserve the cat detector's TEST set: whole uploaders, chosen before any split.

    python tools/catdet/reserve_test.py            # writes data/detect/catdet_test_v1.json
    python tools/catdet/reserve_test.py --dry-run  # prints the draw, writes nothing

The rule (user decision, 2026-11-18):
  * the unit is the uploader (ga_meta creator_id), never a frame or sequence;
  * about TEST_FRAC (12%) of the usable cats -- cats on eligible frames
    (catdet_common.eligible_frames: fully reviewed, no unsure, no disagreement,
    duplicates merged, decoded size within 1%, long side >= 1280);
  * only "modest" uploaders can be drawn: 1..TEST_CREATOR_MAX_CATS cats. The
    top uploader holds ~24% of the usable cats, and a test set made of a few big
    uploaders would measure those uploaders, not the detector;
  * creators are taken in sha256(TEST_SEED:creator) order until the reserved
    cats reach the target;
  * the file is written ONCE (open mode 'x'); a second run refuses. The build
    reads it, never rewrites it, and stores its sha256 in build_report.json.

Twin/duplicate closure (a near-duplicate or capture-twin group touching a
test creator goes entirely to test) needs the 1280 copies and happens in
build_catdet.py; this file only fixes the creators.
"""
import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import catdet_common as C  # noqa: E402


def draw(frames):
    cats = Counter()
    nframes = Counter()
    for f in frames.values():
        cats[f["creator"]] += f["n_cats"]
        nframes[f["creator"]] += 1
    usable = sum(cats.values())
    target = int(round(C.TEST_FRAC * usable))
    pool = sorted((c for c, n in cats.items() if 1 <= n <= C.TEST_CREATOR_MAX_CATS),
                  key=lambda c: (C.hkey(C.TEST_SEED, c), c))
    chosen, got = [], 0
    for c in pool:
        if got >= target:
            break
        chosen.append(c)
        got += cats[c]
    return {
        "usable_cats": usable, "target_cats": target,
        "creators_with_cats": sum(1 for n in cats.values() if n),
        "eligible_creator_pool": len(pool),
        "largest_creator_cats": max(cats.values()) if cats else 0,
        "creators": sorted(chosen),
        "creator_cats": {c: cats[c] for c in sorted(chosen)},
        "creator_frames": {c: nframes[c] for c in sorted(chosen)},
        "reserved_cats": got,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if C.RESERVATION.exists() and not a.dry_run:
        print("REFUSED: %s exists; the test reservation is written once." % C.RESERVATION)
        return 2
    frames, rep = C.eligible_frames()
    d = draw(frames)
    test_frames = sorted(i for i, f in frames.items() if f["creator"] in set(d["creators"]))
    doc = {
        "kind": "catdet_test_reservation", "version": 1,
        "created_at": C.now_iso(),
        "rule": ("whole uploaders (ga_meta creator_id) with 1..%d usable cats, drawn in "
                 "sha256(seed:creator) order until reserved cats >= round(%.2f * usable cats); "
                 "twin/duplicate groups touching a test creator are added to test at build time"
                 % (C.TEST_CREATOR_MAX_CATS, C.TEST_FRAC)),
        "seed": C.TEST_SEED, "test_frac": C.TEST_FRAC,
        "creator_max_cats": C.TEST_CREATOR_MAX_CATS,
        "eligibility": rep,
        **d,
        "n_creators": len(d["creators"]),
        "frames": [str(i) for i in test_frames],
        "n_frames": len(test_frames),
        "n_cat_frames": sum(1 for i in test_frames if frames[i]["n_cats"]),
        "sequences": sorted({frames[i]["seq"] for i in test_frames}),
        "inputs": {
            "labels_sqlite": str(C.LABELS_DB.relative_to(C.REPO)),
            "det_gate_pool": str(C.DET_POOL.relative_to(C.REPO)),
            "det_gate_pool_sha256": C.sha256_file(C.DET_POOL),
            "ga_meta": str(C.GA_META.relative_to(C.REPO)),
            "ga_meta_size": os.path.getsize(C.GA_META),
        },
        "script": "tools/catdet/reserve_test.py",
    }
    print(json.dumps({k: v for k, v in doc.items()
                      if k not in ("frames", "sequences", "creators", "creator_cats",
                                   "creator_frames")}, indent=1))
    if a.dry_run:
        return 0
    C.RESERVATION.parent.mkdir(parents=True, exist_ok=True)
    with open(C.RESERVATION, "x") as fh:      # never overwrite
        json.dump(doc, fh, indent=1, sort_keys=True)
    os.chmod(C.RESERVATION, 0o444)
    print("wrote %s (sha256 %s)" % (C.RESERVATION, C.sha256_file(C.RESERVATION)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
