#!/usr/bin/env python3
"""Pin the cat-gate CV pre-registration: models/runs/catgate_cv_v1/preregistration.json.

    python tools/catgate/cv/preregister.py              # write it ONCE (mode 444)
    python tools/catgate/cv/preregister.py --verify     # compare the pinned sha256 with the files now
    python tools/catgate/cv/preregister.py --supersede "reason"   # a visible re-pin (keeps the old file)

It records the date, the folds.json sha256 and the sha256 of every ANALYSIS
file (README.md with the endpoints and the decision rule, summarize_cv.py,
cv_common.py, score_catgate.py) and PIPELINE file (make_folds, check_cv_folds,
run_cv, dino_ft, cut_pad050, predict_catgate, cut_crops, train_catgate).
summarize_cv.py refuses when an analysis file changed (unless told to record
a DEVIATION); run_cv.py refuses a real run when any pinned file changed.

Writing refuses unless README.md pre-registers this folds.json, check_cv_folds
passes, and no real CV fold has finished yet (no <arm>/fold*/done.json under
models/runs/catgate_cv_v1). A re-pin (--supersede) keeps the old file as
preregistration.superseded-<n>.json and lists it, with the reason, in the new
file's history.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv_common as V  # noqa: E402

C = V.C


def finished_folds():
    return sorted(str(p.relative_to(V.OUT)) for p in V.OUT.glob("*/fold*/done.json")) + \
        sorted(str(p.relative_to(V.OUT)) for p in V.OUT.glob("*/final/done.json"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--supersede", default=None, metavar="REASON")
    a = ap.parse_args(argv)
    if a.verify:
        doc, sha = V.read_prereg()
        if doc is None:
            print("no %s" % V.PREREG)
            return 1
        _, fsha = V.read_folds()
        mm = V.prereg_mismatch("analysis") + V.prereg_mismatch("pipeline")
        print("preregistration.json sha256 %s, written %s; folds %s (%s)" % (
            sha, doc["created_at"], doc["folds_sha256"][:16], "== folds.json" if doc["folds_sha256"] == fsha
            else "!= folds.json %s" % fsha[:16]))
        for f, old, new in mm:
            print("CHANGED %s: pinned %s, now %s" % (f, old[:16], new[:16]))
        print("all %d pinned files unchanged" % (len(doc["analysis"]) + len(doc["pipeline"])) if not mm else
              "%d pinned files changed" % len(mm))
        return 1 if mm or doc["folds_sha256"] != fsha else 0
    _, fsha = V.read_folds()
    if V.readme_folds_sha() != fsha:
        print("REFUSED: README.md does not pre-register folds.json sha256 %s" % fsha)
        return 2
    done = finished_folds()
    if done:
        print("REFUSED: real CV folds already finished (%s): a pre-registration after results is not one" % done[:3])
        return 2
    import check_cv_folds as Q
    if Q.main([]):
        print("REFUSED: check_cv_folds.py fails")
        return 2
    history = []
    old, osha = V.read_prereg()
    if old is not None:
        if not a.supersede:
            print("REFUSED: %s exists (sha256 %s); --supersede REASON re-pins visibly" % (V.PREREG, osha))
            return 2
        n = len(old.get("history", [])) + 1
        keep = V.PREREG.with_name("preregistration.superseded-%d.json" % n)
        os.replace(V.PREREG, keep)
        history = old.get("history", []) + [{"file": keep.name, "sha256": osha, "created_at": old["created_at"],
                                             "superseded_at": C.now_iso(), "reason": a.supersede}]
    doc = {"kind": "catgate_cv_preregistration", "name": V.NAME, "created_at": C.now_iso(),
           "folds_sha256": fsha,
           "analysis": V.prereg_hashes(V.PREREG_ANALYSIS), "pipeline": V.prereg_hashes(V.PREREG_PIPELINE),
           "endpoints_and_rule": "tools/catgate/cv/README.md, section PRE-REGISTERED ENDPOINTS AND DECISION RULE "
                                 "(its sha256 is in 'analysis')",
           "history": history}
    tmp = V.PREREG.with_name(V.PREREG.name + ".tmp-%d" % os.getpid())
    with open(tmp, "w") as fh:
        json.dump(doc, fh, indent=1, sort_keys=True)
    os.chmod(tmp, 0o444)
    os.replace(tmp, V.PREREG)
    _, sha = V.read_prereg()
    print("wrote %s (sha256 %s)" % (V.PREREG, sha))
    for k in ("analysis", "pipeline"):
        for f, h in doc[k].items():
            print("  %-8s %s %s" % (k, h, f))
    return 0


if __name__ == "__main__":
    sys.exit(main())
