#!/usr/bin/env python3
"""p(cat) for detector boxes with the fine-tuned DINOv3 cat gate, the
production path (catgate_vit), parity-checked before anything is judged.

    <dino python> tools/catgate/predict_catgate_vit.py MODEL_DIR JOBS.json OUT.jsonl
        [--device cuda] [--workers 8]

Runs under `dino_python` of data/gate/catgate_cv_local.json (torch +
transformers + the locally cached DINOv3 weights). Unset LD_LIBRARY_PATH
first if the shell exports another env's cuDNN (torch cu130 then fails with
CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED).

MODEL_DIR: config.json + trainable.pt + parity.json (dino_ft.py --save-model).
Before scoring, parity.json's crops are re-cut from their frames and must
reproduce the fit-time p (catgate_vit.parity_check); the run refuses
otherwise.

Each crop is re-cut IN MEMORY from its source frame the way gate_store does
(PIL decode, no EXIF transpose, gate framing, MIN_SIDE 8), then put through
the JPEG q95 round trip the training crops went through, letterboxed and
scored in batches of exactly the validated eval batch.

JOBS.json: {"frames": [[src_jpg, [[cand_id, x1, y1, x2, y2, ...], ...]], ...]}
(the predict_catgate.py format; fields after the box are ignored).
OUT.jsonl: one {"model": {...}} line, then one {"cand_id", "p", "crop_wh", "error"}
line per box (p None with error "below_min_side" or "frame: ...").
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import catgate_vit as V  # noqa: E402


def cut_job(job):
    """One frame -> [(cand_id, uint8 array or None, (w, h) of the crop or None, error)]: catgate_vit's
    decode, gate rectangle and prep, crop by crop."""
    src, items, res = job
    try:
        im = V.open_frame(src)
    except Exception as exc:  # noqa: BLE001
        return [(it[0], None, None, "frame: %s" % str(exc)[:80]) for it in items]
    w, h = im.size
    out = []
    for it in items:
        r = V.rect_gate(it[1:5], w, h)
        if r is None:
            out.append((it[0], None, None, "below_min_side"))
            continue
        cr = im.crop(r)
        cr.load()
        out.append((it[0], V.prep_crop(cr, res), [r[2] - r[0], r[3] - r[1]], None))
        cr.close()
    im.close()
    return out


def main(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("jobs")
    ap.add_argument("out")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    t0 = time.time()
    bad = V.unreadable_parity_frames(a.model_dir)
    if bad:
        raise SystemExit("REFUSED: " + bad)
    net, cfg, dev = V.load(a.model_dir, a.device)
    fwd = V.Forward(net, cfg, dev)
    dmax, npar = V.parity_check(fwd, a.model_dir)
    print("parity: %d crops re-cut from their frames, max |dp| %.2e" % (npar, dmax), flush=True)
    frames = json.load(open(a.jobs))["frames"]
    n_items = sum(len(its) for _, its in frames)
    p, err, wh = {}, {}, {}
    pend = []

    def flush():
        out = fwd([x for _, x in pend]).cpu().numpy()
        for (c, _), v in zip(pend, out):
            p[c] = float(v)
        pend.clear()
    done = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for res in ex.map(cut_job, [(src, its, fwd.res) for src, its in frames], chunksize=2):
            for c, arr, cwh, e in res:
                done += 1
                wh[c] = cwh
                if arr is None:
                    err[c] = e
                    continue
                pend.append((c, arr))
                if len(pend) == fwd.batch:
                    flush()
            if done and done % 2000 < len(res):
                print("predict: %d/%d crops" % (done, n_items), flush=True)
    if pend:
        flush()
    tmp = a.out + ".tmp"
    with open(tmp, "w") as fh:
        fh.write(json.dumps({"model": {"model_dir": os.path.abspath(a.model_dir), "kind": cfg["kind"],
                                       "framing": cfg["framing"], "res": cfg["res"], "eval_batch": fwd.batch,
                                       "state_sha256": cfg["state_sha256"], "chosen_epoch": cfg.get("chosen_epoch"),
                                       "parity_max_dp": dmax, "parity_n": npar}}) + "\n")
        for _, its in frames:
            for it in its:
                fh.write(json.dumps({"cand_id": it[0], "p": p.get(it[0]), "crop_wh": wh.get(it[0]),
                                     "error": err.get(it[0])}) + "\n")
    os.replace(tmp, a.out)
    print("predict: %d crops, %d scored, %d errors, %.0fs -> %s" % (n_items, len(p), len(err), time.time() - t0,
                                                                     a.out), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
