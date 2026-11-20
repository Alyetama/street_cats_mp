#!/usr/bin/env python3
"""The PRE-REGISTERED analysis of the cat-gate CV (tools/catgate/cv/README.md,
pinned by models/runs/catgate_cv_v1/preregistration.json), from the
out-of-fold files only.

    python tools/catgate/cv/summarize_cv.py                  # models/runs/catgate_cv_v1
    python tools/catgate/cv/summarize_cv.py --root DIR       # a smoke root (smoke results only)

Reads <root>/<arm>/fold<k>/{oof.jsonl, threshold.json, done.json} for the
arms yolo (A), dino_gate (B), dino_pad050 (C), siglip (D) and folds.json.
Refuses unless every arm has all 5 folds, from the same folds.json, one code
sha256 / recipe / arm version across its folds, the same held-out and
inner-val crops, labels equal to the catbin_v1 manifest, and (outside --root
smoke) every held-out pool crop exactly once; and unless the analysis files
still have the sha256 preregistration.json pinned (--accept-prereg-mismatch
records the mismatch instead and marks the result as a DEVIATION).

E (ens) per fold: the DINOv3 arm with the higher inner-val BA at its own
inner-val threshold (ties -> dino_gate), rank-averaged with SigLIP -- both as
mid-rank percentiles against that fold's inner-val scores of the same arm --
thresholded on inner val.

Per arm: pooled out-of-fold balanced accuracy at the per-fold inner-val
thresholds (primary), cat recall, not_cat rejection, dog rejection, <=64 px
cat recall, mean per-fold AUC (the AUC that is compared; pooled AUC is
reported but mixes per-fold score scales, and for E it is not comparable),
per-fold BA, and two sensitivities: folds 1-4 pooled and the pool without
the giant component. 95% percentile CIs from a COMPONENT-clustered paired
bootstrap (2,000 draws, numpy default_rng(0); the unit is folds.json's
creator<->group(+near-capture) component, the independence unit of the
folds; thresholds fixed; one draw serves every arm), with paired
differences. A creator-clustered bootstrap (same seed) is reported as a
sensitivity only. Applies the decision rule and writes <root>/summary.json
and <root>/decision.json.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cv_common as V  # noqa: E402

G, C = V.G, V.C
N_BOOT = 2000
BOOT_SEED = 0
UNIT = "component"              # primary bootstrap unit (decides); "creator" = sensitivity
LETTER = {"yolo": "A", "dino_gate": "B", "dino_pad050": "C", "siglip": "D", "ens": "E"}
PAIRS = [("dino_gate", "yolo"), ("dino_pad050", "yolo"), ("ens", "yolo"), ("siglip", "yolo"),
         ("dino_pad050", "dino_gate"), ("ens", "dino_gate"), ("ens", "dino_pad050")]
SENS = ("folds_1_4", "ex_giant")


def load_arm(root, arm, fsha, smoke_ok, ks, man):
    folds = {}
    prov = {}
    for k in ks:
        d = root / arm / ("fold%d" % k)
        dj = d / "done.json"
        if not dj.exists():
            raise SystemExit("REFUSED: %s has no done.json (fold not finished)" % d)
        done = json.load(open(dj))
        if done["folds_sha256"] != fsha:
            raise SystemExit("REFUSED: %s was run on another folds.json" % d)
        if done.get("smoke") and not smoke_ok:
            raise SystemExit("REFUSED: %s is a smoke run (use --root for smoke output)" % d)
        if C.sha256_file(d / "oof.jsonl") != done["oof_sha256"]:
            raise SystemExit("REFUSED: %s/oof.jsonl changed after the run" % d)
        rows = V.read_oof(d / "oof.jsonl")
        for r in rows:
            m = man.get(r["cand_id"])
            if m is None or r["y"] != int(m["class"] == "cat") or r["label"] != m["label"] \
                    or r["creator"] != m["creator"] or r["size_band"] != m["size_band"]:
                raise SystemExit("REFUSED: %s row %s disagrees with the catbin_v1 manifest" % (d, r["cand_id"]))
        thr = json.load(open(d / "threshold.json"))
        iv = [r for r in rows if r["role"] == V.ROLE_IV]
        t, ba, _ = V.choose_threshold([r["y"] for r in iv], [r["p"] for r in iv])
        if t != thr["t"]:
            raise SystemExit("REFUSED: %s threshold.json %s != recomputed %s" % (d, thr["t"], t))
        folds[k] = {"rows": rows, "t": t, "iv_ba": ba, "done": done}
        prov[str(k)] = {"done_sha256": C.sha256_file(dj), "oof_sha256": done["oof_sha256"],
                        "code_sha256": done.get("code_sha256"), "finished_at": done.get("finished_at")}
    for key in ("code_sha256", "recipe", "arm_version", "smoke"):
        vals = {json.dumps(folds[k]["done"].get(key), sort_keys=True) for k in ks}
        if len(vals) > 1:
            raise SystemExit("REFUSED: %s folds differ in %s (%s): rerun the stale folds" % (arm, key, sorted(vals)))
    return folds, prov


def rates_at(y, call, dog, small):
    out = {"n": int(len(y)), "n_cat": int(y.sum()), "n_not_cat": int((1 - y).sum()), "n_dog": int(dog.sum())}
    out["cat_recall"] = float(call[y == 1].mean()) if out["n_cat"] else None
    out["not_cat_rejection"] = float((~call[y == 0]).mean()) if out["n_not_cat"] else None
    out["dog_rejection"] = float((~call[dog]).mean()) if out["n_dog"] else None
    sc = (y == 1) & small
    out["n_cat_le64"] = int(sc.sum())
    out["cat_recall_le64"] = float(call[sc].mean()) if sc.sum() else None
    out["balanced_accuracy"] = (None if out["cat_recall"] is None or out["not_cat_rejection"] is None
                                else (out["cat_recall"] + out["not_cat_rejection"]) / 2)
    return out


def bootstrap(np, SC, unit, n_units, y, dog, small, fold, subsets, CALL, P, names, ks, with_auc):
    """Paired cluster bootstrap over `unit` (row -> unit index). Returns
    ({stat: array of draws (NaN where the subset lacks a class)}, skipped)."""
    feats, fidx = [], {}

    def add(name, mask):
        fidx[name] = len(feats)
        s = np.zeros(n_units)
        np.add.at(s, unit, mask.astype(float))
        feats.append(s)
    for sn, sm in subsets.items():
        add((sn, "n_cat"), sm & (y == 1))
        add((sn, "n_nc"), sm & (y == 0))
        add((sn, "n_dog"), sm & dog)
        add((sn, "n_sm"), sm & (y == 1) & small)
        for arm in names:
            add((sn, arm, "cat_hit"), sm & (y == 1) & CALL[arm])
            add((sn, arm, "nc_rej"), sm & (y == 0) & ~CALL[arm])
            add((sn, arm, "dog_rej"), sm & dog & ~CALL[arm])
            add((sn, arm, "sm_hit"), sm & (y == 1) & small & CALL[arm])
    F = np.stack(feats)                                   # [features, units]
    rng = np.random.default_rng(BOOT_SEED)
    rows_of = [np.flatnonzero(unit == i) for i in range(n_units)] if with_auc else None
    W, picks = [], []
    skipped = 0
    for _ in range(N_BOOT):
        pick = rng.integers(0, n_units, n_units)
        w = np.bincount(pick, minlength=n_units).astype(float)
        nc, nn = w @ F[fidx[("all", "n_cat")]], w @ F[fidx[("all", "n_nc")]]
        if nc == 0 or nn == 0:
            skipped += 1
            continue
        W.append(w)
        if with_auc:
            picks.append(pick)
    W = np.stack(W)
    S = W @ F.T                                           # [draws, features]

    def col(key):
        return S[:, fidx[key]]

    def ratio(a, b):
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)
    draws = {}
    for sn in subsets:
        for arm in names:
            rec = ratio(col((sn, arm, "cat_hit")), col((sn, "n_cat")))
            rej = ratio(col((sn, arm, "nc_rej")), col((sn, "n_nc")))
            draws[(sn, arm, "balanced_accuracy")] = (rec + rej) / 2
            if sn == "all":
                draws[(sn, arm, "cat_recall")] = rec
                draws[(sn, arm, "not_cat_rejection")] = rej
                draws[(sn, arm, "dog_rejection")] = ratio(col((sn, arm, "dog_rej")), col((sn, "n_dog")))
                draws[(sn, arm, "cat_recall_le64")] = ratio(col((sn, arm, "sm_hit")), col((sn, "n_sm")))
    if with_auc:
        pooled = {arm: [] for arm in names}
        mean_pf = {arm: [] for arm in names}
        for pick in picks:
            idx = np.concatenate([rows_of[i] for i in pick])
            yi, fi = y[idx], fold[idx]
            fm = [fi == k for k in ks]
            for arm in names:
                pi = P[arm][idx]
                a = SC.auc(yi, pi)
                pooled[arm].append(np.nan if a is None else a)
                v = [SC.auc(yi[m], pi[m]) for m in fm]
                v = [x for x in v if x is not None]
                mean_pf[arm].append(float(np.mean(v)) if v else np.nan)
        for arm in names:
            draws[("all", arm, "auc_pooled")] = np.array(pooled[arm])
            draws[("all", arm, "auc_mean_per_fold")] = np.array(mean_pf[arm])
    return draws, skipped, int(W.shape[0])


def sub(a, b):
    return None if a is None or b is None else a - b


def ci95(np, v):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return None
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def main(argv=None):
    import numpy as np
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=None)
    ap.add_argument("--accept-prereg-mismatch", action="store_true",
                    help="analyse although pre-registered analysis files changed (recorded as a DEVIATION)")
    a = ap.parse_args(argv)
    root = Path(a.root).resolve() if a.root else V.OUT
    smoke_ok = a.root is not None and root != V.OUT.resolve()
    SC = V.score_module()
    doc, fsha = V.read_folds()

    # ── the pre-registration ────────────────────────────────────────────────
    pr, prsha = V.read_prereg()
    prov = {"preregistration_sha256": prsha, "analysis_now": V.prereg_hashes(V.PREREG_ANALYSIS),
            "pipeline_now": V.prereg_hashes(V.PREREG_PIPELINE), "analysis_mismatch": None,
            "pipeline_mismatch": None, "deviation": False}
    if pr is None:
        if not smoke_ok:
            raise SystemExit("REFUSED: no %s: the analysis was never pre-registered" % V.PREREG)
        print("WARN: no preregistration.json (smoke root)")
    else:
        if pr["folds_sha256"] != fsha and not smoke_ok:
            raise SystemExit("REFUSED: preregistration.json pins folds %s, folds.json is %s" % (pr["folds_sha256"], fsha))
        prov["analysis_mismatch"] = [f for f, _, _ in V.prereg_mismatch("analysis")]
        prov["pipeline_mismatch"] = [f for f, _, _ in V.prereg_mismatch("pipeline")]
        if prov["analysis_mismatch"]:
            msg = "pre-registered analysis files changed: %s" % prov["analysis_mismatch"]
            if not (a.accept_prereg_mismatch or smoke_ok):
                raise SystemExit("REFUSED: %s (--accept-prereg-mismatch records it as a DEVIATION)" % msg)
            prov["deviation"] = not smoke_ok
            print("WARN: " + msg)
        if prov["pipeline_mismatch"]:
            print("WARN: pipeline files changed since the pre-registration: %s (each fold's done.json records the "
                  "code it ran)" % prov["pipeline_mismatch"])

    man = {r["cand_id"]: r for r in V.pool_rows()}
    fold_of = {c: f for c, f, _ in doc["items"]}
    comp_of = {c: k for c, _, k in doc["items"]}
    ks = list(range(V.K_FOLDS))
    if smoke_ok:     # a smoke root may hold fewer folds; every arm must hold the same ones
        ks = [k for k in ks if (root / V.ARMS[0] / ("fold%d" % k) / "done.json").exists()]
        if not ks:
            raise SystemExit("REFUSED: no finished fold under %s" % root)
    arms, arm_prov = {}, {}
    for arm in V.ARMS:
        arms[arm], arm_prov[arm] = load_arm(root, arm, fsha, smoke_ok, ks, man)

    # ── the same crops everywhere ──────────────────────────────────────────
    ref = None
    for arm, F in arms.items():
        key = {k: (sorted(r["cand_id"] for r in F[k]["rows"] if r["role"] == V.ROLE_OUT),
                   sorted(r["cand_id"] for r in F[k]["rows"] if r["role"] == V.ROLE_IV)) for k in F}
        if ref is None:
            ref = key
        elif key != ref:
            raise SystemExit("REFUSED: arm %s holds other held-out / inner-val crops than %s" % (arm, V.ARMS[0]))
        for k in F:
            if any(fold_of.get(r["cand_id"]) != k for r in F[k]["rows"] if r["role"] == V.ROLE_OUT):
                raise SystemExit("REFUSED: %s fold %d holds crops of another fold" % (arm, k))
            if set(ref[k][1]) - set(doc["inner_val"][str(k)]):
                raise SystemExit("REFUSED: %s fold %d inner-val crops outside folds.json's" % (arm, k))
    held = [c for k in ks for c in ref[k][0]]
    if len(held) != len(set(held)):
        raise SystemExit("REFUSED: a crop is held out twice")
    full = set(held) == set(fold_of) and all(set(ref[k][1]) == set(doc["inner_val"][str(k)]) for k in ref)
    if not full and not smoke_ok:
        raise SystemExit("REFUSED: the held-out crops are not the whole pool (%d of %d)" % (len(held), len(fold_of)))

    # ── E: ensemble per fold ───────────────────────────────────────────────
    ens, ens_pick = {}, {}
    for k in ks:
        b, c = arms["dino_gate"][k], arms["dino_pad050"][k]
        pick = "dino_pad050" if c["iv_ba"] > b["iv_ba"] else "dino_gate"
        ens_pick[k] = pick
        D, S = arms[pick][k], arms["siglip"][k]
        sp = {r["cand_id"]: r["p"] for r in S["rows"]}
        ivd = [r["p"] for r in D["rows"] if r["role"] == V.ROLE_IV]
        ivs = [r["p"] for r in S["rows"] if r["role"] == V.ROLE_IV]
        rows = []
        pd_ = np.array([r["p"] for r in D["rows"]])
        ps_ = np.array([sp[r["cand_id"]] for r in D["rows"]])
        e = (V.ecdf_rank(ivd, pd_) + V.ecdf_rank(ivs, ps_)) / 2
        for r, v in zip(D["rows"], e):
            rows.append({k2: r[k2] for k2 in ("cand_id", "fold", "role", "y", "label", "creator", "size_band")}
                        | {"p": float(v)})
        iv = [r for r in rows if r["role"] == V.ROLE_IV]
        t, ba, _ = V.choose_threshold([r["y"] for r in iv], [r["p"] for r in iv])
        ens[k] = {"rows": rows, "t": t, "iv_ba": ba}
    arms["ens"] = ens
    names = list(V.ARMS) + ["ens"]

    # ── pooled out-of-fold arrays (one row order for every arm) ────────────
    order = sorted(held)
    y = np.array([int(man[c]["class"] == "cat") for c in order])
    dog = np.array([man[c]["label"] == "dog" for c in order])
    small = np.array([man[c]["size_band"] == "<=64" for c in order])
    fold = np.array([fold_of[c] for c in order])
    creators = sorted({man[c]["creator"] for c in order})
    cidx = {x: i for i, x in enumerate(creators)}
    cr = np.array([cidx[man[c]["creator"]] for c in order])
    comps = sorted({comp_of[c] for c in order})
    kidx = {x: i for i, x in enumerate(comps)}
    cp = np.array([kidx[comp_of[c]] for c in order])
    giant = Counter(comp_of.values()).most_common(1)[0][0]           # over the whole pool
    in_giant = np.array([comp_of[c] == giant for c in order])
    subsets = {"all": np.ones(len(order), bool), "folds_1_4": fold != 0, "ex_giant": ~in_giant}
    for k in ks:
        subsets["fold%d" % k] = fold == k
    P, CALL, T = {}, {}, {}
    for arm in names:
        pmap, tmap = {}, {}
        for k in ks:
            for r in arms[arm][k]["rows"]:
                if r["role"] == V.ROLE_OUT:
                    pmap[r["cand_id"]] = r["p"]
            tmap[k] = arms[arm][k]["t"]
        P[arm] = np.array([pmap[c] for c in order], dtype=float)
        T[arm] = tmap
        CALL[arm] = P[arm] >= np.array([tmap[f] for f in fold])

    res = {"root": str(root), "smoke": smoke_ok, "folds": ks, "folds_sha256": fsha, "n_heldout": len(order),
           "n_creators": len(creators), "n_components": len(comps), "giant_component": giant,
           "giant_heldout": {"crops": int(in_giant.sum()), "cats": int((in_giant & (y == 1)).sum())},
           "complete_pool": full, "created_at": C.now_iso(), "provenance": dict(prov, arms=arm_prov),
           "ens_dino_pick_per_fold": ens_pick, "arms": {}}
    for arm in names:
        o = rates_at(y, CALL[arm], dog, small)
        o["auc_pooled"] = SC.auc(y, P[arm])
        o["auc_pooled_comparable"] = arm != "ens"
        per = {}
        for k in ks:
            m = fold == k
            pf = rates_at(y[m], CALL[arm][m], dog[m], small[m])
            per[str(k)] = {"ba": pf["balanced_accuracy"], "auc": SC.auc(y[m], P[arm][m]), "t": T[arm][k],
                           "inner_val_ba": arms[arm][k]["iv_ba"], "n": int(m.sum()), "n_cat": pf["n_cat"],
                           "cat_recall": pf["cat_recall"], "not_cat_rejection": pf["not_cat_rejection"]}
        o["per_fold"] = per
        aucs = [v["auc"] for v in per.values() if v["auc"] is not None]
        o["auc_mean_per_fold"] = float(np.mean(aucs)) if aucs else None
        o["inner_val_ba_mean"] = float(np.mean([arms[arm][k]["iv_ba"] for k in ks]))
        for sn in SENS:
            m = subsets[sn]
            o["sensitivity_" + sn] = rates_at(y[m], CALL[arm][m], dog[m], small[m])
        res["arms"][arm] = o

    # ── bootstraps: component (primary, decides) and creator (sensitivity) ──
    draws, skipped, used = bootstrap(np, SC, cp, len(comps), y, dog, small, fold, subsets, CALL, P, names, ks, True)
    cdraws, cskipped, cused = bootstrap(np, SC, cr, len(creators), y, dog, small, fold,
                                        {"all": subsets["all"]}, CALL, P, names, ks, False)
    res["bootstrap"] = {"draws": N_BOOT, "used": used, "skipped_missing_class": skipped, "seed": BOOT_SEED,
                        "unit": UNIT, "kind": "percentile", "paired": True, "thresholds": "fixed per fold",
                        "sensitivity_unit": "creator", "sensitivity_used": cused, "sensitivity_skipped": cskipped}
    for arm in names:
        o = res["arms"][arm]
        o["ci95"] = {st: ci95(np, draws[("all", arm, st)]) for st in
                     ("balanced_accuracy", "cat_recall", "not_cat_rejection", "dog_rejection", "cat_recall_le64",
                      "auc_mean_per_fold", "auc_pooled")}
        o["ci95"]["per_fold_ba"] = {str(k): ci95(np, draws[("fold%d" % k, arm, "balanced_accuracy")]) for k in ks}
        for sn in SENS:
            o["ci95"]["sensitivity_%s_ba" % sn] = ci95(np, draws[(sn, arm, "balanced_accuracy")])
        o["ci95_creator_unit"] = {"balanced_accuracy": ci95(np, cdraws[("all", arm, "balanced_accuracy")])}
    res["differences"] = {}
    for x, z in PAIRS:
        d = {"ba_diff": res["arms"][x]["balanced_accuracy"] - res["arms"][z]["balanced_accuracy"]}
        dv = draws[("all", x, "balanced_accuracy")] - draws[("all", z, "balanced_accuracy")]
        d["ba_diff_ci95"] = ci95(np, dv)
        d["share_draws_le0"] = float((dv <= 0).mean())
        cdv = cdraws[("all", x, "balanced_accuracy")] - cdraws[("all", z, "balanced_accuracy")]
        d["ba_diff_ci95_creator_unit"] = ci95(np, cdv)
        d["auc_mean_per_fold_diff"] = sub(res["arms"][x]["auc_mean_per_fold"], res["arms"][z]["auc_mean_per_fold"])
        d["auc_mean_per_fold_diff_ci95"] = ci95(np, draws[("all", x, "auc_mean_per_fold")]
                                                - draws[("all", z, "auc_mean_per_fold")])
        for sn in SENS:
            d["sensitivity_%s_ba_diff" % sn] = sub(res["arms"][x]["sensitivity_" + sn]["balanced_accuracy"],
                                                   res["arms"][z]["sensitivity_" + sn]["balanced_accuracy"])
            d["sensitivity_%s_ba_diff_ci95" % sn] = ci95(np, draws[(sn, x, "balanced_accuracy")]
                                                         - draws[(sn, z, "balanced_accuracy")])
        res["differences"]["%s-%s" % (x, z)] = d

    # ── the pre-registered decision ─────────────────────────────────────────
    ba = {arm: res["arms"][arm]["balanced_accuracy"] for arm in names}
    ivm = {arm: res["arms"][arm]["inner_val_ba_mean"] for arm in names}
    best_ft = "dino_pad050" if ivm["dino_pad050"] > ivm["dino_gate"] else "dino_gate"
    other = "dino_gate" if best_ft == "dino_pad050" else "dino_pad050"
    steps = []
    lo = res["differences"]["%s-yolo" % best_ft]["ba_diff_ci95"][0]
    incumbent = best_ft if lo > 0 else "yolo"
    steps.append("fine-tuned arm chosen on INNER VAL (mean per-fold inner-val BA): %s %.4f vs %s %.4f; "
                 "%s - yolo pooled OOF BA diff %+.4f, component-bootstrap CI low %+.4f -> incumbent %s"
                 % (best_ft, ivm[best_ft], other, ivm[other], best_ft, ba[best_ft] - ba["yolo"], lo, incumbent))
    de = res["differences"]["ens-%s" % incumbent]
    lo_e = de["ba_diff_ci95"][0]
    ens_prov = lo_e > 0
    steps.append("ens - %s BA diff %+.4f, CI low %+.4f -> %s" % (
        incumbent, ba["ens"] - ba[incumbent], lo_e,
        "ensemble clears it: PROVISIONAL only (SigLIP-selected pool); not adopted until confirmed on a sample not "
        "chosen by SigLIP" if ens_prov else "ensemble does not clear it"))
    winner = incumbent
    cnt = Counter(ens_pick.values())
    dpick = max(("dino_gate", "dino_pad050"), key=lambda x: (cnt[x], ivm[x]))
    final_arms = [] if winner == "yolo" else [winner]
    prov_arms = [dpick, "siglip"] if ens_prov else []
    notes = []
    if winner == "yolo" and res["differences"]["%s-yolo" % other]["ba_diff_ci95"][0] > 0:
        notes.append("the fine-tuned arm NOT chosen on inner val (%s) clears yolo while the chosen one does not; per "
                     "the rule this is NOT acted on (a second, uncorrected test)" % other)
    clo = res["differences"]["%s-yolo" % best_ft]["ba_diff_ci95_creator_unit"][0]
    if (clo > 0) != (lo > 0):
        notes.append("the creator-unit sensitivity bootstrap gives %s - yolo CI low %+.4f, which would decide the "
                     "other way; the pre-registered component unit decides" % (best_ft, clo))
    if prov["deviation"]:
        notes.append("DEVIATION: pre-registered analysis files changed: %s" % prov["analysis_mismatch"])
    dec = {"winner": winner, "final_arms": final_arms, "provisional_final_arms": prov_arms,
           "ens_provisional": ens_prov, "best_fine_tuned": best_ft, "steps": steps, "notes": notes,
           "smoke": smoke_ok, "folds_sha256": fsha, "preregistration_sha256": prsha, "deviation": prov["deviation"],
           "created_at": C.now_iso(),
           "production": ("keep the production YOLO gate (catbin_v1_20261119); no refit" if winner == "yolo"
                          else "switch candidate %s: refit on the whole pool (run_cv.py --arm %s --final), then "
                               "production wiring + parity" % (winner, winner)),
           "rule": "incumbent = yolo; the fine-tuned arm with the higher mean per-fold inner-val BA (dino_gate on a "
                   "tie) replaces it iff its paired pooled-OOF BA diff vs yolo has a component-bootstrap 95% CI low "
                   "> 0; ens never replaces the incumbent on this CV: if its paired BA diff vs the incumbent has CI "
                   "low > 0 it is PROVISIONAL and its arms may be refit for a confirmation on a sample not selected "
                   "by SigLIP"}
    res["decision"] = dec
    C.write_json_atomic(root / "summary.json", res)
    C.write_json_atomic(root / "decision.json", dec)

    # ── print ───────────────────────────────────────────────────────────────
    def f(v):
        return "  n/a " if v is None else "%.4f" % v

    def fd(v):
        return "  n/a  " if v is None else "%+.4f" % v

    def fc(v):
        return "[  n/a ,   n/a ]" if v is None else "[%.4f, %.4f]" % tuple(v)
    print("cat-gate CV %s(%d held-out crops, %d components, %d creators, folds %s; bootstrap unit %s, %d draws used)"
          % ("SMOKE " if smoke_ok else "", len(order), len(comps), len(creators), fsha[:12], UNIT, used))
    print("arm            BA  [95% CI]           AUC/fold pooled  cat_rec  nc_rej  dog_rej  <=64cat  ivBA    "
          "per-fold BA")
    for arm in names:
        o = res["arms"][arm]
        print("%s %-11s %.4f %s  %s  %s  %s  %s  %s  %s  %s  %s" % (
            LETTER[arm], arm, o["balanced_accuracy"], fc(o["ci95"]["balanced_accuracy"]), f(o["auc_mean_per_fold"]),
            f(o["auc_pooled"]) if o["auc_pooled_comparable"] else "  n/c ", f(o["cat_recall"]),
            f(o["not_cat_rejection"]), f(o["dog_rejection"]), f(o["cat_recall_le64"]), f(o["inner_val_ba_mean"]),
            " ".join(f(o["per_fold"][str(k)]["ba"]) for k in ks)))
    print("sensitivities (BA): folds 1-4 | without the giant component")
    for arm in names:
        o = res["arms"][arm]
        print("%s %-11s %s %s | %s %s" % (
            LETTER[arm], arm, f(o["sensitivity_folds_1_4"]["balanced_accuracy"]),
            fc(o["ci95"]["sensitivity_folds_1_4_ba"]), f(o["sensitivity_ex_giant"]["balanced_accuracy"]),
            fc(o["ci95"]["sensitivity_ex_giant_ba"])))
    print("paired differences: BA [component CI] (creator-unit CI) | AUC/fold diff [CI] | folds 1-4 | ex-giant")
    for k, v in res["differences"].items():
        print("diff %-22s %s %s (%s) | %s %s | %s %s | %s %s" % (
            k, fd(v["ba_diff"]), fc(v["ba_diff_ci95"]), fc(v["ba_diff_ci95_creator_unit"]),
            fd(v["auc_mean_per_fold_diff"]), fc(v["auc_mean_per_fold_diff_ci95"]),
            fd(v["sensitivity_folds_1_4_ba_diff"]), fc(v["sensitivity_folds_1_4_ba_diff_ci95"]),
            fd(v["sensitivity_ex_giant_ba_diff"]), fc(v["sensitivity_ex_giant_ba_diff_ci95"])))
    print("ens dino pick per fold: %s" % ens_pick)
    for s in steps:
        print("DECISION step: " + s)
    for n in notes:
        print("NOTE: " + n)
    print("DECISION: %s; %s%s" % (winner, dec["production"], "  [SMOKE: meaningless]" if smoke_ok else ""))
    if prov_arms:
        print("PROVISIONAL: ens (%s + siglip) may be refit with --final for a confirmation outside the SigLIP-selected "
              "pool" % dpick)
    return 0


if __name__ == "__main__":
    sys.exit(main())
