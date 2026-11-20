# tools/catgate/cv: cat-gate cross-validation (YOLO vs fine-tuned DINOv3 vs SigLIP)

The user's decision of 2026-11-19 was "do 2, dinov3 fine-tune with cv". This folder carries it out.
It fine-tunes DINOv3 as a cat gate, using the recipe of the dog leash model, and compares it with
the YOLO gate by grouped cross-validation. It adds no new labels.

Nothing here edits labels.sqlite, catbin_v1, catbin_test_v1, the catdet outputs or reservations,
the dashboard or the dog repo. Outputs go under `models/runs/catgate_cv_v1/`, which is gitignored
with the rest of `models/`. The only new data file is `data/gate/catgate_cv_local.json`. It is
gitignored and names `dino_python`, the interpreter with torch, transformers and the cached
DINOv3 weights (the depth-sensing env).

## Files

| file | env | what it does |
|---|---|---|
| `cv_common.py` | mp14 | pool, fold rule (with the near-capture edge), inner-val rule, folds.json and preregistration.json I/O, threshold + metrics (imported from `score_catgate`), ECDF ranks |
| `make_folds.py` | mp14 | writes `folds.json` **once** (mode 444; a different result is refused); `--show` prints the table |
| `check_cv_folds.py` | mp14 | re-derives everything about the folds (below); exit 1 on any FAIL |
| `preregister.py` | mp14 | writes `preregistration.json` **once** (mode 444): the sha256 of the analysis and pipeline files; `--verify` |
| `cut_pad050.py` | cv2_python (dogdet) | cuts pad050 crops from source frames, JPEG q95 (resumable) |
| `dino_ft.py` | dino_python (depth-sensing) | one DINOv3 fine-tune on one fold (or the final fit) |
| `run_cv.py` | mp14 | the runner: one arm, fold by fold, resumable; `--print-commands` |
| `summarize_cv.py` | mp14 | the pre-registered analysis, from the OOF files only; writes `summary.json` + `decision.json` |

## Folds (`models/runs/catgate_cv_v1/folds.json`)

The pool is catbin_v1 train + val: 10,495 crops (3,287 cat). catbin_test_v1 (1,886 crops) is
**spent** and is not in the pool.

- **Outer folds.** The rule takes the connected components of a graph over creators and manifest
  groups: each crop joins its creator to its group, and two creators are joined when their pool
  frames are a **near-capture** (different creators, <= 120 s and <= 50 m apart). The manifest
  group is catgate's union-find over sequences, frame/crop hashes, capture twins, co-captures, tz
  co-captures, revisits and dedup_map. So no creator, no group and no near-capture can span two
  folds. The 5 folds are filled greedily, largest component first; size ties go by
  sha256(0:comp). Each component goes to the fold that minimises
  sum_f (cat_f/T_cat − 0.2)² + (nc_f/T_nc − 0.2)².
- **Inner val.** Each outer fold's training part has an inner val made of whole components. The
  components are walked in sha256(0:'inner:<k>:'+comp) order. A component is taken iff it pushes
  neither class past 1.10 × 15% and it lowers (cat_iv/T_cat − .15)² + (nc_iv/T_nc − .15)². The
  same rule on the whole pool gives the `final` inner val (secondary endpoint). The inner val
  chooses the checkpoint or epoch, the threshold, the DINOv3 framing and the ensemble. The
  held-out fold chooses nothing.

**folds.json sha256: `8e2630c0698c15b8fa6419ce76cf9fea7f770699ebf186060e655104e1ea6968`** (written 2026-11-19, version 2)

| fold | crops | cat | not_cat | dog | creators | components | <=64 px cats |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3,133 | 1,691 | 1,442 | 1,120 | 175 | 163 | 70 |
| 1 | 1,841 | 399 | 1,442 | 562 | 254 | 253 | 40 |
| 2 | 1,841 | 399 | 1,442 | 824 | 254 | 253 | 42 |
| 3 | 1,840 | 399 | 1,441 | 682 | 253 | 253 | 58 |
| 4 | 1,840 | 399 | 1,441 | 663 | 253 | 253 | 53 |

| part | inner-train (cats) | inner val cat / not_cat | share of the part (cat / not_cat) |
|---|---:|---:|---:|
| fold 0 | 6,245 (1,357) | 239 / 878 | 0.150 / 0.152 |
| fold 1 | 7,272 (2,457) | 431 / 951 | 0.149 / 0.165 |
| fold 2 | 7,297 (2,482) | 406 / 951 | 0.141 / 0.165 |
| fold 3 | 7,339 (2,523) | 365 / 951 | 0.126 / 0.165 |
| fold 4 | 7,271 (2,455) | 433 / 951 | 0.150 / 0.165 |
| final | 8,813 (2,794) | 493 / 1,189 | 0.150 / 0.165 |

**The pool is dominated by one component** (`c:100125502238568`). It holds 2,827 crops (26.9% of
the pool) and **1,691 cats, 51.4% of all cats**, across 13 creators. 12 of them are linked by 18
groups that span two creators (co-captures and tz co-captures: one place, uploaded under several
accounts); the 13th joined through the near-capture edge. The component cannot be split without
putting the same scenes on both sides. So fold 0 holds half the cats. When fold 0 is held out,
the models train on only 1,357 cats, and those come from other places. That makes fold 0 a
harder transfer test than folds 1-4. Every arm faces the same split, so the paired comparison
stays fair. The bootstrap resamples whole components (see the pre-registration), and the folds
1-4 BA and the BA without the giant component are reported next to the pooled BA.

**Deviations from the design brief, each with its reason:**
1. **Fold order.** Components go largest first, not in pure sha256 order. In sha order the giant
   component could land on a fold that is already full and make a fold of ~45% of the pool. sha256
   still breaks size ties.
2. **Inner-val acceptance.** The first version stopped once both classes reached 15% and skipped
   any component past the cap. The not_cats then filled first and cats were starved (fold 2 inner
   val had 8.9% of its cats). The objective rule above fixes that. It was changed before any
   folds.json was written.
3. **Near-capture edge (folds.json version 2).** The leakage audit of version 1 (sha256
   `16fcdb05cbe5fd2d6fa00376956a0ac24e2c5685f9a5ce75b7b5b4c3de7c1ef5`, kept as
   `folds.v1-superseded.json`) found frames 1389154345306188 (fold 4) and 2812630435550622
   (fold 0): two creators, 65 s and 34 m apart, same lane, very likely the same cat. catgate's
   edges miss it (co-capture needs <= 2 s; tz needs a multiple of 900 s ± 2 s). The CV adds the
   near-capture edge; it finds 38 different-creator pairs over all 14,880 labelled frames, and
   only that one crossed parts. Its creator (3 crops) moved into the giant component. Version 1
   was superseded before any real run (none had happened); the rest of the rule is unchanged.

### What `check_cv_folds.py` asserts (17 checks, all ok on 2026-11-19, ~15 s)
- `folds_preregistered`: the folds.json sha256 equals the one above (FAIL if the README has none).
- `pool_is_catbin_trainval`: the items equal catbin_v1 train+val, and the manifest sha256 equals
  the one the folds were written from.
- `inner_val_keys`: the inner vals are exactly 0..4 and final.
- `folds_reproduce`: `make_folds(pool)` gives the same items and all 6 inner splits.
- `inner_val_inside_outer_train`.
- `labels_human_and_current`: every pool and test crop is a human crop_label row in labels.sqlite
  (read-only URI), with label and class equal to the manifest.
- `test_outside_pool`: no test crop, creator (manifest **and** ga_meta), image, sequence or crop
  sha256 is in the pool. No catdet-reserved creator is in the pool, and no creator co-capture-,
  tz- or near-capture-linked to one.
- `manifest_box_is_db_box`: the box labels.sqlite gives each pool and test crop now (catgate rule:
  crop_box when redrawn, else tasks x1..y2) equals the frozen manifest box (float32). The YOLO
  in-memory prediction and the pad050 cut use the manifest box, so a later redraw cannot make
  them disagree with the cached crop files silently.
- `crop_files_match_manifest`: the sha256 of every pool and test file.
- `gate_crop_cache_matches`: `data/gate/catbin_crops_v1/<cand_id>.jpg` (the dino_gate input) has
  the manifest sha256.
- `disjoint_outer`, `disjoint_inner_0..4`, `disjoint_inner_final`. For every partition the CV uses
  (with test as one more part), nothing is shared across parts:
  - creator (manifest and ga_meta), manifest group, sequence (tasks and ga_meta), image_id;
  - crop sha256 and frame sha256;
  - confirmed crop dHash pairs, same-creator crop dHash-64 pairs, confirmed frame dHash pairs
    (1280 copies);
  - capture twins, co-captures, tz co-captures, **near-captures**, revisits, dedup_map clusters;
  - a **fresh union-find over all 14,880 labelled frames** with all of the edges above.

  The implementations are reused from `check_catgate.py` (tz_pairs, revisit_pairs, db_rows,
  file_hashes) and `catdet_common` (dHash, twins, co-captures; near-captures are co_captures at
  120 s / 50 m). Edge counts: 2,470 frame-dHash pairs / 6,855 twins / 18 co-captures / 55 tz /
  38 near-captures / 4,770 revisits / 599 confirmed crop pairs / 1,875 same-creator crop pairs.
- Mutations: version 1 of folds.json now FAILs `folds_reproduce` and every disjointness check
  (near-capture and union-find, the pair above); a folds.json without inner val 4 FAILs
  `inner_val_keys` and `disjoint_inner_4` (it used to raise a KeyError). The earlier hand
  mutations (a crop moved across folds, an inner-val crop misplaced) FAIL as before.

## Arms (each predicts p(cat) for every held-out crop, out of fold)

**A `yolo`.** yolo26x-cls.pt (the pinned `cls_weights`), with the catbin recipe from
`train_catgate.PARAMS`: imgsz 640, batch 16, optimizer auto, seed 0, deterministic, amp,
workers 8. It is retrained per fold on the inner-train part, with the inner val as the ultralytics
val. best.pt is the epoch with the best inner-val top-1. The dataset is copies of the catbin_v1
q95 files.
- **Deviation: epochs 120, patience 30** (catbin used 500 / 100). This bounds the time. The full
  run's best epoch was 61 and it stopped at 161; in its curve the longest gap between
  improvements was 15 epochs, so patience 30 would have kept the same best. Ultralytics' linear lr
  decay runs over `epochs`, so the schedule anneals earlier than in catbin_v1_20261119.
- **Optimizer.** `optimizer=auto` picks MuSGD (lr 0.01), as in catbin_v1, when ceil(n/64) × epochs
  > 10,000: fold 0 (the smallest, 6,245 inner-train crops) gives 98 × 120 = 11,760. The 1-epoch
  smoke picked AdamW only because of its tiny iteration count.
- Prediction = `predict_catgate.py` p_mem: the in-memory gate_store crop from the manifest box,
  never JPEG-encoded (production's input). p_file is kept too. run_cv refuses unless every
  in-memory re-cut equals its catbin_v1 file (`recut_equal_file`).
- The CV runs log to no integration. They use a private `YOLO_CONFIG_DIR` (`yolo/ultralytics_cfg`)
  with Comet, hub and the rest off.

**B `dino_gate`.** DINOv3 ViT-L/16 fine-tune, `dino_ft.py`, on the **gate framing**: pad
int(0.12·L)+4, gate_store.cut_crops.

**C `dino_pad050`.** The same on **pad050** (leash_vit.rect_pad, the box grown by int(0.5·L) on
every side, clamped). `cut_pad050.py` cuts these crops from the manifest boxes under the dogdet
env, as the gate crops were cut. A cached crop is reused only if `cut.jsonl` records the same box
and the file still has the recorded sha256; otherwise it is recut. No pool or test box has a gate
crop under MIN_SIDE, so production gate_store's MIN_SIDE pre-filter (which cut_pad050 lacks)
changes nothing here.

Recipe for B and C, copied from the leash fine-tune
(`dogs_detection/leash90/finetune/finetune.py`):
- facebook/dinov3-vitl16-pretrain-lvd1689m. The last 4 blocks and the final norm are trainable;
  the head is LN → Dropout 0.1 → Linear on [pooler, mean patch tokens].
- The backbone stays in eval mode.
- 448 letterbox; the long side is capped at 515 in RAM.
- Augmentation: hflip, 0.8-1.0 area crop, colour ±0.2; seeds [seed, tag, epoch(, index)] with
  tag = fold number, 99 for the final fit (the leash rule).
- AdamW: head 1e-3, backbone 2e-5 × 0.8 per block down, wd 0.05, 1 warmup epoch, then cosine.
- Clip 1.0, batch 16, class-balanced BCE, bf16 autocast, TF32.
- **Eval batch 32**, every batch: a last partial batch is padded with mean-grey canvases and the
  padding's outputs are dropped, as `leash_vit.Forward` does (bf16 p depends on the batch shape).
  This is a deviation from the leash finetune.py, which scored its last batch unpadded.
- **Crops are JPEG q95 files, mirroring the leash precedent.** The leash model trained and was
  tested on q95 pad050 files (`leash90/framings/README.txt`), and production
  (`leash_vit.prep_crop`) reproduces that with an in-memory q95 round trip. So B reads the catbin
  crop cache (the q95 file of gate_store's in-memory cut, sha-checked) and C reads `cut_pad050.py`'s
  q95 files.
- **Epochs: a 12-epoch cosine schedule, with the epoch chosen per fold on the inner val** (max
  inner-val BA@0.5; ties go to the higher inner-val AUC, then the earlier epoch). This is the leash
  **CV** protocol. Its final model's "4 epochs" was `stop_at=4` of a 12-epoch schedule (the median
  chosen epoch), not a fixed recipe.
- **Deviation from the leash code:** the held-out fold is predicted **once**, after training, with
  the chosen epoch's weights restored from CPU. The leash code predicted the outer fold every epoch
  and kept those scores unlogged. Here the held-out crops are not touched before the choice, which
  saves ~11 eval passes per fold. `restore_max_abs_dp_inner` records that the restored weights
  reproduce the chosen epoch's inner-val p.
- `--final --save-model` writes trainable.pt, config.json and **parity.json** (leash_vit format:
  frame_path, manifest box, p of the first 64 inner-val crops). On the smoke final model, a reload
  through the production path (re-cut from the frame at the box, `leash_vit.prep_crop` q95 round
  trip, `leash_vit.Forward` at 32) reproduced all 50 parity p bit for bit, including the 18 in the
  padded last batch. config.json's framing `gate` is not one of leash_vit's FRAMINGS yet:
  production wiring is a later step.
- Pillow: the crops are encoded by Pillow 11.1.0 (dogdet) and decoded by Pillow 12.3.0
  (depth-sensing). The parity audit found no pixel difference between the two (120 gate and 60
  pad050 crops).

**D `siglip`.** `tasks.siglip_cat` as stored. It is zero-shot; nothing is trained.

**E `ens`** (derived by `summarize_cv.py`, no training).
- Per fold, take the better of B and C by inner-val BA at its own inner-val threshold (ties go to
  B).
- Its score and SigLIP's are each turned into a mid-rank percentile against that fold's
  **inner-val** scores of the same arm, and the two are averaged.
- The threshold is set on the inner val.
- In production E needs SigLIP at inference: a second model per box, on a framing that differs
  from the training framing.

**Thresholds, per fold and per arm:** t = the inner-val BA-max (`score_catgate.choose_threshold`).
The candidates are the unique inner-val p plus 0.5; ties go to the one closest to 0.5, then the
smaller. A crop is called cat iff p >= t.

**Selection criteria differ by arm, each following its own recipe:** YOLO's best.pt is chosen by
inner-val top-1 at argmax (on the q95 files, ultralytics val); DINOv3's epoch by inner-val BA at
0.5. Both then get the same inner-val BA-max threshold.

### Biases that favour D and E (state them, do not correct them)
- **Selection by SigLIP.** The labelled pool came through the siglip_cat >= 0.2 queue (and the
  dog gate and LLM triage). Only 11 of the 3,287 pool cats have siglip_cat < 0.2, against 35.5%
  of the not_cats. The cats SigLIP misses were never labelled, so **D's and E's cat recall are
  inflated by construction**, and their not_cat rejection is measured on a pool SigLIP helped to
  choose.
- **Anchored labels.** The review page showed SigLIP (and LLM) scores to the annotators
  (catgate README, "Label provenance caveats"). Agreement with these labels is partly agreement
  with SigLIP.
- **Framing.** siglip_cat was computed on the **review crop** (tasks.crop_path framing), not on a
  gate crop; this is a mismatch with production, not a bias in the CV.
- Hence the rule below never adopts the ensemble on this CV alone.

## Running (the user runs the long GPU jobs)

`python tools/catgate/cv/run_cv.py --print-commands` prints these lines. Run the arms **one at a
time** on the GPU. Every real run first checks that README.md pre-registers the folds.json
sha256, that `preregistration.json` exists, pins this folds.json and still matches every analysis
and pipeline file, that `check_cv_folds.py` passes and that the GPU has enough free memory (yolo
12.5 GB, DINOv3 7.5 GB). A finished fold is skipped (`done.json`: same folds sha, recipe,
arm-code sha and oof sha), so any command can be rerun after a crash. A failed fold stops the
arm, and the rerun starts that fold from scratch.

```
tmux new -s catgate_cv
cd <repo>
<mp14 python> tools/catgate/cv/run_cv.py --arm siglip        # seconds, no GPU
<mp14 python> tools/catgate/cv/run_cv.py --arm dino_gate     # dino_python (depth-sensing) subprocess
<mp14 python> tools/catgate/cv/run_cv.py --arm dino_pad050   # cuts the pad050 crops first (~3 min CPU)
<mp14 python> tools/catgate/cv/run_cv.py --arm yolo          # gpu_python (dogdet) subprocess; the long one
<mp14 python> tools/catgate/cv/summarize_cv.py               # -> models/runs/catgate_cv_v1/{summary,decision}.json
```
Logs: `models/runs/catgate_cv_v1/<arm>/run_cv.log` has one line per fold, and
`<arm>/fold<k>/worker.log` holds the subprocess output (`dino/log.txt` has the per-epoch lines).

**Smoke tests, 2026-11-19 (after the audit fixes, folds version 2).** Fold 0, 200 train / 50
inner-val / 50 held-out crops, 1 short epoch, output in the session scratchpad. All four arms ran,
`--final` ran on all four, `summarize_cv.py --root <smoke>` ran end to end (0.7 s), and resume
skipped a finished fold. Synthetic full-pool OOF roots with known answers ran `summarize_cv.py`
in ~5 s (2,000 component draws plus a 2,000-draw creator sensitivity).
- **DINOv3:** 0.208 s/step at batch 16 (both framings), eval ~100 crops/s, peak 4.14 GiB
  allocated, peak RSS 2.6 GiB. The restored chosen-epoch weights reproduce inner-val p exactly
  (max |dp| 0).
- **YOLO:** ~11.7 GB at batch 16, ~0.2 s/step; in-memory prediction ~23 crops/s, bound by frame
  reads; 100/100 in-memory re-cuts equal their files.

**Time estimates.**
- **siglip:** seconds.
- **DINOv3 arm:** ~20-24 min per fold: 12 epochs × (391-459 steps × 0.208 s + an inner-val pass
  of 1,117-1,384 crops at ~100/s), plus held-out prediction and model loading. **~1.8-2.0 h per
  arm**; dino_pad050 adds ~3 min of cutting.
- **yolo:** catbin_v1 ran 90 s/epoch on 10,495 images, so a fold takes ~63 s/epoch (fold 0) to
  ~74 s/epoch (folds 1-4). With patience 30 and at most 120 epochs, that is 1.6-2.5 h per fold,
  **~8-12 h for 5 folds**, plus ~2 min of prediction per fold.
- **Total:** ~12-16 h of GPU time, sequentially.

**Not built yet.** The secondary end-to-end scoring has no script. Reusing
`models/runs/catbin_v1_20261119.test_eval/review/scripts/e2e` for a DINOv3 winner needs a small
adapter: cut the catdet boxes at the winner's framing, q95 round trip, predict at batch 32. It
should be written once the winner is known. Production wiring of a DINOv3 cat gate (a gate_store
`--vit-model` path like leash_vit with a `gate` framing, a reload check of parity.json) is also a
later step.

## PRE-REGISTERED ENDPOINTS AND DECISION RULE (fixed 2026-11-19, before any full CV run)

folds.json sha256 `8e2630c0698c15b8fa6419ce76cf9fea7f770699ebf186060e655104e1ea6968`. The sha256
of this README and of the analysis and pipeline code are pinned in
`models/runs/catgate_cv_v1/preregistration.json` (mode 444, `preregister.py`). summarize_cv
refuses when an analysis file changed (or, with `--accept-prereg-mismatch`, marks the result as a
DEVIATION in summary.json and decision.json); run_cv refuses a real run when any pinned file
changed. Only 1-epoch smoke models on ≤300 crops were trained before this was fixed.

**Primary.** The pooled out-of-fold **balanced accuracy** over all 10,495 pool crops, each called
at its own fold's inner-val threshold, for A, B, C, D, E. The paired differences **B−A, C−A, E−A**
(and E−B, E−C, C−B, D−A) come with 95% CIs from a **component-clustered paired percentile
bootstrap**:
- the unit is the folds.json component (creator ↔ group ↔ near-capture), the independence unit
  of the folds; components are resampled with replacement (1,175 units);
- 2,000 draws, `numpy.random.default_rng(0)`;
- the same draw serves every arm, and thresholds are held fixed;
- draws missing a class are skipped and counted.

*Deviation from the brief ("creator-clustered"), with its reason:* the giant component is 13
creators that share scenes (co-captures), holding 51% of the cats. Resampling them as independent
creators treats one place as 13 and understates the SD of fold-0-driven differences about 2× (a
synthetic arm better only inside the giant component: creator-unit CI [+0.0095, +0.0399] would
switch production, component-unit CI [0.0000, +0.0418] does not). A component is a union of
creators, so this is still creator-clustered, only coarser. The creator-unit bootstrap (same
seed) is reported as a **sensitivity** and never decides; summarize prints a NOTE when it would
decide differently.

**Also reported per arm, each with a component-bootstrap 95% CI:** cat recall, not_cat
rejection, **dog rejection** (not_cat crops labelled dog), **<=64 px cat recall**, **mean
per-fold AUC** (Mann-Whitney; the AUC that is compared, with paired differences), per-fold BA,
and two sensitivities with paired differences: **folds 1-4 pooled BA** and **pooled BA without
the giant component**. Pooled AUC is printed too; it mixes per-fold score scales, and for E (per
fold percentile ranks) it is not comparable and is marked n/c.

**Decision rule.**
1. The incumbent is A (YOLO).
2. The fine-tuned arm put forward is the one of B and C with the higher **mean per-fold inner-val
   BA** (at each fold's own inner-val threshold; an exact tie goes to B). The held-out folds do
   not choose it. It **replaces A only if its paired pooled-OOF BA difference vs A has a
   component-bootstrap 95% CI lower bound > 0**.
3. E never replaces the incumbent on this CV. If E's paired BA difference vs the incumbent has a
   CI lower bound > 0, the result is **provisional**: decision.json lists E's arms (its majority
   DINOv3 arm and siglip) as `provisional_final_arms`, and E is not adopted until it is confirmed
   on a sample not chosen by SigLIP (for example detector boxes end to end, if their labels did
   not come through the SigLIP queue; to be checked then). A non-ensemble arm is preferred anyway:
   E needs SigLIP at inference, a second model per box on a framing other than the training one.
4. If nothing clears A, **keep YOLO** (production stays catbin_v1_20261119; no refit).
5. If the fine-tuned arm not put forward clears A and the one put forward does not, summarize
   prints a NOTE and does not act on it (it would be a second, uncorrected test).

**Secondary (CONTAMINATED).** Only a winner other than YOLO (or, if E is provisional, its arms) is
refit on the whole pool. The `final` inner val chooses the epoch or best.pt and the threshold, and
it is scored once on catbin_test_v1 (`run_cv.py --arm <arm> --final`; it refuses arms that
decision.json does not list). The test set was already read by the YOLO error review and the
post-hoc ensemble design. That number is **secondary and contaminated** and never decides
anything. End-to-end on catdet test frames reuses
`models/runs/catbin_v1_20261119.test_eval/review/scripts/e2e` (dets_meta.json boxes, with the
winner's predictor swapped in). It is likewise secondary.

How to read the result:
- The bootstrap covers sampling of components only. It does not cover the seed of one fine-tune
  or the choice of one fold partition.
- One fine-tuned arm is tested against A for the switch; it is chosen on inner val, so no
  correction for picking between B and C is needed.
- Each fold's model trains on ~85% of the outer-train part, because the inner val is held out.
- One creator (103853795191073) holds 865 cats (26% of all cats); the ex-giant and folds 1-4
  sensitivities show how much the pooled number leans on that place.
