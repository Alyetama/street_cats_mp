# Cat candidate mining and review queues

_Generated 2026-09-05 23:34 on the <user> host. Seed 20260905, study cutoff 2021-01-01._

There are zero verified cat labels in this corpus. Mapillary's `object--animal--ground` class is species-blind and every model in the dogs project is dog-specific, so this pipeline is a cold start: it mines candidates from the dog detector's leftovers, screens them with a zero-shot vision-language model, adjudicates a budgeted slice with a vision LLM, and emits ranked queues for human review. **Every automated verdict is a weak label and is kept in its own column; no automated label is ever written into a human-label field.**

## 1. Candidate pool

| source | input | resolved to a boxed detection | note |
|---|---:|---:|---|
| triage cat-guesses | 4,067 filenames with `cat` in top-3 | 3,126 | of 99,349 triage rows overall, 77,164 resolved |
| dog-detector false positives | 2,449 crop files | 2,423 | 2,448 of 2,449 filenames resolved |
| `other_animals` | 797 frames | 152 | 682 had no dog box at all -> frame tasks |
| non-dog gate bin | 3,718,603 eligible detections | 399,630 | whole-sequence draw, target 400,000 |
| **total** | | **405,331** | over 293,967 unique source frames |

### Three data corrections this required

1. **The crop filename does not encode `det_idx`.** The dogs project names crops `<ts_ms>_<image_id>_<round(conf,2)*100>.jpg` — the third field is the detection confidence times 100. Re-running the join test over the hard-negative filenames at generation time: joining the field as `det_idx` resolves 0 of 2,448 image_ids present in the gate pool, while joining on `CAST(round(conf,2)*100 AS INT)` resolves 2,448. The naming is lossy: 14,744 of 77,164 resolved triage filenames and 12 of 2,448 hard-negative filenames are ambiguous (two detections in one frame sharing a rounded confidence) and were tie-broken to the lowest `det_idx`.
2. **`det_gate_pool.parquet` has duplicate detection keys.** 4,688,510 distinct `(image_id, det_idx)` pairs carry 4,785,890 rows (97,380 duplicates) — the same detection indexed under two cells and/or two drives. Collapsed to one row per detection, keeping the alternate drive path as a frame fallback for the cutter.
3. **`det_gate_pool` carries `box_px` only, not pixel coordinates.** Boxes were recovered from `data/detect/shards/gen=0001` (9,005 `*.det.parquet` files), where `region`/`cell`/`drive` are hive partition keys rather than columns. Coverage after the join: 0 detections missing a box.

### Non-dog gate draw

The 2021+ non-dog gate bin holds 3,804,844 detection rows. Requiring a recovered box and a sequence id, and collapsing duplicate keys, leaves 3,718,603 eligible over 731,413 sequences. Allocation is compromise-sqrt over region x camera group with a floor of 2,000 and a cap at stratum size (matching the existing study design), and the draw takes **whole sequences**: sequences are shuffled on `hash(seq || seed)` within each stratum and accepted until the stratum target is crossed. Realised draw 400,170 detections over 84,816 sequences against a target of 400,000. Splitting on sequence rather than image is load-bearing: consecutive frames of one drive-by are near-identical, and an image-level split leaked 70.8% of an earlier validation set in this project (inherited from the parent inventory, not recomputed here).

### Crop cutting

Boxes were cut with 15% context padding on each edge (1.30x the box side), a 64 px floor on the padded short side so tiny boxes keep some context, and a 512 px cap on the saved long side at JPEG quality 88. Output `data/candidates/crops/<cam_grp>/<cand_id>.jpg`.

- **405,331 of 405,331 crops cut**, no failures (293,967 frames, 91.5 min, 53.53 frames/s, 28 threads)
- Disk read dominates, as expected. Detections were grouped by frame (one read per frame; 1.38 crops per frame) and round-robin interleaved across the four spindles, keeping each drive's own tasks in cell/image order for seek locality.
- The work runs on a **thread** pool, not processes: PIL releases the GIL for both JPEG decode and resize, and Python 3.14 changed the multiprocessing default on Linux to `forkserver`, which deadlocked a process-pool version of this script.

## 2. Zero-shot cat screen

`google/siglip2-so400m-patch14-384` — the same checkpoint the dogs project used, with the same readout convention (`padding='max_length', max_length=64`; `logits = ifeat @ tfeat.T * logit_scale.exp() + logit_bias`). logit_scale 109.9, logit_bias -15.93. 405,331 crops scored at 114.5 img/s, 405,331 decoded cleanly.

The prompt set is 27 prompts spanning four groups, chosen to separate cats from their real street-scale confusables rather than only from dogs:

- **cat** (4): `a photo of a cat`, `a street cat sitting on the pavement`, `a cat lying on a car`, `a photo of a kitten`
- **dog** (3): `a photo of a dog`, `a street dog lying on the road`, `a photo of a puppy`
- **animal** (11): `a photo of a fox`, `a photo of a rabbit`, `a small rodent such as a rat or a squirrel`, `a photo of a bird`, `a chicken or other poultry`, `a photo of a goat`, `a photo of a sheep`, `a photo of a cow`, `a photo of a horse`, `a photo of a pig`, `a monkey or an ape`
- **object** (9): `a plastic bag or a sack`, `a rubbish bin or a dustbin`, `a rock or a stone`, `a shoe`, `a plant or a bush`, `a shadow on the ground`, `part of a car such as a wheel or a bumper`, `a person walking`, `an empty street with no animal`

The **full score vector is stored**, not just the argmax, so thresholds can be revisited without re-running the GPU pass: `siglip_scores_logits.npz` holds the 405,331 x 27 logit matrix with the prompt table, scale and bias, and `siglip_scores_emb.npy` holds the 1152-d unit image embeddings for nearest-neighbour mining once cats are confirmed.

**Cross-project cross-check, and a comparability caveat.** Re-embedding 608 crops that the dogs project had already embedded and cached reproduces its vectors at mean cosine **0.9587** (0.9122 at the 5th percentile, 0.7732 min). That confirms the same checkpoint and the same embedding space, but it is not unity: this pass resizes crops to 384x384 with PIL bicubic before applying the processor's normalisation, whereas the dogs pipeline passed images through the processor's own resize. Because logits are scaled by 109.9, a cosine gap of 0.041 is enough to move individual prompt logits by a few units. **Cross-project score comparisons should therefore be treated as approximate, not exact.** Within this project scores are internally consistent, which is what the ranking and the thresholds below rely on. The prompt set here also differs from the dogs set (cat confusables added), so the score *vectors* are not the same quantity in any case.

| cat-mass threshold | crops at or above |
|---:|---:|
| 0.05 | 41,885 |
| 0.1 | 23,051 |
| 0.2 | 13,454 |
| 0.3 | 9,695 |
| 0.5 | 6,302 |
| 0.7 | 4,351 |
| 0.9 | 2,531 |

Top-1 zero-shot label distribution (largest twelve): dog 125,320, shadow 62,892, cow 42,374, goat 32,508, nothing 24,169, horse 20,573, person 16,825, bird 10,837, rock 9,591, sheep 7,413, plant 6,672, bag 5,902.

## 3. Adjudication and queues

Bands are adjudicated with a vision model under a fixed token budget. The ranked head gets single-image calls; the bulk bands go through 25-cell labelled montages at roughly a sixth of the per-crop cost. The two random bands are drawn from the non-dog gate pool only and are disjoint consecutive slices of one seeded shuffle, so the control band never contaminates the prevalence band.

| band | rank range | mode | n | cat calls | purpose |
|---|---|---|---:|---:|---|
| head | 1–1,000 | single-image | 1,000 | 948 (94.8%) | highest cat evidence; the training-data head |
| mid | 1,001–3,000 | montage | 2,000 | 1,543 (77.2%) | precision decay just below the head |
| control | random | single-image | 500 | 12 (2.4%) | agreement + direct prevalence rate |
| prevalence | random | montage | 3,500 | 26 (0.7%) | phase-1 stratifier for the two-phase estimate |
| unscreened | 3,001+ | — | 398,331 | 0 (0.0%) | not adjudicated; SigLIP scores retained |

Total vision-model spend: **1,902,985 tokens** across 7,800 adjudicated crop-decisions, against a ~2.0M per-frame ceiling. Measured unit costs: 675 tokens per single-image call, 2,062–2,737 per 25-cell montage sheet (~107 per crop).

Verdict counts over the pool: `not_adjudicated` 398,331, `cat` 2,529, `dog` 1,873, `other_animal` 1,075, `not_animal` 825, `unsure` 698.

### Queues emitted

All queues follow the shared interface contract (`cand_id, task_type, image_id, det_idx, crop_path, frame_path, x1..y2, box_px, siglip_cat, siglip_top1, siglip_top1_p, llm_verdict, llm_conf, priority, source_pool, stratum, seq, cell, iso3, cam_grp, camera_type, ts, is_pano, width, height`), ordered so the highest-value review comes first. Every row carries its `seq`.

| queue | task_type | rows |
|---|---|---:|
| `queue_cat_priority.parquet` | crop_label | 16,608 |
| `queue_control.parquet` | crop_label | 500 |
| `queue_other_animals.parquet` | crop_label | 152 |
| `queue_other_animals_frames.parquet` | frame_boxes | 682 |
| `queue_stage_b.parquet` | frame_boxes | 5,067 |

## 4. Frame-level calibration set

`stage_b_calibration_sample.parquet` holds 5,067 frames over 686 sequences, to be annotated **exhaustively** — every cat in the frame boxed, including ones the dog detector never proposed. This is the only thing that makes cat recall measurable rather than assumed, so it is sampled independently of the dog detector and is **deliberately not pre-filtered by detection or by SigLIP score**. 5,067 of 5,067 frames cached to `data/candidates/frames_stage_b/` (0 missing), long side capped at 2,560 px at quality 92 so annotation still has detail.

Camera-group composition: fisheye 1,274, other 1,278, panoramic 1,264, perspective 1,251.

> **Caveat for the recall interval.** This stratum contains only **70 panoramic sequences**. Because the sampling unit is the sequence and panoramic is the camera geometry that dominates detections — 54.0% of detections from 17.9% of effort, a 5.60x rate ratio (inherited from the parent inventory, not recomputed here) — those 70 sequences will dominate the panoramic recall interval, which will be the widest of the four camera groups. Any panoramic recall figure from this set should be reported with that n, not just its point estimate.

## 5. Prevalence

### The measurement that shaped the design

Re-running the **same 500 control crops** through both adjudication modes: single-image mode returned **12** cat calls, montage mode returned **0**. Overall exact agreement was 73.4% — montage is reliable on the easy classes (dog, other_animal, not_animal) but at 200 px cell size it cannot resolve cats, and pushes them into `unsure` instead. **Montage counts are therefore not a usable cat rate.** They are used only as a cheap phase-1 stratifier, and every rate entering the estimate below comes from single-image calls.

### Two-phase estimator

Cat share of the 2021+ non-dog gate bin (3,718,603 detections). Within the 399,630 drawn crops the adjudication is a census above rank 3,000 and a sample below it:

- **H (census)** — ranks 1–3,000, every crop adjudicated, so it contributes counts with no sampling variance.
- **R (sampled)** — the rate is estimated twice and pooled: directly from the 500-crop control band in single-image mode, and from the prevalence band by double sampling — montage-censused, then 300 crops re-adjudicated in single-image mode stratified on the montage verdict, giving `cats = Σ_v N_v · (single-cats in v)/(n_v sampled in v)`.

| counted as cat | population-weighted | 95% CI | drawn-sample | rate in R |
|---|---:|---|---:|---:|
| `cat`, any confidence | **2.714%** | [1.683%, 3.509%] | 2.769% | 2.222% |
| `cat` with conf ≥ 0.7 | **2.056%** | [1.356%, 2.669%] | 2.112% | 1.560% |
| `cat` or `unsure` | **15.801%** | [12.899%, 18.570%] | 15.852% | 15.327% |

The two independent routes to the R-stratum rate agree closely: the control band gives 12 cats in 500 crops (2.40%), and the two-phase estimate over the prevalence band gives 76.9 cats in 3,500 crops (2.20%). That concordance, from two different sampling routes, is the main reason to trust the point estimate.

Intervals come from 4,000 bootstrap replicates resampling whole **Mapillary sequences**, not crops: crops within a sequence are near-duplicates, so a crop-level binomial interval would be far too narrow. The census stratum is held fixed. Counts are re-weighted to the population by camera group (panoramic/perspective/fisheye/other), the dominant detectability covariate from the parent inventory.

**Three caveats that bound how far this number can be pushed.**

1. *It rests entirely on automated weak labels.* vision-model (host.llm) weak labels only; zero human cat labels exist in this corpus, so the estimate is provisional and is what the review queues are built to replace
2. *The confidence spread is wide.* Counting only `cat` calls at conf ≥ 0.7 moves the estimate from 2.71% to 2.06%, and counting `unsure` as cat pushes it to 15.80%. Inspection of the control-band cat calls shows they are mostly small distant silhouettes, so the conf-thresholded figure is the more defensible headline and the `cat_or_unsure` row is an upper bound, not an estimate.
3. *The census stratum is mode-mixed.* montage under-calls marginal cats, so the mid-band census count is conservative and the total is a slight underestimate

Per camera group (rate in R is pooled across groups; per-group cat counts in the random bands are too thin to split):

| cam_grp | gate-bin N | drawn | census cats | n in R | p(cat) |
|---|---:|---:|---:|---:|---:|
| panoramic | 1,816,517 | 161,930 | 335 | 161,459 | 2.423% |
| perspective | 1,519,205 | 156,770 | 1,186 | 155,387 | 2.959% |
| fisheye | 354,055 | 65,082 | 617 | 64,347 | 3.145% |
| other | 28,826 | 15,848 | 107 | 15,736 | 2.882% |

## 6. Files

- `data/candidates/adjudication_bands.parquet` — 29.0 MB
- `data/candidates/cand_pool.parquet` — 39.6 MB
- `data/candidates/funnel_report.json` — 0.0 MB
- `data/candidates/gate_alloc.parquet` — 0.0 MB
- `data/candidates/gate_seq_pick.parquet` — 2.1 MB
- `data/candidates/llm_token_usage.json` — 0.0 MB
- `data/candidates/oa_frame_tasks.parquet` — 0.0 MB
- `data/candidates/pool_stats.json` — 0.0 MB
- `data/candidates/prevalence.json` — 0.0 MB
- `data/candidates/queue_cat_priority.parquet` — 1.8 MB
- `data/candidates/queue_control.parquet` — 0.1 MB
- `data/candidates/queue_other_animals.parquet` — 0.0 MB
- `data/candidates/queue_other_animals_frames.parquet` — 0.1 MB
- `data/candidates/queue_stage_b.parquet` — 0.2 MB
- `data/candidates/rank_index.parquet` — 11.0 MB
- `data/candidates/siglip_scores_emb.npy` — 933.9 MB
- `data/candidates/siglip_scores_logits.npz` — 21.2 MB
- `data/candidates/siglip_scores_summary.json` — 0.0 MB
- `data/candidates/siglip_thresholds.json` — 0.0 MB
- `data/candidates/stage_b_frame_cache.parquet` — 0.3 MB
- `data/candidates/crops/<cam_grp>/` — 405,331 crop JPGs
- `data/candidates/frames_stage_b/` — 5,067 full frames
