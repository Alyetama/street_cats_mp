# tools/catgate: the gen-1 cat gate dataset (catbin_v1)

The second of the cat project's three models, built the way the dog repo's
**dog-bin gate** was. It is a crop classifier that runs on detector boxes and
answers **cat vs not_cat**. It is needed because the cat detector (catdet_v1,
`tools/catdet/`) fires on 39% of human-labelled dog frames at high confidence,
mostly small, dark or ginger street dogs.

Nothing here edits the dashboard, labels.sqlite, any catdet output or the dog
repo. All outputs are new files under `data/gate/`, which is gitignored with
the rest of `data/`.

## Run order

```
mp14=<mp14 python>
$mp14 tools/catgate/build_catgate.py      # 1. cut, group, split, write (--replace to rebuild; ~6 min cold, ~20 s warm)
$mp14 tools/catgate/check_catgate.py      # 2. 29 named checks, exit 1 on any FAIL (full mode ~12 min; --quick ~1.5 min)
$mp14 tools/catgate/selftest_check.py     # 3. mutation test of the checker (55 mutations + clean control, ~16 min)
$mp14 tools/catgate/train_catgate.py      # 4. PRINTS the training command; refuses unless the FULL check passes
# after training (pre-registered, below):
$mp14 tools/catgate/score_catgate.py --run catbin_v1_<date> --split val    # fixes the threshold
$mp14 tools/catgate/score_catgate.py --run catbin_v1_<date> --split test   # once
```

The code holds no absolute paths. Every path comes from `tools/catdet/catdet_common.py`
(the repo root from `__file__`, the data dirs from the dashboard's committed config, the
interpreters from the gitignored `data/detect/catdet_local.json`) or from the gitignored
`data/gate/catgate_local.json`, which names three machine-local things:

- `dog_gate_store`: the dog repo's `tools/detect/gate_store.py`, read as **text** only (ast,
  never imported), so the build can record and the check can compare the framing and decode
  source the cat gate's production path will run;
- `cls_weights`: the `yolo26x-cls.pt` the training command uses;
- `cls_weights_sha256`: its pin (`ee88a0c7…`); train_catgate refuses any other file.

The dog repo is never imported; each copied rule names its source line.

## Files

| file | env | what it does |
|---|---|---|
| `catgate_common.py` | mp14 | constants (each with its dog-repo source line), paths, label to class map, box rule, gate_store rectangle, gate-local grouping edges (time-zone co-captures, revisits), gate_store/env fingerprints, union-find |
| `cut_crops.py` | cv2_python (dogdet) | decodes and cuts like gate_store, writes JPEG q95 crops into the crop cache (resumable), reports each frame's EXIF orientation |
| `recut_check.py` | cv2_python | the check's own re-cut (separate verbatim copy of gate_store.cut_crops), compares bytes |
| `build_catgate.py` | mp14 | rows, crops, frame copies, hashes, dedup, groups, split, cap, plan checks, write, disk verify, swap, reservation |
| `check_catgate.py` | mp14 | the pre-training checks, re-derived from labels.sqlite, frame headers, ga_meta, disk and sources |
| `selftest_check.py` | mp14 | breaks each invariant in a temp copy (dataset, labels.sqlite backup, catdet manifest, gate_store.py) and proves the matching check fails |
| `train_catgate.py` | mp14 | prints the training command |
| `score_catgate.py` | mp14 | the pre-registered val/test scoring (one-shot test guard) |
| `predict_catgate.py` | gpu_python (dogdet) | p(cat) on in-memory gate_store crops and on the files |

Outputs:
- `data/gate/catbin_crops_v1/` holds every cut crop (`<cand_id>.jpg`, 178 MB) and `cut.jsonl`.
- `data/gate/catbin_frames_v1/` holds 1280 copies of the 7,793 labelled frames catdet never
  decoded (2.2 GB, catdet's `decode_frames.py`). They are used for frame dHash only.
- `data/gate/catbin_v1/` is the ultralytics classify root. It holds `train/{cat,not_cat}`,
  `val/{cat,not_cat}`, `manifest.parquet` (every human row, test and dropped included, with
  the drop reason) and `build_report.json`.
- `data/gate/catbin_test_v1/` holds `{cat,not_cat}/` and `manifest.parquet`. It is never
  inside catbin_v1, so ultralytics cannot pick up a `test/`.
- `data/gate/catbin_test_v1.json` is the test reservation (sha256 `c03cd2c1…`, pinned in
  build_report, chmod 444).

## Decisions and rules (numbers of the 2026-11-19 build `catbin_v1_bf00bde7abbc`)

**Human labels only.** A row is used only if `labels JOIN tasks` gives `labels.label_source =
'human'` and `task_type = 'crop_label'` in both tables. No other column is read as a label:
not `llm_verdict`, `siglip_*`, `priority`, triage or any model output. The `admin` annotator
would count as human, but none is present. In total there are 16,625 rows from 7 annotators
(newest label 2026-10-14T18:11:38): dog 5,374, not_animal 4,893, cat 4,754, unsure 1,254 and
other_animal 350.

**Classes.** cat maps to `cat`. dog, not_animal and other_animal map to `not_cat`. unsure is
dropped (1,254 rows).

**Box.** The box is `labels.crop_box` when a person redrew it (98 rows), otherwise
`tasks.x1..y2`, the gen-1 **dog**-detector proposal in source pixels.

**Framing and decode = gate_store's; the encoding is not.** `cut_crops.py` runs under the
`cv2_python` interpreter (the dogdet env, Pillow 11.1.0, libjpeg-turbo 6.2), which is also the
env the cat gate's gate_store will decode with. The steps:
- decode: `Image.open(BytesIO(raw)); load(); convert('RGB')` if the mode is not RGB.
  - There is no EXIF transpose (PIL never applies it, and gate_store does not call it). All
    14,880 labelled frames have orientation none (14,856) or 1 (24); the build FAILS on any
    other value, and the check asserts it from every frame header.
  - There is no reduced decode, so the frame stays at full resolution.
- cut, copied verbatim from `gate_store.cut_crops` (dog repo `tools/detect/gate_store.py:556`,
  constants at :117-118): box to float32 to `int()`; pad `int(0.12*max(w,h)) + 4` on every
  side; clip to the frame; skip if a side is under `MIN_SIDE = 8`; `im.crop()`, never resized.
- save: `crop.save(tmp, 'JPEG', quality=95)` (Pillow default 4:2:0 chroma), then `os.replace`.
  This is the dog crop builder's call (`crop_sources.py:151` `JPEG_Q = 95`, used at `:1419`).

So the files hold **the same pixels as production's crop before encoding**, then a JPEG q95
4:2:0 round trip that production never does (audit: PSNR ~46 dB vs gate_store's in-memory
crop; with the dogbin model as a stand-in, 2 of 160 verdicts flipped at 0.5). That is why
scoring uses in-memory crops as the primary input (below). And the **boxes are dog-detector
proposals (or human redraws), not catdet boxes**: production will feed catdet_v1 boxes. The
audit matched 849 gate crops to catdet_v1 detections: median IoU 0.88 (cat) / 0.86 (not_cat),
width and height ratios 0.99-1.00, so the pad rule gives the same framing scale; only the
population of negatives differs (see the catdet-matched breakdown).

Parity: 40 of 40 random crops were byte-identical to the dog repo's own `gate_store._cut`
(read_frame, decode, cut_crops) run on the same frame and box in the dogdet env, then saved
at q95 (one-off test, 2026-11-18). **Drift guard:** the build records the sha256 of the
source of gate_store's `cut_crops`, `cut_crops_rects`, `_cut` and `read_frame`, its
`PAD_FRAC/PAD_PX/MIN_SIDE` values, and the env's Pillow/libjpeg; it also execs the dog file's
own `cut_crops_rects` alone and requires it to equal `cut_rect` on 2,000 boxes.
`gate_store_unchanged` FAILS if any of that changes.

**Frame validity.** 1 frame was dropped because its decoded size is more than 1% off
tasks.width/height (585688145745443, stored transposed, no EXIF tag). 0 frames were
unreadable. 0 boxes fell under MIN_SIDE. 0 rows lacked a ga_meta creator or had a ga_meta
sequence different from tasks.seq. Two frames over PIL's decompression-bomb warning size
(91 Mpx) decode with a warning, as in gate_store.

**One box, one crop.** On a frame, boxes overlapping at IoU >= 0.5 are one box (the dog
`crop_sources.LS_IOU` and `dedup_rows` step 1). The clustering runs over the live rows **and
the unsure rows**:
- a cluster holding an unsure verdict drops its other members as `same_box_unsure`: a
  recorded human doubt about that very object (141 clusters, 196 crops: 56 cat, 140 not_cat);
- otherwise agreeing labels keep one crop: a redraw first, then sha256(0:cand_id) (1,287
  dropped: 483 cat, 804 not_cat);
- disagreeing labels drop all members (34 clusters, 84 crops);
- byte-identical crops are handled the same way: 15 duplicates dropped, 0 conflicts.

**Groups.** Union-find runs over **all 14,880 labelled frames**, not only the frames that keep
a crop. catdet's recipe and constants:
- sequence;
- byte-identical source sha256 (2 unions);
- dHash-64 <= 4 confirmed by 256-bit dHash <= 26 on the 1280 copy (2,470 pairs, 35 unions);
- capture twins, same creator <= 60 s and <= 30 m (6,855 pairs, 83 unions);
- co-captures, different creators <= 2 s and <= 30 m (18 pairs, 11 unions);
- dedup_map (0 unions).

Gate-local edges (in `catgate_common`, so catdet_v1 stays as built), each closing a train/val
leak the audit found:
- **time-zone co-captures**: different creators, both geotagged, <= 30 m, |dt| <= 50 h and dt
  within 2 s of a multiple of 15 min. One capture uploaded under two accounts whose clocks
  differ by a time-zone offset (seen at 6, 7, 8, 11 and 24 h). 55 pairs (37 with a non-zero
  offset), 7 unions. They also link creators, like co-captures;
- **revisits**: the same creator, both geotagged, <= 10 m and <= 10 min apart (outside the
  60 s twin window, in another sequence). 4,770 pairs, 7 new unions.

Crop edges: byte-identical crops (15 pairs, 0 new unions), crop dHash-64 <= 4 confirmed by
crop dHash-256 <= 26 (599 pairs, 87 unions), and **crop dHash-64 <= 4 unconfirmed when both
frames share a creator** (1,875 pairs, 71 unions). The last one catches a fixed camera-rig
artifact of creator 104740425095586 that the detector proposed in 137 sequences; the
256-bit confirmation (calibrated on whole frames) hid it. All 15,371 cut crops take part,
dropped ones included.

Frame hashes come from catdet's own 1280 copies where catdet decoded the frame (7,087 frames).
The other 7,793 frames were decoded the same way with catdet's `decode_frames.py`. The result
is 10,491 groups; the largest has 262 frames (that rig artifact).

**Splits are consistent with catdet**, so detector + gate can be scored end to end on catdet
test frames without leakage.
- **test** = every crop of a reserved catdet test creator (`catdet_test_v1.json`, sha
  5beb29d2…, read only). There are 167 creators, all of them present.
- Other creators' crops in a group touching a reserved creator are dropped (0). Every crop of
  a creator linked to a reserved one by a co-capture or time-zone co-capture is dropped
  (creator 751661070726272, 3 crops).
- No catdet train/val frame sits in a group touching a reserved creator; the build fails if
  one does.
- Every crop of a catdet test frame with no crop-level drop is in gate test (asserted). One
  catdet test frame, 640142643888450, has no gate crop: its only crop is a byte-duplicate of
  another crop.
- A group holding a catdet val frame goes to val. One holding a catdet train frame goes to
  train. **3 groups held both** and were dropped whole: **275 crops** (16 cat, 259 not_cat):
  - the rig-artifact group of creator 104740425095586 (264 crops, 261 not_animal), joined by
    the same-creator crop edge;
  - a time-zone co-capture of creators 102223588690406 / 1335564541602820 (3 cat crops);
  - a capture-twin chain of creator 103853795191073 through frames catdet never held
    (14 crops).

  So catdet_v1 itself has small train/val links. Two of them are not frame near-duplicates:
  the rig artifact is a crop-level link, and the twin chain runs through frames catdet never
  held. The time-zone co-capture is a real same-moment link between catdet train and val
  frames. **When detector + gate are scored end to end on catdet val, exclude the catdet val
  frames of these three groups** (`build_report.groups.catdet_split_conflict_group_ids`).
- No catdet val/test frame gives a train crop, no catdet train/test frame gives a val crop,
  and no catdet train/val frame gives (or shares a group with) a test crop (asserted).
- **Cap:** at most **3** crops per (sequence, class) in train and val, kept in sha256(0:cand_id)
  order. Source: `rebuild_crop_dataset.py:2418 --max-per-sequence default=3`, which equals
  `build_dataset.py:165 FAMILIES['dogbin']`. This dropped 1,129 crops (360 cat, 769 not_cat).
  **Test is not capped** (up to 13 per sequence/label); evaluation uses a creator-clustered
  bootstrap.
- The unconstrained groups go to val in sha256(0:group) order until val holds 15% of their
  cats AND 15% of their not_cats. Their totals were 211 cats and 6,044 not_cats (target 31.6 /
  906.6, got 33 / 907). The rest go to train. So **val cats come mostly from catdet-val groups
  (441 of 474), val not_cats mostly from the unconstrained fill (907 of 1,075).**
  - **Overall val share of train+val: cat 14.4%, not_cat 14.9%.**

| split | crops | cat | not_cat (dog / not_animal / other_animal) | frames | sequences | creators | pano share | cat short side px (min,q1,med,q3,max) | not_cat short side |
|---|---:|---:|---|---:|---:|---:|---:|---|---|
| train | 8,946 | 2,813 | 6,133 (3,259 / 2,632 / 242) | 8,868 | 7,097 | 1,091 | 0.40 | 28, 91, 125, 176, 947 | 18, 64, 88, 128, 1509 |
| val | 1,549 | 474 | 1,075 (592 / 452 / 31) | 1,535 | 1,239 | 380 | 0.41 | 36, 87, 122, 174, 634 | 22, 68, 91, 130, 882 |
| test | 1,886 | 497 | 1,389 (908 / 439 / 42) | 1,870 | 1,516 | 167 | 0.54 | 25, 78, 109, 163, 668 | 22, 60, 83, 115, 464 |

All 16,625 rows are accounted for. 12,381 are included. 4,244 are dropped:
- same_box_duplicate 1,287;
- unsure 1,254;
- cap_per_sequence_class 1,129;
- catdet_split_conflict 275;
- same_box_unsure 196;
- same_box_label_conflict 84;
- same_bytes_duplicate 15;
- co_capture_linked_creator 3;
- frame_size_mismatch 1.

**Test changed once, before any training.** The 2026-11-18 build `catbin_v1_04e8e42ee707`
had 1,906 test crops (500 cat / 1,406 not_cat). The `same_box_unsure` rule removed exactly
20 of them (3 cat; 17 not_cat = 11 dog + 6 not_animal) and added none: 1,886 (497 / 1,389).
The reservation was rewritten once with `--replace-test`. The new edges did not move any
test crop.

**Rebuild.** `--replace` builds into temp dirs and swaps them in only after the plan checks and
the on-disk verify pass. Any failure removes the temp output. The crop cache makes a rebuild
skip the frame reads.

The reservation is written once. A rebuild that produces the same test set leaves the file
untouched; with the same crop cache, the test files are byte-identical. A different test set
is refused unless `--replace-test` is given. **Any relabel of a manifest row in labels.sqlite
requires a `--replace` rebuild before training**: `label_agrees_with_db` and
`manifest_covers_human_rows` FAIL with "rebuild with --replace". New labels made after the
build only WARN.

### Label provenance caveats
- **Model-anchored humans.** The single-crop review page showed an advisory panel with SigLIP
  and LLM scores (`dashboard/catreview/static/crop_review.js` renderAdvisory). Every label is
  a human decision, but agreement with test labels is agreement with humans who could see a
  model's opinion.
- **The labelled pool was chosen by models.** By `tasks.source_pool`, the included crops are
  nondog_gate 9,403 / triage_cat 2,734 / hard_negatives 139 / other_animals 105. So test
  not_cats are a sample of what the dog gate and the SigLIP/LLM triage sent to review. They
  are **not** a sample of cat-detector false positives. Test is broken down by source_pool,
  and the catdet-matched subset is reported.
- **Annotator and class are confounded.** Most test cats come from three annotators (404 of
  497) and most test not_cats from three others (1,240 of 1,389).
- **Crop-only ambiguity.** A visual audit of seeded contact sheets found no confirmed
  cat/not_cat mislabel. About 3-5% of not_cat crops can only be resolved with context (a
  leash, a walker, other dogs nearby), and about 1-4% look plausibly cross-class on the crop
  alone. Annotators used the context or frame view 4,293 times. Treat that rate as a ceiling
  on what a crop classifier can agree with. Look-alikes to inspect if test errors cluster:
  dog 974249841933042_1, 807173201735577_0, 1321833768739044_0, 661988141898917_0,
  911264657405037_1, 1173763078133942_1, 1820594101632960_0; cat 1014836790111459_0.
  (Some may now sit in no split.)
- **Size shortcut.** The <=64 px short-side band holds 8% of train cats but 25% of train
  not_cats, and 12% of test cats vs 29% of test not_cats. A model can learn "small means
  not_cat", which is exactly the small-street-dog / small-cat regime the gate exists for.
  The <=64 band is a named secondary endpoint.

### Evaluation notes and PRE-REGISTERED scoring (fixed before any model is trained)
- **Val is in-distribution.** 282 of the 380 val creators are also train creators, so the split
  is by group, not by uploader. Val numbers will read high (it chooses best.pt and the
  threshold). Quote generalisation **only from test**.
- **Test is skewed and uncapped.** It has more panoramas (54% vs 40%) and smaller crops, and
  one creator holds 30.1% of test crops. Every interval is a creator-clustered bootstrap.
- **Weights:** `best.pt`, the epoch with the best val top-1, as the dog-bin gate was promoted.
- **Inference path (fixed):** p(cat) = `probs[0]` of `YOLO(best.pt).predict(imgsz=640,
  batch=32)`. 640 is the checkpoint's train imgsz, and both are asserted, as is
  `names == {0: cat, 1: not_cat}`. The transform must be ultralytics' Resize(short side
  640) -> CenterCrop(640) -> ToTensor -> Normalize, the only chain `gate_store.classify_spec`
  accepts. Never the 224 default (the dog repo's "gate 224 bug").
  - **Primary input:** the crop re-cut **in memory** from the source frame by gate_store's
    decode + cut_crops, never JPEG-encoded. This is what production hands the model.
  - **Secondary input:** the catbin JPEG q95 files, what ultralytics val reads. Both are
    reported, with their disagreement.
  - `score_catgate.py` + `predict_catgate.py` implement exactly this.
- **Threshold:** a crop is called cat iff p >= t. `t_val` maximises **val** balanced
  accuracy on in-memory p(cat). The candidates are the sorted unique val p values plus 0.5;
  ties go to the candidate closest to 0.5, then the smaller one. `t_val` is written to
  `<run>.val_eval/threshold.json` before test is opened. t = 0.5 is reported too.
- **Test is scored ONCE.** `score_catgate.py --split test` refuses unless the val threshold
  exists, and refuses if `<run>.test_eval/` already exists; val refuses after that too.
- **Metrics:** balanced accuracy, cat recall, not_cat rejection (specificity), dog rejection
  (not_cat crops labelled dog, the reason the gate exists), ROC AUC (Mann-Whitney, ties count
  one half).
- **CIs:** 95% percentile bootstrap (2.5 / 97.5) over creators resampled with replacement,
  2,000 draws, `numpy.random.default_rng(0)`. The thresholds are held fixed inside every draw;
  draws missing a class are skipped and counted.
- **Endpoints:**
  - **primary:** test balanced accuracy at `t_val` on in-memory crops, with CI;
  - **secondary:** test dog rejection at `t_val`, and test cat recall at `t_val` in the <=64 px
    band;
  - **reference baseline:** no gate (every detection passes: cat recall 1, rejection 0,
    balanced accuracy 0.5).
- **Breakdowns (test, with CIs):**
  - size band by crop short side (dog SIZE_BANDS `<=64, 64-96, 96-128, 128-192, >192`);
  - aspect band, long/short `<=4/3, 4/3-2, >2` (at the audit, aspect > 2 was 0.4% of cats but
    9.6% of not_cats, and CenterCrop keeps only the middle of a long crop);
  - `tasks.source_pool`;
  - continent, iso3 mapped by the modal continent in `data/meta/pts_country.parquet`;
  - **catdet-matched**: test crops on catdet test frames whose box a catdet_v1 last.pt
    detection at conf >= 0.25 overlaps at IoU >= 0.5. This uses the saved
    `models/runs/catdet_v1_20261118.test_eval/pred/last_test.jsonl`, scaled from the 1280
    copy to source pixels. These are the negatives production will actually see.

  A band's balanced accuracy or AUC is reported only with >= 30 cats AND >= 30 not_cats. A
  one-class rate is reported only with >= 30 of that class.
- **End to end (detector + gate)** is scored only on catdet test frames, which are all in
  gate test:
  - run catdet_v1 on them;
  - match each detection at IoU >= 0.5 to a labelled box to take its human label, and report
    unmatched detections separately (they have no human label);
  - cut the matched detections with gate_store (catdet boxes, not the dog boxes) and score
    the gate's verdicts by the rules above.

  For end to end on catdet **val**, exclude the frames of the 3 catdet conflict groups.

### What check_catgate.py asserts (29 checks)
- `split_layout`: catbin_v1 has only train/val with cat/not_cat, and the test dir is outside
  it. The walk uses followlinks, as torchvision's ImageFolder does, so a symlinked dir or a
  dir below a class dir FAILS; so does any non-regular file or stray file. Ultralytics'
  `train.cache` and `val.cache` are allowed.
- `files_match_manifest`, both ways, including test manifest == dataset manifest test rows.
- `manifest_covers_human_rows`:
  - the manifest == the human rows labelled up to the build's recorded
    `labels_max_labeled_at`, and their digest == the recorded one;
  - a manifest row relabelled since then FAILS ("rebuild with --replace");
  - newer rows only WARN.
- `provenance_human_only`, `label_agrees_with_db`, `class_folder_equals_label`, `no_unsure`:
  re-read from labels.sqlite (read-only URI, `--labels-db` for a copy), not from the manifest.
- `crop_bytes_match_manifest`: sha256 and both dHashes.
- `images_open_clean`: RGB JPEG, no EXIF orientation, size == manifest.
- `source_frames_unrotated`: every labelled frame's header has EXIF orientation none or 1.
- `min_side_and_rect`: the rectangle is recomputed from the DB box and the **source header's**
  size with an independent copy of the rule.
- `framing_recut`, full mode: **every included crop** (all 12,381) is re-cut from its source
  frame by `recut_check.py` with the DB box, and the JPEG bytes must be identical. Quick
  mode prints SKIP.
- `drop_reasons_rederived`: every crop-level drop reason is re-derived from the DB, frame
  headers, ga_meta and crop bytes, never read from the manifest: unsure, bad/degenerate box,
  unreadable or size-mismatched frame, MIN_SIDE, creator/sequence, same box (with unsure),
  same bytes, and which member is kept. Both directions are checked.
- `no_straddle`: image_id, tasks seq, ga_meta seq and manifest group.
- `groups_recomputed_disjoint`: a fresh union-find over all 14,880 labelled frames with every
  edge above. The time-zone and revisit rules are the check's own implementations (spatial
  grid / per-creator buckets), not the build's.
- `frame_sources_unchanged`, full mode: every source JPEG re-hashed == manifest (SKIP in quick).
- `test_creators_reserved`: groups touching reserved creators, creators linked by co-captures
  or time-zone co-captures, and "every reserved-creator crop with no re-derived crop-level drop
  is in test".
- `catdet_consistency`: train, val **and test** against the catdet splits of their recomputed
  group. Test crops on, or grouped with, catdet train/val frames FAIL.
- `crop_hash_disjoint`:
  - every included crop sha256 is unique (also within a split);
  - no confirmed crop dHash pair crosses splits;
  - no same-creator unconfirmed dHash-64 <= 4 pair crosses splits;
  - cross-creator unconfirmed pairs only WARN.
- `frame_hash_disjoint`, `no_capture_twin_across_splits`, `no_co_capture_across_splits`,
  `no_tz_co_capture_across_splits`, `no_revisit_across_splits`, `dedup_map_disjoint`.
- `cap_per_sequence_class`.
- `counts_equal`: disk == manifest == report, drop reasons, manifest sha256s.
- `reservation_matches`: every field equals what the test files say, including kind, rule,
  creators (all catdet-reserved) and the exact crop_sha256 key set. The file's sha256 must
  equal the one pinned in build_report. A mode other than 444 WARNs.
- `gate_store_unchanged`: the dog repo's gate_store source, its constants and the env's
  Pillow/libjpeg equal what the build recorded.

The summary line counts ok, skipped and failed checks separately.

`selftest_check.py` forges most mutations *consistently*: it rewrites the test manifest, the
report counts and sha256s, the reservation and its pinned sha256, so only the target check
can object. Each mutation must turn its target(s) to FAIL, and most also name a fragment the
target's FAIL line must contain. The cases include:
- DB mutations on a sqlite backup of labels.sqlite: source/task_type changed, relabels
  before/after the build, row deleted, crop_box added, a frame re-pointed to an EXIF-rotated
  copy;
- a catdet manifest copy with a test frame made catdet-train;
- a gate_store.py copy with one pixel more padding;
- one **full-mode** case that names nothing: a blurred train crop plus a forged frame sha256.

It runs in `data/.catgate_selftest_tmp/`, outside data/gate. As a guard, every real dataset
file is re-hashed before and after the run.

## Training (not run)

`train_catgate.py` prints the command. It first refuses unless:
- `check_catgate.py` passes in **full** mode (`--quick-check` to gate on quick mode; the
  printed header says which);
- the classifier weights' sha256 equals the pin.

The recipe is the promoted dog-bin run `dogbin_20261114_06c6b6_20261114-1130/args.yaml`:
- `yolo26x-cls.pt` (`cls_weights` in catgate_local.json);
- imgsz 640, epochs 500, patience 100, batch 16;
- optimizer auto, which resolves to **MuSGD** (lr0 0.01, momentum 0.9) at this length, as for
  dogbin_20261114;
- seed 0, deterministic, amp, workers 8;
- data = `data/gate/catbin_v1`;
- project = absolute `models/runs`, name `catbin_v1_<date>`;
- `COMET_PROJECT_NAME=cat-bin`, under the dogdet env with ultralytics 8.4.115.

**Needs ~12 GB free VRAM** (11.7 GB measured at batch 16 on the 16 GB card): check nvidia-smi
first, and do not run it alongside a gate_store sweep or hidden_cats. As with catdet, the
printed line starts with `test ! -e <run>` and copies `build_report.json` to
`<run>.catbin_build_report.json`. If the launch dies before epoch 1, delete that file and the
empty run dir, or pick a new `--name`. The Comet key is read by the shell line and never
printed. Classes: 0 = cat, 1 = not_cat.


**Pre-registration amendment, 2026-11-19, before val or test was scored:** the catdet-matched subset uses catdet `last.pt` test predictions (`last_test.jsonl`), not `best.pt`: `last.pt` is catdet's pre-registered checkpoint (tools/catdet README). Nothing else changed.

## Later versions and retraining the DINOv3 gate

`catbin_vN` follows catdet's version (`CAT_DATASET_VERSION`, see the catdet README) and is
built on `catdet_vN`'s manifest. `tools/catdet/build_version.py` builds and checks both.

- **Test set.** It is still the crops of the frozen `catdet_test_v1.json` creators. The crop
  list itself is per version: `catbin_test_vN.json`, written once, because a later version also
  holds the reserved creators' newly labelled crops.
- **Shared caches.** The crop cache `catbin_crops_v1` and the frame cache `catbin_frames_v1` are
  used by every version.

`train_catgate_dino.py` trains the production recipe on one version:

```
CAT_DATASET_VERSION=2 $mp14 tools/catgate/train_catgate_dino.py [--name catgate_v2_YYYYMMDD] [--dry-run]
```

- **Model work.** It runs `cv/dino_ft.py --save-model` under `dino_python`, with LD_LIBRARY_PATH
  unset. The recipe is the CV's `dino_gate`: gate-framed crops from `catbin_crops_v1`, 12 epochs.
- **Roles.** catbin_vN train is train, catbin_vN val is the inner val (it chooses the epoch and the
  threshold), and catbin_test_vN is test.
- **Before it runs.** It first runs `check_catgate.py --quick` and needs ~7.5 GB of free GPU memory.
- **Outputs.** It writes `models/runs/<name>/{dino/,threshold.json,metrics.json}` and
  `<name>.catbin_build_report.json`. `dino/` is the layout `catgate_vit.load` and
  `predict_catgate_vit.py` read.
- **Checked.** Replaying the production final fit's `oof.jsonl` through its post-processing
  reproduces t = 0.538 and test BA 0.945.
- **Caveat on v1 numbers.** For catbin_v1 the test set was already read during model selection,
  so a v1 test number is secondary.

## Production model: DINOv3 (chosen by the CV, 2026-11-20)

The creator-grouped CV (`tools/catgate/cv/`, pre-registered) replaced the YOLO gate. The
DINOv3 ViT-L/16 fine-tune on gate-framed crops (`dino_gate`) had pooled out-of-fold balanced
accuracy 0.950 against YOLO's 0.891. The paired difference was +0.059, with a component
bootstrap 95% CI of [+0.043, +0.066]; it was better in all 5 folds. The pad050 arm tied with
it (0.953, CI of the difference [-0.001, +0.009]); inner val chose `dino_gate`. The ensemble
did not beat it (-0.009).

- **Model:** `models/runs/catgate_cv_v1/dino_gate/final/dino/` (config.json, trainable.pt,
  parity.json). It is the whole-pool refit; inner val chose epoch 2.
- **Threshold:** `models/runs/catgate_cv_v1/dino_gate/final/threshold.json`, t = 0.538 (max
  inner-val BA).
- **Code:**
  - `catgate_vit.py` is the production path. It is a port of the dog repo's `leash_vit.py`
    with gate framing: gate_store decode, the cut_crops rectangle, a JPEG q95 round trip, a
    letterbox to 448, and batches of exactly 32.
  - `predict_catgate_vit.py MODEL_DIR JOBS.json OUT.jsonl` scores detector boxes. It runs under
    `dino_python` with `LD_LIBRARY_PATH` unset. It refuses to run unless parity.json's 64 crops,
    re-cut from their frames, reproduce the fit-time p.
  - `frame_moves.py` finds a frame the 2026 drive reorganisation moved. parity.json keeps the
    paths its frames had at fit time, and 25 of the 64 are on a new drive now. `catgate_vit`
    reads a frame from its recorded path and, when that is gone, from where the dog repo's table
    of moves (`tools/photo_moves.py` there) says its cell went. With no table it changes nothing.
- **Verified:**
  - parity: max |dp| 0;
  - all 1,886 catbin test crops re-cut from frames reproduce the fit's test p bit for bit;
  - 0 crop errors on catdet detections.
- **Test (SECONDARY, contaminated; the test set had already been read).** At t = 0.538, BA was
  0.945 [0.926, 0.961] vs YOLO 0.884. The paired difference was +0.061 [+0.044, +0.074]:
  - AUC 0.985 vs 0.954;
  - dog rejection 0.931 vs 0.856;
  - cat recall at <=64 px 0.902 vs 0.787.

  Files: `final.test_eval/score_final.*`.
- **End to end on catdet test frames** (catdet last.pt plus the gate; secondary). Files:
  `final.test_eval/e2e/`.

  | | precision | recall | F1 | dog-frame false alarm | cats lost to the gate |
  |---|---|---|---|---|---|
  | no gate | 0.894 | 0.871 | 0.882 | 39% | – |
  | YOLO gate | 0.957 | 0.806 | 0.875 | 9% | 29 (23% at <=64 px) |
  | DINOv3 gate | 0.979 | 0.847 | 0.908 | 1.3% | 11 (10% at <=64 px) |

  The change in F1 from adding the DINOv3 gate has a creator-bootstrap CI of
  [+0.003, +0.058]; the YOLO gate's did not clear 0.
- **Caveat:** the pool was preselected by SigLIP (score >= 0.2), so the comparison is
  range-restricted.
- **Cost:** about 4 GB of GPU memory at batch 32, and about 75 ms a crop including the cut.
