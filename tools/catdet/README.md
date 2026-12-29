# tools/catdet: the gen-1 cat detector dataset

A one-class (`cat`) YOLO detector dataset built from the cat project's **human**
labels, the way the dog detector (`street_dogs_mp_crucial/tools/detect`) was
built, plus the two fixes the dog build lacked: hash/near-duplicate grouping
across splits, and same-uploader capture-twin grouping.

Nothing here edits the dashboard, the labels database or any existing file.
All outputs are new files under `data/detect/catdet_*` and `data/hidden_cats/`
(both gitignored with the rest of `data/`).

## Run order

```
mp14=<mp14 python>
$mp14 tools/catdet/reserve_test.py        # 1. test reservation, written once
$mp14 tools/catdet/hidden_cats.py         # 2. COCO hidden-cat screen (spawns the GPU worker)
$mp14 tools/catdet/build_catdet.py        # 3. decode, group, split, write (--replace to rebuild)
$mp14 tools/catdet/check_catdet.py        # 4. 20 named checks, exit 1 on any FAIL (~20 s)
$mp14 tools/catdet/selftest_check.py      # 5. mutation test of the checker (40 cases, ~3 min)
$mp14 tools/catdet/train_catdet.py        # 6. PRINTS the training command; never runs it
```

## Later versions (v2, v3, ...)

`catdet_v1` is frozen: it is what `catdet_v1_20261118` was trained on, and
`build_catdet.py` refuses to build v1 from labels that differ from the
reservation's. To train on the labels as they are now, build a new version:

```
$mp14 tools/catdet/build_version.py --plan-only   # how many frames need the GPU screen
$mp14 tools/catdet/build_version.py               # next free version: screen, build, check (detector + gate)
CAT_DATASET_VERSION=2 $mp14 tools/catdet/train_catdet.py          # print the run, or
CAT_DATASET_VERSION=2 $mp14 tools/catdet/train_catdet.py --run    # run it here
```

The dashboard starts none of these. Its Training tab and the build button on its
Datasets tab were removed on 2026-12-27; the Datasets tab lists every set built,
with the stages that built it (`docs/dashboard.md`, "The training sets").

- Every script reads `CAT_DATASET_VERSION` (default 1) through `catdet_common.VERSION`:
  `catdet_vN`, `catdet_test_vN`, and for N > 1 `data/hidden_cats/flagged_vN.json` +
  `screen_raw_vN.jsonl`. v1 keeps its original file names.
- **Same test creators.** Every version uses the v1 reservation,
  `catdet_test_v1.json`. The reserved creators' newly labelled frames join test,
  and new creators go to train/val.
- **Shared cache.** `catdet_cache_v1` holds the 1280 copies, which depend only on the source frame.
- **Hidden-cat screen reuse.** `hidden_cats.py` seeds the version's raw file with every earlier screen's
  detections made with the same parameters (weights sha256, tiles, conf, ...). Only frames never
  screened go to the GPU. With nothing new, the GPU environment is never started. Flags are always
  recomputed against the current boxes.
- **Never rebuilt.** `build_version.py` refuses a version whose directories exist. It records each
  step's exit code in `data/detect/catdet_vN.pipeline.json`.
- **Run names.** `train_catdet.py --run` runs the printed recipe under `gpu_python` and prints
  `PROGRESS <done> <total> epochs`. It reads the Comet key from the env file straight into the
  child's environment, never into argv or the log. The default name is `catdet_vN_<date>`.

Machine-specific paths live in the gitignored `data/detect/catdet_local.json`:

```json
{"cv2_python": "...", "gpu_python": "...", "coco_weights": ".../yolo26x.pt",
 "coco_weights_sha256": "...", "comet_env_file": ".../.env",
 "ultralytics_version": "8.4.115", "gpu_memory_fraction": 0.40}
```

The code holds no absolute paths: the repo root comes from `__file__`, data
directories from the attributes of `dashboard/catreview/config.py` that are
COMMITTED (`data_dir`, `db_path`, `queue_dir`; `data/detect`, `models/runs` and
`data/train/ultralytics` are derived in `catdet_common.py`), frame paths from
`tasks.frame_path` in labels.sqlite.

`dashboard/catreview/detect_build.py` is uncommitted work of another effort, so
it is **not imported**: its duplicate-merge rule (`iou`, `iomin`, `same_object`,
`_median`, `merge_frame`) and unreviewed-proposal scan (`unreviewed_frames`) are
copied into `catdet_common.py`. On 2026-11-18 the copy gave the same result as
the original on all 14,880 labelled frames (0 differ). `build_report.json`
records that file's sha256 under `provenance`, with the sha256 of every catdet
script and of `det_gate_pool`.

## Files

| file | env | what it does |
|---|---|---|
| `catdet_common.py` | mp14 | paths/config, human-label loading, frame eligibility, SOF header, dHash, capture twins, seeded order |
| `reserve_test.py` | mp14 | draws the test uploaders, writes `data/detect/catdet_test_v1.json` with open mode `x` (refuses to overwrite), chmod 444 |
| `hidden_cats.py` | mp14 + GPU worker | plans the frames, runs the COCO screen in the GPU env, writes `data/hidden_cats/flagged.json` |
| `decode_frames.py` | cv2 env | the dog sweep's decode, writes the 1280 copies (called by the build) |
| `redecode_check.py` | cv2 env | re-decodes every source the sweep's way and returns the PSNR against the written copy (called by the check in full mode) |
| `build_catdet.py` | mp14 | groups, splits, backgrounds, writes the dataset and `build_report.json` |
| `check_catdet.py` | mp14 | the pre-training checks |
| `selftest_check.py` | mp14 | breaks each invariant in a hard-linked temp copy and proves the check fails |
| `train_catdet.py` | mp14 | prints the training command |
| `build_catdet_tiles.py` | mp14 | the two-class tile dataset `catdet_tiles_v2` and the frozen tests `catdet_tests_v2`, for training on a rented GPU |
| `selftest_tiles.py` | mp14 | the tile build's rules on made-up frames |
| `cloud/` | this PC + rented machine | recipe, trial rung, scorer and machine scripts for the rented GPU: see `cloud/README.md` |
| `board/` | this PC | the page that follows the rented machine: see `board/README.md` |

`catdet_tiles_v2` is a different dataset from what `build_version.py` would
call version 2: it is cut at full resolution (tiles and whole frames), holds
a dog class beside the cat class, and uses frames with unsure or unreviewed
boxes wherever a view can avoid them, instead of leaving the frame out. It is
not trained on this PC.

## Decisions and rules (with the numbers of the 2026-11-18 build)

**One class, `cat`.** Dogs, other animals and `not_animal` regions get no box; they are background.

**Human labels only.** A box comes only from a `labels` row with `label_source='human'` and label
`cat`. The box is `tasks.x1..y2` on the full source frame, or `labels.crop_box` where a person redrew it.
Nothing is taken from SigLIP, the LLM, gate `p_dog`, `det_conf`, `priority`, `automated_*.parquet` or
`bootstrap_v1`, and none of them decides membership. Every box in `boxes.parquet` lists the task ids
(`cand_id`) it was merged from.

**Frame eligibility** follows the review dashboard's own rules (`detect_build`). These are the counts:
- 16,625 human rows on 14,880 frames.
- 3,230 frames dropped because a gen-1 proposal in `det_gate_pool` was never reviewed (6,333 such proposals).
- 950 dropped for an `unsure` verdict and 26 for reviewer disagreement.
- Duplicate proposals on one animal are merged when IoU >= 0.5 or containment >= 0.8.
- 4 frames dropped because the long side is under 1280 (the sweep never upscales).
- The rotated frame 585688145745443 is on an explicit drop list. It is already excluded for unreviewed proposals.
- 0 frames had a decoded (SOF) size more than 1% off the recorded size, and 0 boxes needed clipping.
- Result: **10,670 eligible frames, 3,769 with cats holding 3,809 cats, and 6,901 frames with no cat.**

**Box rule (catdet's, on top of the merge).** `detect_build` takes the per-edge median of a merged
group. A group can be merged only because a tight box sits at containment >= 0.8 inside one or two wide
dog-detector boxes, and then the median holds the cat plus about as much empty road (review of
2026-11-18: 34 written boxes, 8 with IoU < 0.5 against the tight box). So, per group:
- a redrawn box wins; of several redraws, the one with the latest `labeled_at` (3 groups had two);
- one row: its box (3,532 of 3,809 eligible cat boxes);
- all members pairwise IoU >= 0.5: the per-edge median (204);
- otherwise the smallest box, if every member contains it at >= 0.8 (37 eligible, 34 written);
  if not, the frame is dropped (0 frames).

The eligibility counts above are the reservation's and are computed before this rule, so the
reservation check still holds; the rule dropped no frame. The hidden-cat flags are re-derived against the
final boxes from the screen's raw detections (`screen_raw.jsonl`): 0 extra frames.

**Test set = whole uploaders, reserved first.** `reserve_test.py` uses seed 20261118 and only draws
creators with 1-20 usable cats. That is 486 of the 513 creators with cats; the largest creator has 911.
Creators are taken in sha256(seed:creator) order until the reserved cats reach round(0.12 × 3,809) = 457.
- Drawn: **167 creators, 460 cats, 1,403 frames.**
- `catdet_test_v1.json` was written with open mode `x` and chmod 444. sha256 `5beb29d2…2241`.

**Hidden-cat screen** (`hidden_cats.py`, the dog `hidden_dogs` screen pointed at COCO class 15):
- Model: stock `yolo26x.pt`, sha256 `9fdd44a3…3e92`, the same file the dog project used.
- Passes: the whole frame plus native 1280 tiles with 12.5% overlap, fp16, conf >= 0.5, NMS 0.5 and
  the drop-if-inside merge. Frames are read with `IMREAD_IGNORE_ORIENTATION`.
- A detection with IoU < 0.3 to every human cat box flags the frame.
- Screened: all 3,769 cat frames, plus background candidates (<= 2 per sequence). These were all 918 from the
  test creators and a seeded 2,400 of the other 5,166, which is about 2.5× what the build needs.
- **135 flagged:** 82 cat frames (2.2%) and 53 background candidates (1.6%). All are dropped.
- By eye, about 9 of 16 sampled flags are real cats; the rest are a dog, a pole and a bag. Dropping is the conservative choice.
- Run time: 2,191 s on the RTX 5080 at 40% memory.

**Decode = the dog sweep's.** `decode_frames.py` follows `engine.decode_into`:
- read the SOF size;
- decode with `IMREAD_REDUCED_COLOR_r`, using the largest r in 8/4/2/1 that keeps the long side >= 1280,
  plus `IGNORE_ORIENTATION`;
- resize to a 1280 long side with `LetterBox(scaleup=False)` geometry and INTER_LINEAR.

The 114 pad is not written, because ultralytics adds the same pad. Copies are saved as JPEG q95.
Parity: 40 of 40 sampled frames were pixel-identical to the dog `engine.decode_into` output before JPEG
encoding. Boxes are mapped the sweep's way, `x * (wd/w0) * s`.

**Split.** Union-find groups join four things:
- the sequence;
- the source sha256 (2 pairs);
- confirmed near-duplicates on the 1280 copies: dHash-64 <= 4 **and** 256-bit dHash <= 26 (266 of the
  1,718 dHash-64 pairs confirmed, 20 unions; see "Near-duplicate rule" below);
- capture twins: same creator, <= 60 s and <= 30 m, or <= 10 s with no geo (2,828 pairs, 57 unions);
- co-captures: ANY two creators within 2 s and 30 m (8 pairs, 6 unions). One pair joined a reserved
  test creator (frame 579943255134685) and creator 751661070726272 (frame 1446233906617382, then in
  train): the same street, same second, 5.6 m apart, from two accounts. It looks like one rig uploading
  under two accounts.

`dedup_map` clusters are also joined (0 extra unions).

**Test closure: reserved creators only.** A group that touches a reserved creator puts that
creator's frames in test. Every other frame of the group is **dropped from all splits**.
- Dropped: 1 frame (1 cat), the co-capture frame 1446233906617382 of creator 751661070726272.
  Creators linked to a reserved creator by a co-capture count as the same uploader, so all their
  frames are dropped (that was its only frame).
- History: with the unconfirmed dHash-64 rule this closure dropped 361 frames (280 cats) from 56
  creators, because the hash chained unrelated dash-cam scenes into test groups. The confirmed rule
  (2026-11-18, build `catdet_v1_daa36f30250f`) returned 279 of those cats to train/val. The test
  directory is byte-identical between the two builds.
- The reservation file is unchanged. Test holds 163 of the 167 reserved creators; the other 4 lost
  every frame to the hidden-cat screen or the eligibility rules.

After the drop there are 5,367 groups; the largest has 24 frames (one sequence).
- Val takes the remaining groups in sha256(0:group) order until it holds 15% of the remaining cats
  (target 491.5, got 496) and 15% of the remaining background candidates.

**Backgrounds.** Zero-cat frames that passed the screen, in seeded order, at most 2 per sequence, until they
make up 20% of each split. No split fell short.

| split | frames | cats | cat frames | backgrounds | sequences | creators | pano frames / cats / bg | cat box sqrt-area px at 1280 (min, q1, med, q3, max) | <16 / <32 px |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| train | 3,448 | 2,781 | 2,758 | 690 (0.200) | 2,476 | 486 | 21.5% / 12.5% / 57.3% | 6.2, 22.3, 32.2, 46.2, 225.3 | 9.6% / 49.7% |
| val | 606 | 496 | 485 | 121 (0.200) | 413 | 133 | 24.3% / 16.7% / 54.5% | 8.5, 20.8, 29.8, 43.7, 187.9 | 12.3% / 54.6% |
| test | 554 | 443 | 443 | 111 (0.200) | 434 | 163 | 36.3% / 28.2% / 68.5% | 8.0, 17.8, 25.1, 39.8, 181.2 | 16.7% / 63.4% |

Test (`data/detect/catdet_test_v1`, never in `dataset.yaml`) is the reserved creators only. Its
backgrounds are drawn the same way (seeded, <= 2 per sequence, 0.20 share).

### Near-duplicate rule: dHash-64 <= 4 confirmed by 256-bit dHash <= 26

On whole street frames dHash-64 <= 4 alone is not specific: 1,083 of the 1,728 pairs among the 7,087
candidates link *different creators*, mostly dash-cam fisheye frames with similar sky and vignette.
A pair is therefore an edge only if the 256-bit (16x16) dHash of the same 1280 copy is within 26 bits.
How 26 was set (2026-11-18): every cross-sequence pair at 256-bit distance <= 48 was put side by
side (206 pairs) and looked at:
- 0-26: all true near-duplicates. These include 6 byte-different re-uploads across creators at
  distance 0, and same-creator re-drives of one spot at 12-26.
- 27 and above: every cross-creator pair viewed was an unrelated scene (27, 30, 31, 32, 33 ... 37).
- Distribution: same-sequence median 17, same-creator 57, cross-creator 63 (5th percentile 43).

Over-linking only costs a coarser val draw, so the cut sits at the top of the true-duplicate range. In
the final build the closest dHash-64 pair across splits is at 256-bit distance 44 (158 unconfirmed
cross-split pairs, 0 at <= 32).

### Evaluation notes
- **Val is in-distribution.** 93 of the 129 val creators of the first build were also train creators,
  holding 431 of its 454 cats, and the largest creator alone held 27.8% of val cats. The split is by
  group, not by uploader. `best.pt` and val mAP will therefore read high. Quote generalisation **only from
  the test set**.
- **Test is skewed.** It has more panoramas than train (36% of frames against 23%) and smaller cats
  (median 25 px against 32 px). By continent it is about 49% Europe and 25% Asia, against 15% Europe and
  58% Asia in train. Report test metrics overall **and per continent**.
- **Pre-register the weights you score** before looking at the test set. The dog project promoted
  `last.pt`. Here epochs = patience = 120, so `last.pt` is the fully annealed, mosaic-closed model;
  score `last.pt` and report `best.pt` as a secondary.
- **Export only with the dogdet env** (ultralytics 8.4.x), end2end, as the dog gen-2 engine was. The
  `yolo` env's ultralytics 8.3.165 drops YOLO26's SPPF residual and silently produces a different model.
- The dataset dir is rebuilt in place by `--replace`. `build_report.json` carries a `build_id`
  (`catdet_v1_<manifest sha256[:12]>`), and the printed training command copies it next to the run as
  `<run>.catdet_build_report.json`.

### What check_catdet.py asserts (20 checks)
image/label 1:1; single class 0; label line format; images open at 1280; **images match the manifest**
(size, written-file sha256, dHash and dHash-256, no EXIF orientation tag); **pixels match a fresh sweep decode** of the
source (full mode, PSNR >= 30 dB; 2026-11-18: min 34.4, median 42.9); **boxes trace to human rows**
(groups and all four coordinates re-derived from labels.sqlite with the box rule, label lines within 1 px
at 1280); no machine-only source; test isolated; **test uploaders reserved only** (and none in
train/val, co-capture-linked creators in no split); sequence-disjoint; no sha256 twin or confirmed dHash pair across splits;
no capture twin across splits; **no co-capture across splits**; background share and per-sequence cap;
**no hidden-cat frame** (flagged.json and screen_raw.jsonl sha256 pinned in the report, hidden cats
re-derived against the final boxes); counts equal build_report (plus manifest/boxes sha256);
dataset.yaml lists train/val only; test dir never in the yaml; reservation older and unchanged.
`selftest_check.py` breaks each one in a hard-linked temp copy (40 cases, including the 8 mutations
the 2026-11-18 review showed slipping past the first checker, and a JPEG q60 re-encode of a
train image placed in val) and proves the matching check fails.

## Training (not run)

`train_catdet.py` prints the run. It uses the dogdet env with ultralytics 8.4.115 and starts from COCO
`yolo26x.pt`. Settings: imgsz 1280, batch 2, epochs 120, patience 120, SGD with lr0 0.01 and lrf 0.01,
cos_lr False, warmup 3, close_mosaic 10, mosaic 1.0, single_cls, rect False, cache False, workers 8,
seed 0, deterministic, amp. The project path is absolute (`models/runs`), the run name is
`catdet_v1_<date>`, and `COMET_PROJECT_NAME=catdetection`. The Comet key is read from the env file inside
the printed shell line and is never printed. The script refuses an existing run name and never resumes.
The printed command starts with `test ! -e <run dir>`, because ultralytics silently renames an existing run
even with `exist_ok=False`. It then copies `build_report.json` next to the run.

## Known train/val links (found by the cat gate build, 2026-11-19)

catdet_v1 is left as built. The cat gate build (`tools/catgate`) groups the same labelled frames with
extra edges, and 3 of its groups hold both catdet train and catdet val frames
(`data/gate/catbin_v1/build_report.json` `groups.catdet_split_conflict_group_ids`):
- a time-zone co-capture of creators 102223588690406 / 1335564541602820: the same capture uploaded
  under two accounts whose clocks differ by whole hours, outside catdet's 2 s co-capture window. This
  is a real same-moment link between a catdet train frame and a catdet val frame;
- a fixed camera-rig artifact of creator 104740425095586, linked only by near-identical crops, not by
  frame near-duplicates;
- a capture-twin chain of creator 103853795191073 that runs through frames catdet never held.

catdet test is unaffected: no catdet train/val frame shares a gate group with a reserved creator.
When detector + gate are scored end to end on catdet **val**, exclude the catdet val frames of these
groups.
