# Training the cat detector on a rented GPU

The cat counterpart of the dog project's cloud training (its
`tools/detect/docker/`). Nothing is trained on this PC: the dataset and the
frozen tests are built here on the CPU, a rented machine trains and scores,
and the board (`tools/catdet/board/`) shows what it is doing.

The training image is the dog project's, unchanged
(`ghcr.io/<owner>/street_dogs_mp/dogdet-train`): ultralytics, `train.py` and
`search.py` under `/opt/dogdet`. The cat files below are copied onto the
machine as `/workspace/kit`, so no second image is built.

## What is here

| File | Where it runs | What it does |
|---|---|---|
| `../build_catdet_tiles.py` | this PC | the dataset `catdet_tiles_v2` and the frozen tests `catdet_tests_v2` |
| `../build_catdet_animals.py` | this PC | the other-animals add-on (`train_animals` list) and the held-out test `catdet_tests_oa_v1` |
| `../selftest_tiles.py`, `selftest_score.py` | this PC | checks of the build rules and of the scorer's counting, no data or GPU |
| `pack.sh` | this PC | tar + sha256 of a dataset or test directory |
| `make_lists.sh`, `presign_put.py` | this PC | expiring download links in, upload-only links out |
| `recipe_cat.yaml` | machine | the training settings (yolo26x, 1280, batch 6, two classes) |
| `search_c1.yaml` | machine | the trial rung: 10-pass runs, each changing one thing |
| `score_cat.py` | machine | cats found, dogs drawn as cats, false boxes, on the frozen tests |
| `deploy.sh` | this PC | copies the kit and the link lists onto the machine |
| `machine/*.sh` | machine | setup, trials, scoring, final run, backup |

## The dataset

Two classes, `0: cat` and `1: dog`, from human crop verdicts only. A view is
cut only where everything in it is known:

- a box people called a cat or a dog is a label; a box people called not an
  animal or another animal is background on purpose;
- an `unsure` box, a box people disagree on, a proposal nobody reviewed, and
  a box an unreviewed model draws (the dog detector with a dog-gate score of
  0.2 or more, catdet_v1 at 0.05 or more, the COCO screen at 0.5 or more) is a
  **doubt**. Model opinions never make a label; they only keep a view out.
- a frame with no doubt gives a whole-frame view (long side 1920); every
  judged box also gets a full-resolution 1280 tile that touches no doubt and
  cuts no labelled box in two (960 or 640 when 1280 cannot avoid a doubt).

The frozen tests are every judged frame of the 167 uploaders reserved before
catdet_v1 was trained (`data/detect/catdet_test_v1.json`); nothing of theirs,
or of a group they touch, is trained or validated on. Validation holds the
groups catdet_v1 validated on, plus groups with no catdet_v1 training frame.

```bash
PY=<python with duckdb and pillow>
$PY tools/catdet/build_catdet_tiles.py facts --stage data/detect/catdet_tiles_v2.stage
$PY tools/catdet/build_catdet_tiles.py tests --stage data/detect/catdet_tiles_v2.stage
$PY tools/catdet/build_catdet_tiles.py plan  --stage data/detect/catdet_tiles_v2.stage
$PY tools/catdet/build_catdet_tiles.py cut   --stage data/detect/catdet_tiles_v2.stage --out data/detect/catdet_tiles_v2
$PY tools/catdet/build_catdet_tiles.py pack-tests --stage data/detect/catdet_tiles_v2.stage --out data/detect/catdet_tests_v2
bash tools/catdet/cloud/pack.sh data/detect/catdet_tiles_v2 data/detect/catdet_tests_v2
```

`tests` writes `data/detect/catdet_tests_v2.json` once and refuses to
overwrite it: a test set that changes after a model was scored on it is no
longer a test.

Built 2026-12-10: 21,355 views (train 19,611: 5,769 with a cat, 6,488 with
dogs only, 7,354 background; val 1,744) from 11,453 frames, 8.8 GB; tests
1,870 frames with 497 cats, 905 dogs, 439 non-animals, 41 other animals,
2.1 GB.

## Other animals (add-on)

A second review project labels cows, goats, sheep and other livestock on the
same detector's boxes. `build_catdet_animals.py` turns those labels into
empty views (never a class) and holds the reserved uploaders' frames out as
the test `catdet_tests_oa_v1`. Frames the cat project already judged, and any
view that would hold a box in doubt, are left out.

```bash
$PY tools/catdet/build_catdet_animals.py build --labels <other project>/data/labels/labels.sqlite \
  --stage data/detect/catdet_tiles_v2.stage --base data/detect/catdet_tiles_v2 \
  --out data/detect/catdet_tiles_v2_animals --tests-out data/detect/catdet_tests_oa_v1
```

Built 2026-12-10: 2,569 empty views from 1,807 frames (at most 3 a group,
those catdet_v1 draws first); the list `train_animals` is `train` plus these,
22,180 views. Test: 342 frames, 348 animals, 41 uploaders. catdet_v1 draws
520 of the 2,688 usable animals (19%) as a cat at confidence 0.25, 427 at 0.5.
The add-on tar unpacks over the dataset on the machine and replaces nothing.

## The trials (`search_c1.yaml`)

Ten passes each, same validation images. `data_animals` needs the add-on on the machine.

| Trial | What changes | The question |
|---|---|---|
| `base` | nothing | two classes, tiles and whole frames, from general weights |
| `cat_only` | `classes=0`: dog labels dropped | does naming the dog help the cat class, or is one class enough? |
| `init_dogdet` | starts from the dog detector | does a model that knows these streets start ahead? |
| `tiles_only` | no whole-frame views | are the downscaled frames worth their time? |
| `bg_capped` | empty views held to a quarter | do 37% empty views cost cats? |
| `data_animals` | plus the other-animals add-on | do livestock shown as background stop being drawn as cats, without losing cats? |

Validation mAP averages the cat and the dog class, and `cat_only` is scored
on cats alone, so **val does not compare these trials**. `score_trials.sh`
runs every trial on the frozen tests; the number to choose by is in
`score_cat.py`: cats found at the lowest confidence that draws at most 5% of
the dogs as cats. catdet_v1 draws about a third of unseen dogs as cats; the
target is 80% of cats or more at 5%.

## Running it

The bucket refuses addresses it does not know, so the machine's outbound
address has to be allowed before anything downloads. No account key goes to
the machine: it gets links.

1. **Upload** (this PC), to a prefix of your choosing, called `STORE` below:
   `catdet_tiles_v2.tar(.sha256)`, `catdet_tests_v2.tar(.sha256)`,
   `weights/yolo26x.pt`, `weights/catdet_v1.pt` (the swept `last.pt`).
2. **Links** (this PC):
   ```bash
   STORE=<remote>:<bucket>/<prefix> DOGDET=<remote>:<bucket>/<key of the dog detector's best.pt> \
     RUNS=<remote>:<bucket>/<prefix for results> \
     bash tools/catdet/cloud/make_lists.sh <a directory outside the repository>
   ```
   writes `fetch.list` and `put.list`. Both hold signed links: keep them out
   of any repository.
3. **Rent** a machine with the training image (one 32 GB GPU, 60 GB of disk
   or more), allow its outbound address on the bucket, then copy the kit and
   the lists onto it:
   ```bash
   bash tools/catdet/cloud/deploy.sh <machine address> <ssh port> <ssh key> <the lists directory>
   ```
   (`recipe_cat.yaml`, `search_c1.yaml` and `score_cat.py` go to
   `/workspace/kit`, the `machine/` scripts to `/workspace`, and
   `train.env.example` becomes `/workspace/train.env` if there is none.)
4. **On the machine**, in tmux session `catdet` (the board reads the window
   named `backup`):
   ```bash
   tmux new-session -d -s catdet -n setup  'bash /workspace/setup.sh 2>&1 | tee -a /workspace/logs/setup.log; exec bash'
   tmux new-window  -t catdet -n search    'bash /workspace/run_search.sh; exec bash'
   tmux new-window  -t catdet -n backup    'bash /workspace/push_results.sh'
   tmux new-window  -t catdet -n follow    'bash /workspace/follow.sh'
   ```
   When the rung ends: `bash /workspace/score_trials.sh`, read the board's
   Frozen tests card, then
   ```bash
   tmux new-window -t catdet -n final 'bash /workspace/run_final.sh <the settled overrides>; exec bash'
   tmux new-window -t catdet -n after 'bash /workspace/after_final.sh; exec bash'
   ```
5. **Before destroying the machine**: `bash /workspace/push_results.sh once`
   and check the files are in the bucket.

Restarting `run_search.sh` or `run_final.sh` continues where it stopped.

## What the image's entrypoint expects

`train.py` finds the dataset at `/workspace/data/<name>/dataset.yaml` (the
name comes from `DATASET_URI`), reads `RECIPE` (an absolute path works),
`WEIGHTS`, `RUN_NAME`, and `DATA_YAML` for another training list of the same
dataset (`dataset_train_tiles.yaml`, `dataset_train_full.yaml`,
`dataset_train_bgcap.yaml`). Arguments are ultralytics `key=value` overrides.
AutoBatch picks far too small a batch for this model, so the batch is pinned
in the recipe (6 fits a 32 GB card with room to spare at 1280).

## Results (run of 2026-12-10 to 2026-12-12)

One RTX 5090, 38.5 hours: six 10-pass trials, then the final run `c2_final`
(baseline settings, the `train_animals` list, 40 passes; validation peaked at
pass 21, which is `best.pt`). The weights, settings, curve and score reports
are kept as `models/runs/catdet_v2_20261212/` (see its `SOURCE.json`).

Cats found at the confidence where 5% of dogs are drawn as cats, frozen tests
(497 cats, 905 dogs); the range on each number is about 7 points either way:

| mode | catdet_v1 | c2_final | seconds per frame (RTX 5090) |
|---|---|---|---|
| whole frame 1280 | 41.4% | 77.5% | 0.02 |
| whole frame 1920 | 27.6% | 78.3% | 0.04 |
| whole frame 2560 | 21.7% | 79.3% | 0.07 |
| tiles 1280 | 18.3% | 82.9% | 0.40 |

Trials, whole frame 1280 / 1920: `base` 75.9 / 80.5, `bg_capped` 74.2 / 80.7,
`data_animals` 76.7 / 81.1, `init_dogdet` 68.6 / 72.2, `cat_only` 62.2 / 72.2,
`tiles_only` 47.3 / 66.0.

What the run taught:

- Two classes beat cats only: a dog taught as a dog is drawn as a cat half as
  often as a dog taught as background.
- Whole-frame views are needed: tiles alone lose a third of the cats in a
  whole-frame sweep.
- Held-out livestock drawn as a cat at confidence 0.25: 17 to 47% for
  catdet_v1, at most 2% for every trial, 0 to 0.6% with the add-on.
- Forty passes were not better than ten on the frozen tests (paired: the same
  cats; at 1920 the 10-pass `data_animals` trial draws fewer dogs as cats,
  8.5% against 10.5%). Twenty passes would have been enough.
- A queue script on the machine must wait on a process or a file the watched
  script really writes; a wait on a line that was only printed to the screen
  left the machine idle for 5.8 hours.

Not done: no engine exported from the new weights, nothing swept with them.
