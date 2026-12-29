# Cat detector sweep (gen 1)

`catsweep.py` runs the gen-1 cat detector, catdet_v1 `last.pt`, over every harvested
ground-animal frame. That is 32,542,334 frames on the four JPG drives. It writes the boxes to
this repo's own store, `data/sweep/`, which is gitignored.

The sweep itself is not re-implemented here. `catsweep.py run` loads the dog repo's
`tools/detect/sweep.py` in-process and points it at the cat store through `DETECT_ROOT`. That
script already handles the per-drive readers and pacing, the TensorRT pipeline, the resumable
4,000-frame shards and the `status.json` heartbeat. The dog repo's own store, review queue and
dashboard are never written to.

## Before the first run

1. **Engine.** Export catdet_v1 `last.pt` the way the dog gen-2 engine was exported: the
   dogdet env (ultralytics 8.4.115, TensorRT 10.12), end to end, static batch 8 at 1280, FP16.

   ```
   cd models/engines && <dogdet python dir>/yolo export model=catdet_v1_20261118_last.pt \
       format=engine half=True imgsz=1280 batch=8 device=0 workspace=8 dynamic=False simplify=True
   ```

   `models/engines/catdet_v1_20261118_last.pt` is a byte copy of
   `models/runs/catdet_v1_20261118/weights/last.pt` (sha256 e3a3fd9d…).

2. **`python tools/catsweep/catsweep.py init`.** It does three things:
   - copies the dog sweep's frozen worklist (`gen=0001`, 1,192 cell × drive folders, 8,965
     shards) into `data/sweep/worklist/gen=0001`, then re-hashes every file against its
     `_meta.json`;
   - pins the engine's sha256 in `data/sweep/catsweep.json`, along with the count threshold;
   - writes the machine-local paths (the dog repo, the sweep interpreter) to
     `data/sweep/catsweep_local.json`.

   Using the dog worklist means cat shard N covers exactly the frames of dog shard N.

## Running

```
cd <this repo> && <yolo env python> tools/catsweep/catsweep.py run
```

- **Interpreter:** the dog sweep's, the yolo env (`sweep_python` in catsweep_local.json).
- **Where to run it:** in tmux. At the dog sweep's ~120 img/s it takes about 3 days.
- **Resuming:** Ctrl+C commits every finished part, and the same command resumes.
- **Extra flags** go to `sweep.py run`, for example `--max-images 2000` for a trial, or
  `--drives`, `--readers DRIVE=N`, `--cap DRIVE=IMG_S`.
- **Flags it always sets itself:** `--gen 1`, `--engine <the pinned engine>` and
  `--no-preview`. The preview crops would land in the dog repo's review queue.
- **Engine check:** it refuses an engine whose sha256 is not the pinned one.
- **Library path:** it re-runs itself with `LD_LIBRARY_PATH` unset. The shell's value points at
  another env's cuDNN, which is not what the engine was built against.
- **Process name:** the process stays `catsweep.py run`, so the dog dashboard, which looks for a
  `.../sweep.py run` process, does not mistake it for the dog sweep.

`python tools/catsweep/catsweep.py status` prints one line from `status.json`. The dashboard's
**Sweep** tab shows the rest: progress per drive and per region, rates, ETA, the cat counts,
and the newest detections.

## What the store holds, and how cats are counted

- **What is stored:** every box at conf ≥ 0.05, the sweep's own floor. The schema is the dog
  store's (img and det parquet parts, hive-partitioned by region/cell/drive).
- **How cats are counted:** at catdet_v1's val F1-max threshold, **0.4727**, which is recorded in
  catsweep.json. They are never counted at 0.05. At that threshold, the catdet test set gives
  P 0.894 and R 0.871.
- **The sweep's own input path:** the sweep feeds the engine the decoded pixels directly, with no
  q95 JPEG copy in between (the copies are what catdet was trained and evaluated on). Per frame
  that moves conf a little (median 0.018, p95 0.14), but the operating point is unchanged. Re-scored
  on the sweep path (`models/runs/catdet_v1_20261118.sweep_path_eval/`), test gives AP50 0.903 and
  P 0.897 / R 0.869 / F1 0.883 at 0.4727. The sweep path's own val F1-max threshold is 0.4883,
  F1 0.8875 against 0.8857 at 0.4727. That difference is noise, so 0.4727 stays.
- **Parity:** the trial store's boxes equal the engine's on the same pixels exactly. The engine
  against `last.pt` FP16 on the same pixels: median |dconf| 0.0012, p95 0.036, 0 of 360 frames
  flipping at 0.4727.
- **A hit is not a cat:** on the open stream the detector also fires on dogs and livestock. Its
  test precision of 0.894 was measured on a pool proposed by the dog detector. In the
  2,000-frame trial (African cells) there were 81 hit frames, made up of 87 boxes. The cat gate
  kept 13 of those boxes, and nearly all 13 are cats by eye.
- **False alarms on dogs:** catdet fires on 39% of dog frames. The **cat gate** is what removes
  most of that. It is the DINOv3 model in `models/runs/catgate_cv_v1/dino_gate/final`, with
  threshold 0.538 (tools/catgate README, "Production model"), and it runs over the sweep's
  boxes after the sweep finishes. A cat count needs it. Its runner is `catgate_sweep.py`; see
  below. The Sweep tab already reserves
  a stage for it (`data/sweep/gate/`).
- **Duplicates:** about 1.5% of worklist rows are the same image ID in two cells (the harvest's
  twins). The dog store has the same twins. Collapse them at read time on `image_id` before
  counting frames.

## The cat gate stage: which hits are cats

`catgate_sweep.py` runs the DINOv3 cat gate over every detector hit in the store. A cat is a hit
the gate also passes: `p_cat` ≥ catsweep.json `gate.threshold`, which is 0.538. Run it under the
DINOv3 env, `dino_python` in `data/gate/catgate_cv_local.json`. Like catsweep.py, it re-runs
itself with `LD_LIBRARY_PATH` unset.

```
<dino python> tools/catsweep/catgate_sweep.py plan        # after the sweep has finished
<dino python> tools/catsweep/catgate_sweep.py run         # resumable; Ctrl+C keeps what was judged
<dino python> tools/catsweep/catgate_sweep.py status
```

- **plan** writes `data/sweep/gate/work.parquet` and `plan.json`.
  - It takes every det part's boxes at conf ≥ 0.4727.
  - A twin (the same image filed in two cells) is judged once, under its lowest (cell, drive).
  - Frames are ordered by path within each drive, and the drives are interleaved.
  - It refuses while the sweep is running or unfinished unless you pass `--partial`. A later plan
    adds the hits committed since then.
  - **Moved frames.** The worklist records where each cell's frames were when it was frozen. The
    2026 drive reorganisation moved whole cells to new drives, so plan asks the dog repo's table
    of moves (`tools/catgate/frame_moves.py`, which loads the dog repo's `tools/photo_moves.py`)
    and writes each frame's current path. It refuses if any folder with hits cannot be listed.
    If cells move again after a plan, re-run `plan`: it rewrites the paths and keeps every
    verdict already written. The plan of 2026-12-08 reads 502 of its 1,014 folders from their
    new drive.
- **Sharing the GPU.** `run --gpu-cap PCT` idles after every batch so the GPU works at most
  PCT% of the time. `run --gpu-mem-gb GB` sets a hard ceiling on the run's GPU memory, and the
  run refuses if the gate does not fit. Neither changes a score: the batch stays 32.
  `data/sweep/run_gate_polite.sh` uses both (50% and 5 GB unless `GPU_CAP` / `GPU_MEM_GB` say
  otherwise). The CPU is not an option: about 1 crop a second on 8 threads, two weeks for the
  plan, and CPU scores differ from the validated GPU scores by up to 0.017.
- **run** first runs `catgate_vit.parity_check`. The model's 64 parity crops are re-cut from their
  frames, and the run refuses unless they reproduce their fit-time p. It then judges each frame
  through the production path:
  - gate_store decode (full resolution, no EXIF transpose);
  - gate rectangle, q95 round trip, letterbox 448;
  - batches of exactly 32.
- **What run writes:**
  - Shards go to `gate-NNNNN.parquet` (≤ 20,000 rows, written atomically).
  - `progress.json` is rewritten every 5 s.
  - A box already in a shard is never judged again.
  - On Ctrl+C or SIGTERM it scores the frames in hand, writes them and exits.
- **Checked on the live store's first 8–13k frames:**
  - plan, run and resume;
  - three interrupts at different points, each resumed with no duplicates;
  - the run's p equals `predict_catgate_vit.py` on the same boxes exactly (177 of 177, max
    |dp| 0).
- **Rate:** about 25–40 boxes/s with one decode worker while the detector sweep shares the GPU.
  With the default 8 workers after the sweep, expect a few hours for the whole store.
- **Dashboard:** the Sweep tab's **Cat gate** stage reads these files. It shows judged boxes, cat
  frames (distinct image IDs), cat boxes and errors.


## Putting a store's cats on the dashboard map

Once the cat gate has judged every planned box of a store:

```
CATSWEEP_STORE=<abs path to the store> <dashboard python> tools/catsweep/catmap.py build
```

With no `CATSWEEP_STORE` it is `data/sweep`. It writes `gate/map_cats.parquet` (one row per
cat with its position and country) and `gate/map_cats.json` (the counts). The dashboard's
`/map` then offers that detector as a layer; `catmap.py remove` takes it off again and
`catmap.py status` says which it is. It refuses while the gate has boxes left to judge.
See "The detector's cats" in `docs/dashboard.md`.

## Indexing a store for the dashboard's Sweep sample tab

```
CATSWEEP_STORE=<abs path to the store> <dashboard python> tools/catsweep/catsample.py build
```

With no `CATSWEEP_STORE` it is `data/sweep`. It reads every det part and every gate file,
keeps one row per distinct box, adds each photo's country, and writes `sample/boxes.arrow`
and `sample/boxes.json` into the store (about a minute, under 1 GB of memory, 56 MB on disk
for gen 2). The dashboard's `/sweep/sample` then offers that detector; `catsample.py remove`
takes it off and `catsample.py status` says which it is. It can be built while the gate is
still running (unjudged boxes simply have no verdict); build it again afterwards.
See "Sweep sample" in `docs/dashboard.md`.

