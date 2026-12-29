# catdet_v1 sweep review and recommendations for catdet_v2

Reviewed 2026-12-08, after the gen-1 cat sweep finished (2026-12-07 13:28).

## Verdict

- **The sweep is complete and sound.** All 32,542,334 worklist frames are in the store
  (32,049,828 distinct images after collapsing the harvest's twins). 66 frames failed to decode.
- **The detector alone is not a cat counter.** At the count threshold (0.4727) the store holds
  1,191,510 boxes on 1,145,208 frames. In a sample of 240 of those boxes read by eye, about
  **4% are clearly cats**, and up to 11% if every "can't tell" is a cat. About 49% are dogs and
  40% are livestock, poultry, people and objects. No confidence threshold fixes this.
- **The detector does find cats.** On human-labelled cats it never trained on, it finds 84%.
- **Detector plus cat gate looks good on the same sample.** The gate kept all 17 clear cats and
  none of the 208 clear non-cats. That projects to about 50,000–60,000 cat boxes in the store.
  The sample is too small to call the gated count trustworthy yet: only 18 boxes were kept.
- **The gate stage has not run yet.** When this review was written it could not run: the drive
  reorganisation had moved frames away from the paths the gate runner knew. That was fixed the
  same day (see "Things that needed fixing"). It is planned and waits only for the GPU.

So v1 works only as the first half of a two-stage pipeline, which is what its README says it is.
The gated count is still unmeasured, and it rests entirely on the gate: 19 of every 20 boxes
the gate receives are not cats. A v2 detector should take that load off the gate and recover
some of the 16% of cats v1 misses.

## What was measured

Everything here was done on the CPU from the finished store. The GPU was not used.

### 1. Store totals

| conf ≥ | boxes | frames |
|---|---:|---:|
| 0.05 (stored) | 2,242,376 | 2,085,032 |
| 0.25 | 1,498,595 | 1,427,776 |
| **0.4727 (count)** | **1,191,510** | **1,145,208** |
| 0.70 | 914,300 | 885,686 |
| 0.90 | 462,838 | 454,001 |

3.6% of all frames carry a "cat" at the count threshold. The dog pipeline (gen-2 detector at
conf ≥ 0.25 plus the dog gate at 0.5) finds a dog on 7.2% of the same frames.

Hit frames per 10,000 frames follow the dog rate region by region:

| region | frames | cat-hit frames / 10k | dog frames / 10k |
|---|---:|---:|---:|
| North America | 13,125,501 | 175 | 294 |
| Europe | 9,638,507 | 352 | 970 |
| South America | 2,721,077 | 805 | 1,668 |
| Southeast Asia | 1,652,368 | 915 | 1,470 |
| Africa | 1,291,420 | 375 | 378 |
| Australia | 1,185,899 | 77 | 120 |
| South Asia | 1,171,542 | 633 | 887 |
| Central America and Caribbean | 312,954 | 1,286 | 2,118 |

### 2. Where the hits sit relative to the dog pipeline

Each cat box at ≥ 0.4727 was matched to the gen-2 dog store's boxes on the same image (IoU ≥ 0.5).

| stratum | share of cat hits |
|---|---:|
| A. on a box the dog pipeline counts as a dog (dog conf ≥ 0.25, p_dog ≥ 0.5) | 53.3% |
| B. on a dog-detector box the dog gate rejects (p_dog < 0.5) | 10.2% |
| C. on a weak dog-detector box (conf < 0.25) | 9.1% |
| D. no dog-detector box there | 27.4% |

The share in stratum A rises with cat confidence: 31% of hits at conf 0.4–0.5, 70% at conf ≥ 0.9.
The detector is most confident on the boxes the dog pipeline is most sure are dogs.

One in four of the dog pipeline's dogs (634,972 of 2,565,212 boxes) also carries a cat hit.

### 3. A sample read by eye, then scored by the cat gate

60 boxes were drawn at random from each stratum (240 in all), shuffled, cut from the
full-resolution frame with context, and read without knowing the stratum. "Can't tell" means a
small or blurred animal that could be a cat. The same 240 boxes were then scored by the
production cat gate (DINOv3, threshold 0.538).

| stratum | n | cat | can't tell | dog | other | gate kept |
|---|---:|---:|---:|---:|---:|---|
| A | 60 | 1 | 5 | 49 | 5 | 1 cat, 1 can't tell |
| B | 60 | 11 | 1 | 6 | 42 | 11 cats |
| C | 60 | 3 | 7 | 13 | 37 | 3 cats |
| D | 60 | 2 | 2 | 5 | 51 | 2 cats |

Weighted by the stratum shares (± is a 95% interval):

| | share of the 1,191,510 hits | boxes |
|---|---:|---:|
| clearly cats | 4.1% ± 2.4% | about 49,000 |
| cats plus can't-tell | 10.7% ± 4.6% | about 128,000 |
| dogs | 48.8% ± 5.7% | about 581,000 |
| other | 40.5% ± 4.8% | about 482,000 |
| kept by the gate | 5.0% ± 2.9% | about 60,000 |

"Other" was mostly goats, cattle, sheep, horses, donkeys, chickens and other birds, monkeys,
people, and static objects (culvert pipes, bin bags, plastic chairs, hydrants, tyres, kerb
blocks, parked motorbikes).

By confidence band the mix barely changes:

| cat conf | share of hits | cat | can't tell | dog | other |
|---|---:|---:|---:|---:|---:|
| 0.47–0.70 | 21% | 1% | 8% | 31% | 60% |
| 0.70–0.90 | 44% | 4% | 4.5% | 44% | 47% |
| ≥ 0.90 | 36% | 6% | 8% | 64% | 21% |

How far to trust this:

- It is one reader on 240 small crops.
- The first read was blind and gave 4.3% cats (9.7% with can't-tell). Eight crops where that
  read and the gate disagreed were then re-read at higher zoom, knowing the gate's answer. Five
  moved to "cat", two moved from "cat" to "can't tell", one moved from "other" to "can't tell".
  The table shows the re-read labels.
- The gate ran on the CPU for this check. Its 64 parity crops matched the GPU values to within
  0.017 with no verdict flips (the production tolerance is 0.002 on the GPU).

### 4. Human-labelled boxes the model never trained on

The labels database has 16,625 human verdicts on boxes. Each was matched to the sweep's boxes on
the same frame (IoU ≥ 0.5). "Reserved" means frames of the 167 reserved test uploaders.

| human label | set | boxes | cat hit at ≥ 0.4727 |
|---|---|---:|---:|
| cat | reserved | 519 | **84.0%** |
| cat | val | 542 | 86.2% |
| cat | train | 3,055 | 98.5% |
| dog | reserved | 666 | **34.5%** |
| dog | not in the dataset | 4,260 | 27.8% |
| dog | train (as background) | 380 | 0.8% |
| other animal | not trained on | 331 | 13.9% |
| not an animal | not trained on | 4,559 | 3.6% |

- Recall on unseen cats, 84%, agrees with the test set's 0.87.
- It fires on about **a third of unseen dogs**, with a median confidence of 0.85 on those.
- On the 380 dogs that sat in its training frames it fires on 0.8%. It learned those particular
  dogs and did not learn "dog".
- These dogs came from the cat candidate pool, so they lean cat-like. The open stream agrees
  anyway: 25% of the dog pipeline's dogs carry a cat hit.

Moving the threshold trades cats for dogs at nearly the same rate:

| conf ≥ | cat recall (reserved) | fires on dogs (reserved) |
|---|---:|---:|
| 0.25 | 87.3% | 39.8% |
| 0.4727 | 84.0% | 34.5% |
| 0.70 | 81.9% | 29.9% |
| 0.90 | 69.9% | 17.4% |
| 0.93 | 54.9% | 9.5% |

### 5. Repeated fixed boxes

35,820 hits (3%) fall in 2,223 groups of ten or more boxes at the same place in the frame (to 1%
of the frame size) within one cell. The largest group has 579. These are things fixed to the
camera rig or static objects passed repeatedly.

## Why the detector over-fires

1. **Base rate.** The test precision of 0.894 was measured on a set where 80% of frames hold a
   cat. In the stream, dogs outnumber cats by roughly 20–40 to 1, and livestock and street
   clutter outnumber them too. At a one-in-three firing rate on dogs, dogs swamp the cats.
2. **Dogs were background, and there were few of them.** catdet_v1 is one class. Its only
   negatives were the 690 zero-cat frames in train (the 20% background cap) and the 380 dogs that
   happened to share a frame with a cat.
3. **The training pool had no livestock, poultry or clutter.** Every training frame came from a
   dog-detector proposal that the cat triage liked. 27% of the sweep's hits have no dog-detector
   box at all. Those are things the model never saw as negatives.

## What the cat gate does to this

On the 240-box sample:

- It kept 18 boxes: all 17 clear cats and 1 of the 15 can't-tell boxes.
- It kept none of the 73 dogs and none of the 135 other objects.
- Its scores are almost all near 0 or near 1 (213 below 0.1, 18 above 0.9, 9 in between), so the
  result does not depend on the exact threshold.

What that supports and what it does not:

- **Supported:** the gate removes the bulk of the false alarms, and a gated count of the order
  of 50,000–60,000 cat boxes is plausible (the interval is wide: roughly 25,000 to 95,000).
- **Not yet supported:** that the gated count is 90%+ cats. With no false keep in 208 non-cats,
  the gate's false-keep rate could still be as high as about 1.4%. Applied to 1.13 million
  non-cat boxes that is up to 16,000 false cats against about 50,000 real ones, a precision of
  about 75% in the worst case. A sample of 18 kept boxes cannot settle that.
- **Recall:** the detector finds 84% of unseen human-labelled cats. The gate's own test loses
  about 2.5 points more (0.847 against 0.871 end to end, tools/catgate README).

## Recommendations

### First: finish and measure gen 1 (no new model needed)

1. **Fix the frame paths.** Done 2026-12-08 (see "Things that needed fixing").
2. **Run the cat gate stage** over the store. `plan` is done. `run` reads 1.19 million boxes
   and needs the GPU for a few hours: start it when the GPU is free
   (`data/sweep/run_gate_polite.sh` waits for free GPU memory and yields to other jobs).
3. **Measure the gated count.** Draw 300–500 gated cats at random across regions and read them.
   That gives the precision of the number that would be published, to within a few points. If
   it is 90% or better, gen 1 is usable as it stands. This is a reading task of an hour or two.
   It is the one manual step this review recommends now.

### Then: catdet_v2

Worth doing even if gen 1 passes, for three reasons: 95% of what v1 hands the gate is not a
cat, so the count is only as good as the gate's rarest mistakes; v1 misses 16% of cats; and the
gate pass over 1.19 million boxes is 20 times more work than the cats justify.

Items 1 and 2 need no new manual labelling.

1. **Make "dog" a class, not background.** Train two classes (cat, dog), or three with
   other_animal. A dog then competes for the box as its own class and is not something the model
   must learn to ignore. Human labels already exist:
   - this project: 5,374 dog verdicts, 350 other_animal, 4,893 not_animal;
   - the dog project: its human-verified dog boxes (the dogdet_20261104 training set and the
     human ledgers).

   Starting from the dog detector's weights (dogdet_20261104) is worth trying against the stock
   COCO start: it already knows street dogs at this resolution.
2. **Drop the 20% background cap.** About 5,166 human-reviewed zero-cat frames outside the test
   uploaders were eligible as backgrounds. v1 used 811 of them. Use all of them, with their dogs
   labelled as dogs under item 1.
3. **Test on the stream before sweeping.** Add two checks to the acceptance step, pre-registered
   like the test set:
   - *Dog firing rate* on the reserved uploaders' 666 human dog boxes, and on held-out dogs from
     the dog project. v1 scores 34.5%. A target of 5% or less at cat recall ≥ 80% would cut the
     gate's load about sevenfold.
   - *A stream slice.* Run the candidate on a fixed random slice of the worklist (about 300,000
     frames, a few hours), then read a random 300 of its hits. v1 scores about 4–11% cats before
     the gate. A target of 30% or better before the gate is a reasonable first bar.

   Only a model that passes both goes to the full 32.5M-frame sweep, which took 17 days of wall
   time this round.
4. **Use this store for the negatives v1 never saw.** The stream's false alarms (goats, cattle,
   chickens, culverts, bin bags, chairs) are absent from the training pool, and the store now
   lists about a million of them.
   - *With a short review* (the larger gain): put 2,000–3,000 hits through the existing review
     page, drawn evenly from strata B, C and D and across regions. Each click yields a hard
     negative of a kind the model has not seen. The cats found are new positives from outside
     the dog-detector pool.
   - *Without review*: frames would become negatives on the say-so of other models. A few
     percent of them hold real cats, so this teaches the model to suppress some cats, and it
     breaks the human-labels-only rule of the v1 build. Not recommended.
5. **Add stream negatives to the gate's pool too.** The gate was trained to tell cats from
   dogs. On the stream, 40% of what reaches it is livestock and objects. It handled them in this
   sample (0 of 135 kept), but none of them are in its training or test data.
6. **Record the stream numbers with the model.** Put the dog firing rate and the stream-slice
   precision in `best_models.json` beside the test metrics.

What not to do: raise the count threshold (it loses cats as fast as dogs), or report any count
from the detector's boxes without the gate.

## Things that needed fixing (done 2026-12-08)

- **Frame paths.** The drive reorganisation moved cells to new drives with a new layout
  (`<drive>/street_dogs_photos/<cell>/ground_animal_images/`). 72 of the 240 sampled hits (30%)
  were no longer at the worklist's path.
  - The labels database was not affected: its `tasks.frame_path` had already been rewritten.
    (An earlier draft of this review said it was stale. That was wrong.)
  - The gate runner and the gate's parity check still used the old paths. Both now ask the dog
    repo's table of moves (`tools/catgate/frame_moves.py`). The worklist and `parity.json` are
    hash-pinned and were left as they are.
- **The cat gate stage.** `catgate_sweep.py plan` has been run: 1,191,510 boxes in 1,145,208
  frames, 502 of its 1,014 frame folders read from their new drive. All 64 parity frames open. A
  random 3,000 of the planned frames all exist, and 360 of them (60 per drive) cut cleanly
  through the run's own worker. What is left is `run`, which needs the GPU.
- **Base weights.** The stock `yolo26x.pt` and `yolo26x-cls.pt` had moved. The machine-local
  configs (`data/detect/catdet_local.json`, `data/gate/catgate_local.json`) now point at copies
  whose sha256 matches the pinned values. The old files are kept beside them as
  `*.pre_reorg_20261208`.

Still open:

- **The dog detector's dataset path** recorded in its run's `args.yaml` no longer exists. It
  matters only if catdet_v2 reuses that dataset's dog boxes.
- **Side note for the dog project:** the dog pipeline counts 30% of this project's unseen
  human-labelled cats as dogs (511 of 1,699). Cats are rare, so this adds about 1% to dog counts.

## How to reproduce

The analysis used DuckDB over the store's det and img parts (twins collapsed to the lowest
cell and drive), the gen-2 dog store and its gate shards, and `labels.sqlite` read-only. The eye
sample is seeded: 60 boxes per stratum ordered by `hash(image_id, det_idx, 7)`. The gate scores
came from `catgate_vit` on the CPU, with frame paths remapped to the new drive layout.
