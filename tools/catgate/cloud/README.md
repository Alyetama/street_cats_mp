# Cat gate, generation 2: the cloud kit

Trains the cat gate (cat against not a cat, on a detector box) on a rented
GPU, from a pack of crops built on the prediction PC. Prediction stays on the
prediction PC: the machine only trains and scores.

It is the dog gate's kit (dog repo, `tools/detect/docker/gate/`) with the
words and the data changed. The network, the pixels and the optimiser are
the dog pipeline's `leash_vit.py` and `train_leash_vit.py`, kept unchanged
in `vendor/`; this repo's `catgate_vit.py` is a port of the first, with the
same network and the same pixel path. `catkit.py` sets the two things that
differ for cats: the framings (`gate`, what the cat store cuts, and
`pad050`) and the kind a saved model's config carries (`dinov3-catgate`).

## What the first gate lacked

The first gate (`catbin_v1`, 20 November) was trained and tested only on
boxes of the first **dog** detector. In the pipeline the gate judges boxes
of a **cat** detector. This pack adds, with a person's answer behind every
row and a detector supplying only the rectangle:

- the box a cat detector drew on a thing a person labelled, for the detector
  in use (`v1_*`) and the new one (`v2_*`);
- dogs the dog project labelled that a cat detector fires on (`*_dogs`);
- the other-animals project's livestock and other animals (`animals`).

## What is here

| File | Runs on | What it does |
|---|---|---|
| `../gate2_v2boxes.py` | PC | Runs the new cat detector over the labelled frames (boxes only) |
| `../build_gate2.py` | PC | Frozen tests, training rows, crops, the pack |
| `pack_extras.sh` | PC | Tars the DINOv3 weights and the first cat gate |
| `upload.sh` | PC | Copies the tars to object storage (**uploads**) |
| `make_lists.sh` | PC | Writes the download links and the upload-only links |
| `deploy.sh` | PC | Copies the kit and the two link lists to the machine |
| `selftest.py` | PC | Checks of the kit that need no GPU |
| `catkit.py` | both | Brings in the vendored modules, set up for cats |
| `train_gate.py` | machine | One fit |
| `search_gate.py` | machine | Every trial of a rung file, one after another |
| `score_gate.py` | machine | Scores a model on the tests; compares two reports |
| `flags_gate.py` | machine | Lists clicks a held-out model contradicts |
| `gate_metrics.py` | both | The one place a number is counted |
| `gate_r1.yaml`, `gate_folds.yaml`, `gate_r2.yaml` | machine | The trials |
| `machine/*.sh` | machine | Setup, queue, backup, final fit, sealed half |

## The tests

`data/gate/catgate_tests_v2.json`, written once, before any training row was
chosen. They are whole uploaders: the 167 the cat detector tests already
reserve (the first gate never trained on them) and a fifth of the uploaders
only the dog project knows. No training row is of a test uploader, of a test
frame or sequence, taken within 120 s and 50 m of a test frame, or a near
copy of a test crop.

| Set | What it is |
|---|---|
| `v1_hits` | Boxes of the cat detector in use, at its counting confidence, on things a person labelled |
| `v2_hits` | Boxes of the new cat detector (confidence 0.25 or more) on things a person labelled |
| `animals` | The other-animals project's boxes |
| `old_test` | The first gate's own test (boxes of the first dog detector), for continuity |

A person's answer is carried to a detector box when the box overlaps the
labelled box by IoU 0.5 or more and overlaps nothing labelled otherwise, or
left unanswered, by 0.3 or more.

Each new set is split in two by uploader. The **working half** (`dev`) is
scored after every pass of every trial. The **sealed half** is read only by
`machine/seal.sh`, once, for the model already chosen; every opening is
written to `sealed_openings.jsonl`. `old_test` is not split (half
`continuity`): it has been read before.

Two cuts are reported: 0.5 and the cut that keeps 95% of the working half's
cats. At the second, two models keep the same share of cats, so "not-cats
let through" compares like with like.

## The order of work

On the PC (nothing here uploads until `upload.sh`):

```bash
<detector python> tools/catgate/gate2_v2boxes.py --weights <new detector>.pt \
    --frames STAGE/frames_v2.json --out STAGE/v2_boxes.jsonl
python tools/catgate/build_gate2.py facts --stage STAGE --dog-dataset DOG_DATASET \
    --v2-boxes STAGE/v2_boxes.jsonl
python tools/catgate/build_gate2.py tests --stage STAGE      # once
python tools/catgate/build_gate2.py rows  --stage STAGE
<cv2_python> tools/catgate/build_gate2.py cut --stage STAGE
python tools/catgate/build_gate2.py pack  --stage STAGE --out PACK_DIR --tar
python tools/catgate/cloud/selftest.py --fit PACK_DIR
GEN1=<directory of the first cat gate> tools/catgate/cloud/pack_extras.sh EXTRAS_DIR
```

`cut` runs under the Python the first gate's crops were cut with
(`cv2_python` of `data/detect/catdet_local.json`), and reports how many
crops are byte-for-byte the first gate's own files.

Then, each with the owner's word:

```bash
STORE=<remote>:<bucket>/<prefix> tools/catgate/cloud/upload.sh PACK_DIR.tar EXTRAS_DIR
STORE=... PACK_TAR=<pack>.tar tools/catgate/cloud/make_lists.sh LISTS_DIR
tools/catgate/cloud/deploy.sh HOST PORT KEY LISTS_DIR
```

On a machine whose `/workspace` already holds another kit (the dog gate's
uses the same paths), give the kit its own folder:
`ROOT=/workspace/cat deploy.sh ...`. Every `/workspace` below then reads
`/workspace/cat`, and the board is started with `BOARD_GATE_ROOT` set to the
same folder. Only one tmux session named `gate` can exist: close the other
kit's first.

On the machine (image: the detector training image; any image with Python,
pip, tmux and curl will do — setup builds its own Python environment from
`requirements.txt`, and fetches Python 3.12 first where the image's own is
another version, because the pinned numpy needs it):

```bash
bash /workspace/start.sh        # tmux session "gate": setup, run, backup, follow
```

`start.sh` waits for the bucket to let the machine read (its address has to
be on the bucket's allow-list), sets up, scores the first cat gate, and
runs `gate_r1.yaml`. Later steps are queued behind the running one:

```bash
bash /workspace/after.sh 'workspace/run.sh' bash /workspace/folds.sh
bash /workspace/after.sh 'workspace/folds.sh' bash /workspace/final.sh final '{"res": 448}'
bash /workspace/seal.sh final   # opens the sealed half: once, at the end
bash /workspace/push.sh once    # before the machine is destroyed
```

`after.sh` waits on the processes that match its pattern when it starts, and
refuses to start anything if none does.

## The machine

- One GPU with 24 GB or more. `unfreeze_all` (every layer of ViT-L at 448)
  is the heaviest trial.
- 32 GB of RAM or more: a fit holds every crop decoded in memory (the log
  says how many GiB).
- 40 GB of disk.
- The torch build in `requirements.txt` (the one the PC runs) needs a recent
  NVIDIA driver. Setup says so plainly if the GPU is not visible;
  `TORCH_INDEX` in `gate.env` picks another build.

## Reading the trials

`search_gate.py` prints one row per trial, and `r1_summary.json` holds the
same. `seed1` and `seed2` repeat the baseline with other seeds: the spread
across the three is the noise. A difference smaller than that spread is not a
finding.

Limits to keep in mind:

- The working half holds a few hundred cats per set: cats kept is good to a
  few points, and the 95% cut moves with a handful of test cats.
- Not-cat rates by kind (dogs, other animals, objects) are plain counts on
  boxes a person happened to label. They are sharp for setting two gates
  side by side; they are not rates of the store.
- Objects are thin in the cat-detector sets (few such boxes carry a
  person's answer); `old_test` holds the most.
- No cat test is weighted to the store: the cat store has no gated pass to
  draw an audit from.

The trials change one thing each. `old_data` trains on the rows the first
gate was fit on. It checks the kit against known numbers; it is not a
reproduction of that gate (the gate itself is scored, as `gen1`).

## After the run, on the PC

A model directory from the machine holds `config.json`, `trainable.pt` and
`selfcheck.json`. `catgate_vit.load` reads it as it is when the model is
ViT-L in the `gate` framing. A final model of another size or framing
(`vitb16*`, `pad050`) needs `catgate_vit.read_config` widened first: that is
a change to production and is the owner's call. Before a model judges
anything:

1. Score the 64 `selfcheck.json` crops on the PC's GPU from the pack's own
   files. A small gap to the machine's numbers is expected (another GPU).
2. Re-cut those crops from their frames (`STAGE/frames_map.json` says where)
   and score again: this must match step 1 within 2e-3. It is the check that
   the store's decode path feeds the model what it was trained on.
3. Time a few thousand store boxes: the real hours for a pass.

## What must not happen

- No account key on the machine: links only.
- No file with a signed link in a repository (`fetch.list`, `put.list`).
- No label from a model: a detector supplies a rectangle, a score is
  recorded beside a row, and neither is ever used as a label.
- The sealed half is not looked at while choosing.
