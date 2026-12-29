# street_cats_mp

Finding street cats in Mapillary street-level photos: a detector, a second
model that checks each detection, and a review dashboard where people label
the pictures both models learn from. It is the cat counterpart of
[street_dogs_mp](https://github.com/Alyetama/street_dogs_mp) and reuses that
project's sweep and photo store.

This repository holds code and documentation only. Photos, labels, databases,
datasets and model weights are never tracked (see [What is not here](#what-is-not-here)).

## How it fits together

```
candidate mining        which frames are worth a person's time
        |
review dashboard        people label crops: cat, dog, other animal, not an animal, unsure
        |
detector dataset        built from the human labels only, test uploaders set aside first
        |
detector training       on a rented GPU; nothing trains on the prediction PC
        |
sweep                   the detector over every harvested frame, into a store of its own
        |
cat gate                a fine-tuned DINOv3 classifier judges every box: cat or not a cat
        |
map                     the boxes the gate kept, binned, on the dashboard's Map tab
```

Every model is trained on human labels. Test photos are reserved by uploader
before anything is built, so a model is never tested on photos from an
uploader it was trained on.

## Layout

| path | what it is |
|---|---|
| `dashboard/` | The review dashboard (`catreview`, Flask): review, map, datasets, sweep progress, sweep sample, models. [dashboard/README.md](dashboard/README.md) |
| `docs/dashboard.md` | How to run, serve and operate the dashboard: accounts, roles, export, backups |
| `docs/candidate_mining.md` | How the first review queues were mined when there was not one verified cat label |
| `docs/catdet_v1_sweep_review.md` | Review of the first detector's sweep, and what the second detector was built to fix |
| `tools/catdet/` | Detector datasets (whole frames, then two-class tiles), their checks, and the training command. [README](tools/catdet/README.md) |
| `tools/catdet/cloud/` | The kit that trains and scores the detector on a rented GPU. [README](tools/catdet/cloud/README.md) |
| `tools/catdet/board/` | A one-page board that follows a rented machine while it trains. [README](tools/catdet/board/README.md) |
| `tools/catgate/` | The cat gate: crop datasets, checks, training, scoring, prediction. [README](tools/catgate/README.md) |
| `tools/catgate/cv/` | The pre-registered cross-validation that chose the gate's architecture. [README](tools/catgate/cv/README.md) |
| `tools/catgate/cloud/` | The kit that trains the second-generation gate on a rented GPU. [README](tools/catgate/cloud/README.md) |
| `tools/catsweep/` | The sweep, the gate pass over a sweep store, and the files the dashboard's Map and Sweep sample tabs read. [README](tools/catsweep/README.md) |
| `tools/catdemo/` | The separate process the dashboard's Models tab starts to try a model on one picture |
| `tools/check_no_machine_paths.py` | Fails if anything git would commit names one machine |
| `deploy/` | A systemd unit template for the dashboard |

## Running the dashboard

It needs Python 3.9 or later with the packages pinned in
`dashboard/requirements.txt` (Flask, Pillow, pyarrow, pandas). No GPU, no torch.

```bash
pip install -r dashboard/requirements.txt
cp dashboard/local.example.json dashboard/local.json    # then edit it, see below
python dashboard/run_dashboard.py useradd <your-name> --role owner   # the first account
python dashboard/run_dashboard.py serve --host 127.0.0.1 --port 8611 --annotator <your-name>
```

Then open `http://127.0.0.1:8611/`. Review queues are parquet files named
`queue_*.parquet` under `data/candidates/`; startup imports every one it finds.
`docs/dashboard.md` has the rest: roles, invitations, export, backups, and how
to serve it behind a tunnel.

To check an installation without any real data:

```bash
python dashboard/run_dashboard.py selftest
```

It builds a synthetic queue in a temporary folder and runs several hundred
checks against it.

## Settings that belong to one machine

Nothing tracked here names an account, a drive or an address. What is only
true of the machine the code runs on goes in `dashboard/local.json`, which git
ignores. `dashboard/local.example.json` shows the keys:

| key | what it is |
|---|---|
| `image_roots` | Directories pictures may be served from. A frame outside them answers 403 |
| `train_python` | The interpreter that can train (never the dashboard's own) |
| `reserved_usernames` | Names nobody may register, besides the built-in ones |
| `dogs_repo` | The dog project's checkout, for the selftest's check that nothing was written there |

A checkout without the file still runs and serves pictures from its own
project root only. The tools keep their own machine-local files beside their
data, also ignored (for example `data/sweep/catsweep_local.json`, which names
the dog project's checkout and the sweep's interpreter).

## The models

The tools are written to be run in order, and each folder's README gives that
order. In short:

1. **Detector.** `tools/catdet/` builds a YOLO dataset from the human labels,
   checks it (the checks are themselves tested by breaking each rule on a copy)
   and prints the training command. The second generation is cut into
   native-resolution tiles with two classes, cat and dog, and is trained with
   the kit in `tools/catdet/cloud/`.
2. **Sweep.** `tools/catsweep/catsweep.py` runs a detector over every frame,
   through the dog project's sweep, into `data/sweep*/`.
3. **Cat gate.** A detector alone marks many dogs and other animals as cats.
   `tools/catsweep/catgate_sweep.py` runs the gate over a store's boxes and
   keeps the ones it judges to be cats.
4. **Map and samples.** `tools/catsweep/catmap.py` and `catsample.py` write
   the files the dashboard's Map and Sweep sample tabs read.

The cloud kits copy small files to a rented machine and move data through
pre-signed links. No key or address is stored in them.

## Checks before a push

```bash
python tools/check_no_machine_paths.py             # what git would commit now
python tools/check_no_machine_paths.py --history   # every version ever committed
```

Both must print `clean`. To have git run the second one on every push, put it
in `.git/hooks/pre-push`.

## What is not here

- **Photos.** They are Mapillary street-level images, read from local drives.
- **Labels and accounts.** The annotation database, its journal, the accounts
  database and the session key all live under `data/`.
- **Datasets and model weights.** Everything under `data/` and `models/`.

`.gitignore` keeps all of them out, along with any `.env`, key, parquet or
SQLite file.

## Licence

MIT. See [LICENSE](LICENSE).
