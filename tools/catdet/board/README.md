# Cat detector training board

One page that shows what the rented GPU is doing: setup, the short trials,
the final run, what it has cost, and the frozen tests. A copy of the dog
project's board (its `tools/detect/board/`) with the cat runs' names and the
cat scorer's numbers.

```bash
python tools/catdet/board/board.py --host <machine address> --port <ssh port> --key <ssh key> \
  --price <dollars per hour> --credit <spending limit>
```

Then open `http://127.0.0.1:8778/`. `--bind <address>` (repeatable) chooses
the interfaces served; once given it replaces the default, so name
`127.0.0.1` as well to keep it. `--offline` serves the last picture
after the machine is gone.

Every minute it reads small text files on the machine over SSH (results
tables, settings, log tails, score summaries) and writes `out/board.json` and
a self-contained `out/index.html`. Nothing here holds an address or a key;
`out/` is ignored by git.

The Frozen tests card is the one to decide by. Its first row lets each
detector pick its own confidence, the lowest that still marks at most 5% of
the dogs as cats, and shows the cats found there. Validation scores on the
trial cards average the cat and the dog class and only show that a run is
learning.

Run names and their plain-word labels are in `META` at the top of
`board.py`; a new rung needs an entry there and in `RUNGS`.

## The Cat gate tab

The page has two tabs. "Detector" is everything above. "Cat gate" follows the
gate's training (`tools/catgate/cloud/`), which runs on its own machine:

```bash
python tools/catdet/board/board.py --offline \
  --gate-host <machine address> --gate-port <ssh port> --gate-key <ssh key> \
  --gate-price <dollars per hour> --gate-credit <spending limit>
```

Add `--gate-root <folder>` when the gate kit does not live in `/workspace`
on its machine (deployed with `ROOT=...`, beside another kit).

`--offline` says the detector's machine is gone; the gate machine is still
read every minute, and its last picture is kept in `out/gate.json`. Without
`--gate-host` (or with `--gate-offline`) the tab shows that last picture and
what was prepared on this PC, `out/gate_local.json`, written by
`tools/catgate/build_gate2.py local`. The page is written again whenever one
of those two files changes.

Trial names and descriptions are not in `board.py`: they are read from the
kit's rung files on the machine (`/workspace/kit/gate_*.yaml`, the `label`
and `what` of each rung and trial). The first cat gate, the model to beat, is
the score report named `gen1`.
