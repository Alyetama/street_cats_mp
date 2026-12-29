"""Where a frame lives after the 2026 drive reorganisation.

Whole cell folders were copied to new drives and the originals removed, while
the frozen worklist and the gate model's parity.json keep the paths the
frames had when they were written (both are hash-pinned, so neither is
rewritten). The dog repo keeps the table of moves (its gitignored
data/photo_moves.csv, or $PHOTO_MOVES_FILE) and the helper that reads it,
tools/photo_moves.py. This module loads that helper, so the cat tools ask the
same table the dog tools and the dashboard's Sweep tab ask, and adds
resolve() for code that holds a frame PATH and not a (cell, drive) pair.

The dog repo is the one named in data/sweep/catsweep_local.json (dog_repo),
else the one data/gate/catgate_local.json's dog_gate_store sits in. Without
it, or without the table, or while a moved cell's new drive is not mounted,
every function returns what it was given, so this is a no-op on a machine
where nothing moved. Nothing here names a path.
"""
import importlib.util
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PM = False     # the dog repo's photo_moves module; None = not available


def _dog_repo():
    store = os.environ.get("CATSWEEP_STORE") or os.path.join(REPO, "data", "sweep")
    try:
        with open(os.path.join(store, "catsweep_local.json")) as fh:
            d = json.load(fh).get("dog_repo")
        if d:
            return d
    except (OSError, ValueError, AttributeError):
        pass
    try:
        with open(os.path.join(REPO, "data", "gate", "catgate_local.json")) as fh:
            s = json.load(fh)["dog_gate_store"]
        return os.path.dirname(os.path.dirname(os.path.dirname(s)))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _pm():
    global _PM
    if _PM is False:
        _PM = None
        dog = _dog_repo()
        src = os.path.join(dog, "tools", "photo_moves.py") if dog else None
        if src and os.path.isfile(src):
            try:
                spec = importlib.util.spec_from_file_location("dog_photo_moves", src)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                _PM = mod
            except Exception:  # noqa: BLE001  (another repo's file: never fatal here)
                _PM = None
    return _PM


def available():
    """True when the dog repo's move helper could be loaded."""
    return _pm() is not None


def pair_root(pair_roots, cell, drive):
    """The folder holding <cell>/ground_animal_images for a frame the worklist
    files under (cell, drive): its new home if that cell moved and is
    mounted, else pair_roots[(cell, drive)] (None when it has neither)."""
    pm = _pm()
    if pm is not None:
        return pm.pair_root(pair_roots, cell, drive)
    return pair_roots.get((cell, drive)) if pair_roots else None


def resolve(path):
    """`path` (<root>/<cell>/<folder>/<file>) where the file is now: the
    same tail under the cell's new root when the cell moved and the file is
    there, else `path` unchanged. Does not check that `path` itself is
    missing; call it after an open failed."""
    pm = _pm()
    if pm is None or not path:
        return path
    folder = os.path.dirname(path)
    celldir = os.path.dirname(folder)
    cell, root = os.path.basename(celldir), os.path.dirname(celldir)
    if not cell or not root:
        return path
    new = pm.cell_root(root, cell)
    if not new or new == root:
        return path
    cand = os.path.join(new, cell, os.path.basename(folder), os.path.basename(path))
    return cand if os.path.isfile(cand) else path


def read_bytes(path):
    """The file's bytes, from `path` or, when it is not there, from where the
    reorganisation put it. Raises the first OSError when neither opens."""
    try:
        with open(path, "rb") as fh:
            return fh.read()
    except FileNotFoundError:
        alt = resolve(path)
        if alt == path:
            raise
        with open(alt, "rb") as fh:
            return fh.read()
