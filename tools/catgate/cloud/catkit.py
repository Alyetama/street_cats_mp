"""The production modules the cat-gate kit calls, set up for cats.

The network, the pixels and the optimiser are the dog pipeline's
leash_vit.py and train_leash_vit.py (vendor/, copied unchanged): the cat
repo's catgate_vit.py is a port of the first with the same network and the
same pixel path, and a state dict written by one loads in the other. Two
things differ for cats and are set here: the framings a crop can be cut in
(`gate` is what the cat store cuts; `pad050` is the dog leash framing, kept
as a trial) and the kind a saved model's config carries.

catgate_vit.read_config on the prediction PC reads a model only when it is
ViT-L in the `gate` framing. A final model of another size or framing needs
that loader widened first; the board says so beside such a trial.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, 'vendor')):
    if os.path.isfile(os.path.join(p, 'leash_vit.py')) and p not in sys.path:
        sys.path.insert(0, p)

import leash_vit as lv                    # noqa: E402  (sets HF offline)
import train_leash_vit as T               # noqa: E402,F401

lv.FRAMINGS = {'gate': None, 'pad050': 0.5}
lv.KIND = 'dinov3-catgate'
