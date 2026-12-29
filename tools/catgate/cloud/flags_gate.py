#!/usr/bin/env python3
"""Flag training crops whose label a model that never saw them contradicts.

    python flags_gate.py --runs /workspace/gate/runs --rung f \\
        --pack PACK --out /workspace/gate/flags.json

Reads the oof.json of each fold run (train_gate.py fold=K: trained without
fifth K, then asked about it). A crop is flagged when its held-out score is
on the far side of its label: a "cat" under LOW, a "not a cat" over HIGH.

Nothing is relabelled and nothing is dropped here. The flag list is an input
to a trial (flag_mode drop or down), and a list a person could review later.
A flagged crop is not proven wrong: some are exactly the hard crops the gate
must learn. Whether dropping them helps is what the trial measures.
"""
import argparse
import collections
import glob
import json
import os
import sys

LOW, HIGH = 0.05, 0.95


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--runs', required=True)
    ap.add_argument('--rung', default='f')
    ap.add_argument('--pack', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--low', type=float, default=LOW)
    ap.add_argument('--high', type=float, default=HIGH)
    a = ap.parse_args(argv)
    with open(os.path.join(a.pack, 'manifest.json')) as fh:
        folds = int(json.load(fh)['folds'])
    info = {}
    with open(os.path.join(a.pack, 'items.jsonl')) as fh:
        for line in fh:
            if line.strip():
                it = json.loads(line)
                info[it['uid']] = it
    p, seen = {}, set()
    for path in sorted(glob.glob(os.path.join(a.runs, a.rung + '_*',
                                              'oof.json'))):
        with open(path) as fh:
            doc = json.load(fh)
        seen.add(int(doc['fold']))
        for r in doc['rows']:
            p[r['uid']] = (r['label'], float(r['p']))
    missing = sorted(set(range(folds)) - seen)
    if missing:
        raise SystemExit('no held-out answers for fold(s) %s: the flag list '
                         'would cover only part of the crops' % missing)
    uids, by = [], collections.Counter()
    for uid, (label, v) in sorted(p.items()):
        if (label == 'cat' and v < a.low) or (label == 'not_cat'
                                              and v > a.high):
            uids.append(uid)
            it = info.get(uid, {})
            by['%s/%s' % (it.get('part'), it.get('kind'))] += 1
    doc = {'rule': 'held-out score under %g for a cat, over %g for a '
                   'not-cat' % (a.low, a.high),
           'scored': len(p), 'flagged': len(uids),
           'share': round(len(uids) / max(1, len(p)), 4),
           'by': dict(sorted(by.items())), 'uids': uids,
           'p': {u: round(p[u][1], 4) for u in uids}}
    tmp = a.out + '.part'
    with open(tmp, 'w') as fh:
        json.dump(doc, fh)
    os.replace(tmp, a.out)
    print('[gate] flagged %d of %d crops (%.1f%%): %s'
          % (len(uids), len(p), 100.0 * len(uids) / max(1, len(p)),
             dict(sorted(by.items()))), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
