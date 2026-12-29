#!/usr/bin/env python3
"""Score a cat-gate model on the frozen tests of a gate pack, and compare
two such reports.

    python score_gate.py score --model MODEL_DIR --pack PACK --out A.json
    python score_gate.py score ... --halves dev,continuity,sealed --open-sealed
    python score_gate.py compare A.json B.json --pack PACK [--out C.json]

A model directory is what leash_vit.load reads (config.json, trainable.pt):
a run of train_gate.py, or the gate trained on the prediction PC. It is
scored through production's own forward, on the crops cut in the model's own
framing.

THE SEALED HALF is read only with --open-sealed, and every opening is
written to <pack>/../sealed_openings.jsonl: it is meant to be looked at once,
for the final choice. The cut that keeps 95% of cats is always taken on the
working (dev) half and carried to the sealed half unchanged.

`compare` needs no GPU: it joins two reports on their crops and gives, per
set, the difference in cats kept and in not-cats let through with a bootstrap
range, and McNemar's test on which crops each model gets right.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import gate_metrics as GM                 # noqa: E402


def read_jsonl(path):
    out = []
    with open(path) as fh:
        for line in fh:
            if line.strip():
                out.append(json.loads(line))
    return out


def write_json(path, doc, **kw):
    tmp = path + '.part'
    with open(tmp, 'w') as fh:
        json.dump(doc, fh, **kw)
    os.replace(tmp, path)


def score(a):
    from catkit import lv, T
    halves = [h for h in a.halves.split(',') if h]
    if 'sealed' in halves and not a.open_sealed:
        raise SystemExit('the sealed half is read only with --open-sealed')
    with open(os.path.join(a.model, 'config.json')) as fh:
        cfg0 = json.load(fh)
    lv.MODEL_ID = cfg0['model_id']       # production's loader reads this
    name = a.name or os.path.basename(os.path.normpath(a.model))
    rows = [t for t in read_jsonl(os.path.join(a.pack, 'tests.jsonl'))
            if t['half'] in halves]
    if not rows:
        raise SystemExit('no test rows in halves %s' % halves)
    if 'sealed' in halves:
        with open(os.path.join(os.path.dirname(os.path.normpath(a.pack)),
                               'sealed_openings.jsonl'), 'a') as fh:
            fh.write(json.dumps({'model': name, 'at': time.strftime(
                '%Y-%m-%dT%H:%M:%SZ', time.gmtime())}) + '\n')
    net, cfg, dev = lv.load(a.model, a.device,
                            allow_smoke=bool(cfg0.get('smoke')))
    fwd = lv.Forward(net, cfg, dev)
    res, framing = int(cfg['res']), cfg['framing']
    t0 = time.time()
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(a.workers) as ex:
        arrs = list(ex.map(lambda r: T.decode_cached(T.read_file(
            os.path.join(a.pack, 'tests', framing, r['uid'])), res), rows))
    t1 = time.time()
    p = T.predict(fwd, net, arrs, res, a.workers)
    secs = time.time() - t1
    t_eq = a.t_eq
    if t_eq is None and not any(r['half'] == 'dev' for r in rows):
        raise SystemExit('no dev rows to take the 95%-of-cats cut on: pass '
                         '--t-eq from the model\'s dev report')
    t_eq, sets = GM.by_set(rows, p, t_eq)
    doc = {'model': name, 'pack': os.path.basename(os.path.normpath(a.pack)),
           'halves': halves, 't_eq': t_eq, 'val': None, 'sets': sets,
           'config': {k: cfg.get(k) for k in ('model_id', 'framing', 'res',
                                              'unfreeze', 'stop_at')},
           'seconds_load': round(t1 - t0, 1), 'seconds_score': round(secs, 1),
           'img_s': round(len(rows) / secs, 1) if secs else None,
           'p': {r['uid']: round(float(v), 5) for r, v in zip(rows, p)}}
    write_json(a.out, doc)
    for s in ('dev', 'sealed'):
        if s in sets:
            c = sets[s]['at50']
            print('%s %s: cats kept %.3f, not-cats let through %.3f (at the '
                  '95%% cut %.3f: %.3f)' % (
                      name, s, c['cats_kept'], c['not_cats_passed'], t_eq,
                      sets[s]['at_eq']['not_cats_passed']), flush=True)
    return 0


def compare(a):
    import numpy as np
    with open(a.a) as fh:
        A = json.load(fh)
    with open(a.b) as fh:
        B = json.load(fh)
    rows = [t for t in read_jsonl(os.path.join(a.pack, 'tests.jsonl'))
            if t['uid'] in A['p'] and t['uid'] in B['p']]
    if not rows:
        raise SystemExit('the two reports share no crop')
    out = {'a': A.get('model') or A.get('run'),
           'b': B.get('model') or B.get('run'), 'n': len(rows), 'sets': {}}
    groups = {}
    for r in rows:
        groups.setdefault(r['set'], []).append(r)
        if r['half'] in ('dev', 'sealed'):
            groups.setdefault(r['half'], []).append(r)
    for name, rs in sorted(groups.items()):
        pa = np.array([A['p'][r['uid']] for r in rs])
        pb = np.array([B['p'][r['uid']] for r in rs])
        out['sets'][name] = {
            'at50': GM.paired(rs, pa, pb, 0.5, 0.5),
            'at_eq': GM.paired(rs, pa, pb, A['t_eq'], B['t_eq'])}
        e = out['sets'][name]['at_eq']
        line = '%-10s' % name
        for k, label in (('cats_kept', 'cats kept'),
                         ('not_cats_passed', 'not-cats let through')):
            if k in e:
                line += '  %s %.3f -> %.3f (%+.3f, %.3f..%.3f, p %.3g)' % (
                    label, e[k]['a'], e[k]['b'], e[k]['diff'],
                    e[k]['ci'][0], e[k]['ci'][1], e[k]['p'])
        print(line, flush=True)
    if a.out:
        write_json(a.out, out, indent=1)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__.split('\n')[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('score')
    s.add_argument('--model', required=True)
    s.add_argument('--pack', required=True)
    s.add_argument('--out', required=True)
    s.add_argument('--name')
    s.add_argument('--halves', default='dev,continuity')
    s.add_argument('--open-sealed', action='store_true')
    s.add_argument('--t-eq', type=float, default=None)
    s.add_argument('--device', default='cuda')
    s.add_argument('--workers', type=int, default=8)
    s.set_defaults(fn=score)
    c = sub.add_parser('compare')
    c.add_argument('a')
    c.add_argument('b')
    c.add_argument('--pack', required=True)
    c.add_argument('--out')
    c.set_defaults(fn=compare)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == '__main__':
    sys.exit(main())
