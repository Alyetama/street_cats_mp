#!/usr/bin/env python3
"""Run every trial of a gate rung file, one after another on the one GPU,
then print what each scored on the working half of the frozen tests.

    python search_gate.py /workspace/kit/gate_r1.yaml

A trial is train_gate.py started with the rung's `base.set`, then the
trial's own `set`, under the run name <rung>_<trial>. A finished trial (its
`done` file) is never run again, and one cut short resumes from its last
finished pass: starting this again continues the rung. A trial that fails is
written down and the rung goes on.

Environment: PACK (the unpacked gate pack), GATE_RUNS (default
/workspace/gate/runs), TRAIN_ARGS (extra train_gate.py options).

Every line this prints starts with [gate]: the board shows them.
"""
import csv
import json
import os
import shlex
import subprocess
import sys
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.environ.get('GATE_RUNS', '/workspace/gate/runs')


def say(text):
    print('[gate] %s %s' % (time.strftime('%m-%d %H:%M', time.gmtime()),
                            text), flush=True)


def trials_of(cfg):
    """[(run name, recipe overrides, trial)] of a rung file."""
    base = (cfg.get('base') or {}).get('set') or {}
    out = []
    for name, t in cfg['trials'].items():
        t = t or {}
        sets = dict(base)
        sets.update(t.get('set') or {})
        out.append(('%s_%s' % (cfg['rung'], name), sets, t))
    return out


def last_row(run_dir):
    path = os.path.join(run_dir, 'results.csv')
    if not os.path.exists(path):
        return None
    rows = list(csv.DictReader(open(path)))
    if not rows:
        return None

    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None
    return {k: num(v) for k, v in rows[-1].items()}


COLS = (('dev_50_cats', 'cats'), ('dev_50_small', 'small'),
        ('dev_eq_passed', 'passed'), ('dev_eq_macro', 'passed*'),
        ('v1_hits_eq_dog', 'dogs v1'), ('v2_hits_eq_dog', 'dogs v2'),
        ('animals_eq_other_animal', 'animals'),
        ('old_test_eq_object', 'objects'), ('val_ba', 'val'))


def table(names):
    lines = ['%-22s ' % 'trial' + ' '.join('%9s' % c[1] for c in COLS)
             + '  passes']
    rows = []
    for n in names:
        r = last_row(os.path.join(RUNS, n))
        done = os.path.exists(os.path.join(RUNS, n, 'done'))
        rows.append((n, r, done))
    for n, r, done in sorted(rows, key=lambda x: (
            x[1] is None, (x[1] or {}).get('dev_eq_macro') or 9)):
        if r is None:
            lines.append('%-22s no results' % n)
            continue
        lines.append('%-22s ' % n + ' '.join(
            '%9s' % ('' if r.get(c[0]) is None else '%.4f' % r[c[0]])
            for c in COLS) + '  %d%s' % (r.get('epoch') or 0,
                                         '' if done else ' UNFINISHED'))
    lines.append('cats, small: real cats kept at the cut 0.5 (higher is '
                 'better). The rest: let through as a cat at the cut that '
                 'keeps 95% of cats (lower is better); passed* counts each '
                 'kind of not-cat once; dogs v1 / v2 are dogs under a box of '
                 'the cat detector in use / the new one.')
    return '\n'.join(lines)


def main():
    path = sys.argv[1]
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    pack = os.environ.get('PACK')
    if not pack or not os.path.isfile(os.path.join(pack, 'items.jsonl')):
        raise SystemExit('PACK does not name an unpacked gate pack')
    os.makedirs(RUNS, exist_ok=True)
    jobs = trials_of(cfg)
    say('rung %s: %d trials' % (cfg['rung'], len(jobs)))
    failed = []
    for name, sets, _t in jobs:
        out = os.path.join(RUNS, name)
        if os.path.exists(os.path.join(out, 'done')):
            say('%s already done' % name)
            continue
        cmd = [sys.executable, os.path.join(HERE, 'train_gate.py'),
               '--pack', pack, '--out', out,
               '--params-json', json.dumps(sets)] + shlex.split(
                   os.environ.get('TRAIN_ARGS', ''))
        say('start %s: %s' % (name, json.dumps(sets)))
        t0 = time.time()
        with open(out + '.log', 'a') as logf:
            rc = subprocess.call(cmd, stdout=logf, stderr=subprocess.STDOUT)
        if rc != 0:
            failed.append(name)
            say('%s FAILED (%d) after %.0f min, see %s.log'
                % (name, rc, (time.time() - t0) / 60, out))
        else:
            r = last_row(out) or {}
            say('%s finished in %.0f min: cats kept %s, let through %s'
                % (name, (time.time() - t0) / 60,
                   '%.3f' % r['dev_50_cats'] if r.get('dev_50_cats')
                   is not None else '-',
                   '%.3f' % r['dev_eq_macro'] if r.get('dev_eq_macro')
                   is not None else '-'))
    text = table([n for n, _, _ in jobs])
    print(text, flush=True)
    out = os.path.join(RUNS, '%s_summary' % cfg['rung'])
    with open(out + '.txt', 'w') as fh:
        fh.write(text + '\n')
    with open(out + '.json', 'w') as fh:
        json.dump({'rung': cfg['rung'], 'failed': failed,
                   'trials': {n: last_row(os.path.join(RUNS, n))
                              for n, _, _ in jobs}}, fh, indent=1)
    say('rung %s ended, %d failed' % (cfg['rung'], len(failed)))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
