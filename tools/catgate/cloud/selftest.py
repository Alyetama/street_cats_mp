#!/usr/bin/env python3
"""Checks of the gate kit that need no GPU.

    python selftest.py                 the arithmetic, the recipes, the rungs
    python selftest.py --fit PACK      also: a real fit of a few crops on the
                                       CPU, cut short and resumed, reloaded
                                       through production's loader, scored
                                       and compared (a minute or two)

--fit needs torch, transformers and the DINOv3 ViT-B weights in the local
Hugging Face cache. The model it leaves is marked a smoke fit: production
refuses to load one.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

FAILED = []


def check(name, ok, detail=''):
    print('%s %s%s' % ('ok  ' if ok else 'FAIL', name,
                       (' -- ' + str(detail)) if detail and not ok else ''),
          flush=True)
    if not ok:
        FAILED.append(name)


def metrics():
    import numpy as np
    import gate_metrics as GM
    # the cut that keeps 97% of 100 cats scored 0.00 .. 0.99 drops three
    p = np.arange(100) / 100.0
    t = GM.threshold_keeping(p)
    check('threshold keeps 95 of 100 cats', (p >= t).sum() == 95, t)
    check('threshold of no cats is 0.5', GM.threshold_keeping([]) == 0.5)
    rows = ([{'label': 'cat', 'kind': 'cat', 'short': 40, 'half': 'dev',
              'set': 's'}] * 4
            + [{'label': 'cat', 'kind': 'cat', 'short': 200, 'half': 'dev',
                'set': 's'}] * 4
            + [{'label': 'not_cat', 'kind': 'dog', 'short': 50, 'half': 'dev',
                'set': 's'}] * 4
            + [{'label': 'not_cat', 'kind': 'livestock', 'short': 90,
                'half': 'dev', 'set': 's'}] * 4
            + [{'label': 'not_cat', 'kind': 'not_cat', 'short': 90,
                'half': 'dev', 'set': 's', 'disputed': True}] * 2)
    p = np.array([.9, .9, .9, .2, .9, .9, .9, .9,
                  .8, .1, .1, .1, .6, .6, .1, .1, .99, .99])
    s = GM.summarise(rows, p, 0.5)
    c = s['at50']
    check('cats kept 7 of 8', abs(c['cats_kept'] - 7 / 8) < 1e-9)
    check('small cats kept 3 of 4', abs(c['small_cats_kept'] - 3 / 4) < 1e-9)
    check('dogs let through 1 of 4', abs(c['kinds']['dog']['passed'] - .25)
          < 1e-9)
    check('livestock let through 2 of 4',
          abs(c['kinds']['livestock']['passed'] - .5) < 1e-9)
    check('disputed crops are outside the main numbers',
          s['n_not_cat'] == 8 and s['n_disputed'] == 2
          and abs(c['not_cats_passed'] - 3 / 8) < 1e-9
          and c['disputed']['not_cats_passed'] == 1.0)
    t_eq, by = GM.by_set(rows, p)
    check('by_set has the set and the dev half', set(by) == {'s', 'dev'})
    check('McNemar: 0 against 6 is p 0.03125',
          abs(GM.mcnemar(0, 6) - 0.03125) < 1e-12)
    check('McNemar: equal counts is p 1', GM.mcnemar(5, 5) == 1.0)
    pa = np.array([.9] * 8 + [.9] * 8 + [.9, .9])
    pb = np.array([.9] * 8 + [.1] * 8 + [.9, .9])
    d = GM.paired(rows, pa, pb, 0.5, 0.5, reps=200)
    check('paired: B lets through 8 fewer not-cats',
          d['not_cats_passed']['only_a'] == 8
          and d['not_cats_passed']['only_b'] == 0
          and abs(d['not_cats_passed']['diff'] + 1.0) < 1e-9
          and d['cats_kept']['diff'] == 0.0)
    # store weights: one common cat (stands for 97 boxes) and three rare
    # ones (1 each). The cut must keep the common one and may drop the rare
    wr = [{'label': 'cat', 'kind': 'cat', 'short': 80, 'half': 'dev',
           'set': 's', 'sw': v} for v in (1, 1, 1, 97)] + [
          {'label': 'not_cat', 'kind': 'not_cat', 'short': 80, 'half': 'dev',
           'set': 's', 'sw': v} for v in (50, 1)]
    pw = np.array([.1, .2, .3, .9, .95, .05])
    t = GM.dev_threshold(wr, pw)
    check('weighted cut: keeps 97% of cats by weight, not by count',
          t == 0.9, t)
    sw_ = GM.summarise(wr, pw, t)['at50']
    check('weighted cats kept is the store share',
          abs(sw_['cats_kept'] - 0.97) < 1e-9 and sw_['cats_basis'] == 'store'
          and abs(sw_['cats_kept_raw'] - 0.25) < 1e-9)
    check('share of not-cats among what is let through',
          abs(sw_['store']['not_cat_share_of_passed'] - 50 / 147.0) < 1e-9)
    check('unweighted rows keep the plain count',
          c['cats_basis'] == 'count' and c['cats_kept_raw'] == c['cats_kept'])
    y = np.array([1, 1, 0, 0])
    check('AUC of a perfect ranking is 1',
          GM.auc(y, np.array([.9, .8, .2, .1])) == 1.0)
    check('AUC of all ties is 0.5', GM.auc(y, np.array([.5] * 4)) == 0.5)
    w = GM.wilson(0, 10)
    check('Wilson range of 0 of 10 starts at 0', w[0] == 0.0 and 0.2 < w[1]
          < 0.35, w)


def recipes():
    import yaml
    import numpy as np
    import train_gate as TG
    import plan_put
    import search_gate
    r, bad = TG.resolve({}, [])
    check('default recipe resolves', not bad, bad)
    check('default recipe is the previous gate\'s',
          (r['model'], r['framing'], r['res'], r['unfreeze'], r['stop_at'],
           r['batch'], r['lr_head'], r['lr_backbone'], r['layer_decay'],
           r['wd'], r['seed']) == ('vitl16', 'gate', 448, 4, 4, 16, 1e-3,
                                   2e-5, 0.8, 0.05, 0))
    for sets, what in ((['nope=1'], 'an unknown key'),
                       (['res=450'], 'a res off the patch grid'),
                       (['model=resnet'], 'an unknown model'),
                       (['parts=base,goats'], 'an unknown part'),
                       (['flag_mode=drop'], 'flag_mode without flags'),
                       (['stop_at=20'], 'stop_at past the schedule'),
                       (['framing=pad075'], 'an unknown framing'),
                       (['shrink_p=2'], 'shrink_p above 1')):
        _r, bad = TG.resolve({}, sets)
        check('refuses ' + what, bool(bad))
    r, bad = TG.resolve({'fold': 2}, [])
    check('a fold run holds its fold out, not val',
          not bad and r['holdout'] == 'none')
    for name in ('gate_r1.yaml', 'gate_folds.yaml', 'gate_r2.yaml'):
        path = os.path.join(HERE, name)
        with open(path) as fh:
            cfg = yaml.safe_load(fh)
        jobs = search_gate.trials_of(cfg)
        bad_all = []
        for run, sets, t in jobs:
            if sets.get('flags'):
                sets = dict(sets)       # the flag file exists only later
            _r, bad = TG.resolve(sets, [])
            bad_all += ['%s: %s' % (run, b) for b in bad]
            if not (t.get('label') and t.get('what')):
                bad_all.append('%s has no label or what' % run)
            if t.get('seed_of') and t['seed_of'] not in cfg['trials']:
                bad_all.append('%s repeats an unknown trial' % run)
        check('%s: %d trials resolve' % (name, len(jobs)), not bad_all,
              bad_all)
        rung, trials = plan_put.read_rung(path)
        check('%s: the backup list reads the same trial names' % name,
              rung == cfg['rung'] and trials == list(cfg['trials']))
    # which rows a recipe trains on
    items = []
    for i in range(40):
        items.append({'uid': 'u%d' % i, 'part': ('base', 'v1_cats', 'animals')[
            i % 3], 'old': i % 3 == 0 and i % 2 == 0,
            'label': 'cat' if i % 2 else 'not_cat',
            'split': 'val' if i % 5 == 0 else 'train', 'fold': i % 5,
            'short': 20 + 10 * i})
    a, _ = TG.resolve({}, [])
    tr, ev, _l = TG.choose(items, a, set())
    check('default: trains on train rows, scores val rows',
          all(t['split'] == 'train' for t in tr)
          and all(e['split'] == 'val' for e in ev)
          and len(tr) + len(ev) == 40)
    a, _ = TG.resolve({'parts': 'base'}, [])
    tr, ev, _l = TG.choose(items, a, set())
    check('parts=base trains on base only, still scores every val row',
          all(t['part'] == 'base' for t in tr) and len(ev) == 8)
    a, _ = TG.resolve({'parts': 'old'}, [])
    tr, _ev, _l = TG.choose(items, a, set())
    check('parts=old trains on the previous gate\'s rows only',
          tr and all(t['old'] for t in tr))
    a, _ = TG.resolve({'fold': 3}, [])
    tr, ev, _l = TG.choose(items, a, set())
    check('fold=3 trains without fold 3 and scores it',
          all(t['fold'] != 3 for t in tr) and all(e['fold'] == 3 for e in ev)
          and len(tr) + len(ev) == 40)
    a, _ = TG.resolve({'flags': 'x', 'flag_mode': 'drop'}, [])
    tr, _ev, left = TG.choose(items, a, {'u1', 'u2'})
    check('flag_mode=drop leaves the flagged rows out',
          not {'u1', 'u2'} & {t['uid'] for t in tr}
          and left['flagged, dropped'] == 2)
    # size weights
    ref = {'bands': [[0, 50], [50, 100], [100, 1e9]],
           'share': [0.5, 0.3, 0.2]}
    rows = [{'label': 'cat', 'short': s} for s in [20] * 2 + [70] * 3
            + [300] * 15] + [{'label': 'not_cat', 'short': s}
                             for s in [20] * 10 + [70] * 5 + [300] * 5]
    w = TG.size_weights(rows, ref, 1.0)
    y = np.array([r['label'] == 'cat' for r in rows])
    check('size weights: mean 1 in each class',
          abs(w[y].mean() - 1) < 1e-9 and abs(w[~y].mean() - 1) < 1e-9)
    check('size weights: rare small cats weigh more than common large ones',
          w[0] > w[-21] and w[0] / w[19] <= TG.SIZE_W[1] / TG.SIZE_W[0] + 1e-9)
    check('size weights off: all 1',
          (TG.size_weights(rows, ref, 0.0) == 1).all())
    # shrink
    arr = (np.arange(300 * 400 * 3) % 251).astype(np.uint8).reshape(
        300, 400, 3)
    s1 = TG.shrink(arr, 200, 400, np.random.default_rng([0, 7, 1, 5]))
    s2 = TG.shrink(arr, 200, 400, np.random.default_rng([0, 7, 1, 5]))
    f = max(s1.shape[:2]) / 400.0
    check('shrink: the box\'s short side lands in the small range',
          TG.SHRINK_TO[0] - 1 <= 200 * f <= TG.SHRINK_TO[1] + 1, 200 * f)
    check('shrink: the same crop and pass shrink the same way',
          s1.shape == s2.shape and (s1 == s2).all())
    # a capped copy of a larger file shrinks to the same box size
    s3 = TG.shrink(arr, 400, 800, np.random.default_rng([0, 7, 1, 5]))
    check('shrink: scale is taken against the file, not the capped copy',
          s3.shape == s1.shape)


def tiny_pack(src, dst, n_train=40, n_val=16, n_test=48):
    """A few crops of a real pack, as a pack of its own."""
    def rows(name):
        with open(os.path.join(src, name)) as fh:
            return [json.loads(line) for line in fh if line.strip()]
    with open(os.path.join(src, 'manifest.json')) as fh:
        man = json.load(fh)
    items, tests = rows('items.jsonl'), rows('tests.jsonl')

    def take(pool, n):
        d = [r for r in pool if r['label'] == 'cat'][:n // 2]
        o = [r for r in pool if r['label'] != 'cat'][:n - len(d)]
        return d + o
    it = take([r for r in items if r['split'] == 'train'], n_train) \
        + take([r for r in items if r['split'] == 'val'], n_val)
    te = take([r for r in tests if r['half'] == 'dev'], n_test)
    for f in man['framings']:
        os.makedirs(os.path.join(dst, f))
        os.makedirs(os.path.join(dst, 'tests', f))
        for r in it:
            shutil.copyfile(os.path.join(src, f, r['uid']),
                            os.path.join(dst, f, r['uid']))
        for r in te:
            shutil.copyfile(os.path.join(src, 'tests', f, r['uid']),
                            os.path.join(dst, 'tests', f, r['uid']))
    for name, rs in (('items.jsonl', it), ('tests.jsonl', te)):
        with open(os.path.join(dst, name), 'w') as fh:
            for r in rs:
                fh.write(json.dumps(r) + '\n')
    with open(os.path.join(dst, 'manifest.json'), 'w') as fh:
        json.dump(dict(man, name='tiny'), fh)
    return len(it), len(te)


def fit(pack, keep, work=None):
    tmp = tempfile.mkdtemp(prefix='gate_selftest_', dir=work)
    try:
        tiny = os.path.join(tmp, 'pack', 'tiny')
        n, nt = tiny_pack(pack, tiny)
        print('     tiny pack: %d training crops, %d test crops' % (n, nt))
        base = [sys.executable, os.path.join(HERE, 'train_gate.py'),
                '--pack', tiny, '--device', 'cpu', '--threads', '4',
                '--workers', '2', '--io-threads', '2', '--set',
                'model=vitb16', '--set', 'res=224', '--set', 'batch=8',
                '--set', 'epochs=2', '--set', 'size_match=1',
                '--set', 'shrink_p=0.5', '--set', 'limit=40']
        run = os.path.join(tmp, 'runs', 't_a')
        r = subprocess.run(base + ['--out', run, '--set', 'stop_at=2',
                                   '--check'],
                           capture_output=True, text=True)
        check('--check prints the plan and touches nothing',
              r.returncode == 0 and '"train"' in r.stdout
              and not os.path.exists(run), r.stderr[-300:])
        # two passes in one go
        r = subprocess.run(base + ['--out', run, '--set', 'stop_at=2'],
                           capture_output=True, text=True)
        check('a two-pass fit ends well', r.returncode == 0,
              (r.stdout + r.stderr)[-600:])
        need = ('recipe.json', 'results.csv', 'progress.json', 'scores.json',
                'summary.json', 'config.json', 'trainable.pt',
                'selfcheck.json', 'val_p.json', 'done', 'log.txt')
        miss = [f for f in need if not os.path.exists(os.path.join(run, f))]
        check('the run directory holds every file', not miss, miss)
        check('the resume file is gone after a finished run',
              not os.path.exists(os.path.join(run, 'ckpt.pt')))
        if FAILED:
            return
        with open(os.path.join(run, 'selfcheck.json')) as fh:
            sc = json.load(fh)
        check('reload through production\'s loader reproduces the answers',
              sc['reload_max_abs_dp'] <= 2e-3, sc['reload_max_abs_dp'])
        with open(os.path.join(run, 'progress.json')) as fh:
            pr = json.load(fh)
        check('progress.json ends at done', pr['phase'] == 'done'
              and pr['pass'] == 2)
        with open(os.path.join(run, 'results.csv')) as fh:
            lines = fh.read().strip().split('\n')
        check('results.csv has one row per pass and the dev columns',
              len(lines) == 3 and 'dev_eq_macro' in lines[0]
              and 'dev_50_cats' in lines[0], lines[0][:200])
        # the same two passes, cut after the first and resumed
        run_b = os.path.join(tmp, 'runs', 't_b')
        env = dict(os.environ, GATE_SELFTEST_STOP_AFTER='1')
        r = subprocess.run(base + ['--out', run_b, '--set', 'stop_at=2'],
                           capture_output=True, text=True, env=env)
        check('a run cut after pass 1 leaves its resume file',
              r.returncode != 0 and os.path.exists(os.path.join(
                  run_b, 'ckpt.pt')), (r.stdout + r.stderr)[-300:])
        r = subprocess.run(base + ['--out', run_b, '--set', 'stop_at=2'],
                           capture_output=True, text=True)
        check('the resumed run ends well', r.returncode == 0
              and 'resumed after pass 1' in r.stdout,
              (r.stdout + r.stderr)[-600:])
        with open(os.path.join(run_b, 'scores.json')) as fh:
            pb = json.load(fh)['p']
        with open(os.path.join(run, 'scores.json')) as fh:
            pa = json.load(fh)['p']
        gap = max(abs(pa[u] - pb[u]) for u in pa)
        check('cut and resumed gives the answers of the uncut run',
              gap <= 1e-3, gap)
        # a fold run
        run_f = os.path.join(tmp, 'runs', 'f_fold0')
        r = subprocess.run(base + ['--out', run_f, '--set', 'stop_at=1',
                                   '--set', 'fold=0'],
                           capture_output=True, text=True)
        ok = r.returncode == 0 and os.path.exists(os.path.join(run_f,
                                                               'oof.json'))
        check('a fold run writes its held-out answers', ok,
              (r.stdout + r.stderr)[-600:])
        # the scorer, and the comparison
        s1 = os.path.join(tmp, 'a.json')
        r = subprocess.run([sys.executable, os.path.join(HERE,
                                                         'score_gate.py'),
                            'score', '--model', run, '--pack', tiny, '--out',
                            s1, '--device', 'cpu', '--workers', '2'],
                           capture_output=True, text=True)
        check('score_gate scores the run', r.returncode == 0,
              (r.stdout + r.stderr)[-600:])
        if r.returncode == 0:
            with open(s1) as fh:
                ps = json.load(fh)['p']
            gap = max(abs(pa[u] - ps[u]) for u in pa)
            check('the scorer and the trainer agree on every test crop',
                  gap <= 2e-3, gap)
        r = subprocess.run([sys.executable, os.path.join(HERE,
                                                         'score_gate.py'),
                            'score', '--model', run, '--pack', tiny, '--out',
                            s1 + '.x', '--halves', 'dev,sealed', '--device',
                            'cpu'], capture_output=True, text=True)
        check('the sealed half is refused without --open-sealed',
              r.returncode != 0 and 'open-sealed' in r.stderr)
        r = subprocess.run([sys.executable, os.path.join(HERE,
                                                         'score_gate.py'),
                            'compare', s1, os.path.join(run_b,
                                                        'scores.json'),
                            '--pack', tiny], capture_output=True, text=True)
        check('compare joins two reports', r.returncode == 0
              and 'dev' in r.stdout, (r.stdout + r.stderr)[-400:])
    finally:
        if keep:
            print('     kept: %s' % tmp)
        else:
            shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--fit', metavar='PACK')
    ap.add_argument('--keep', action='store_true')
    ap.add_argument('--work', help='where the scratch runs go (default: '
                    'the system temporary directory)')
    a = ap.parse_args()
    metrics()
    recipes()
    if a.fit:
        fit(a.fit, a.keep, a.work)
    print('%d check(s) failed: %s' % (len(FAILED), FAILED) if FAILED
          else 'all checks passed')
    return 1 if FAILED else 0


if __name__ == '__main__':
    sys.exit(main())
