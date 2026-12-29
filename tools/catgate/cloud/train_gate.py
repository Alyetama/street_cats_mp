#!/usr/bin/env python3
"""Train one cat-gate model on a gate pack, on a rented GPU.

    python train_gate.py --pack /workspace/pack/<name> --out RUN_DIR \\
        [--params-json '{...}'] [--set KEY=VALUE ...]

The network, the pixels and the optimiser are production's: catkit.py
brings in leash_vit.py and train_leash_vit.py (vendor/), which the cat
repo's catgate_vit.py is a port of, and this calls their functions. Only what a
search on a rented machine needs is added here:

  model       any DINOv3 backbone of MODELS, by its short name
  parts       which parts of the pack are trained on: base, animals,
              v1_cats, v1_animals, v1_dogs, v2_* (v1, v2, all name groups;
              `old` = only the rows the first gate was fit on)
  size_match  per-crop loss weights that pull the mix of crop sizes toward
              the store's (0 = off, 1 = matched)
  shrink_p    a large crop is shown small now and then, both classes alike
  flags       crops a held-out model contradicts strongly: kept, dropped or
              down-weighted. Nothing is relabelled.
  fold        train without one fold and score it (out-of-fold answers)
  per pass    validation and the DEV half of the frozen tests are scored
              after every pass. The sealed half is never read here.
  resume      a run cut short continues from its last finished pass

A run directory holds recipe.json, log.txt, results.csv (one row per pass),
progress.json (rewritten while it trains: what the board reads), scores.json
(the last pass on the dev tests, every crop's p), config.json + trainable.pt
(the model, in the form leash_vit.load reads), selfcheck.json and `done`.

The frames are not on a rented machine, so the check that re-cuts crops from
their frames cannot run here. The reload check does: the saved model, loaded
back by production's loader, must reproduce its own answers. selfcheck.json
names 64 training crops and the p the model gave them, so the frames check
can be run on the prediction PC before the model judges anything.
"""
import argparse
import csv
import gc
import io
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import gate_metrics as GM                 # noqa: E402
from catkit import lv, T                  # noqa: E402  (sets HF offline)
import numpy as np                        # noqa: E402
from PIL import Image                     # noqa: E402

MODELS = {
    'vits16': 'facebook/dinov3-vits16-pretrain-lvd1689m',
    'vitb16': 'facebook/dinov3-vitb16-pretrain-lvd1689m',
    'vitl16': 'facebook/dinov3-vitl16-pretrain-lvd1689m',
    'vith16plus': 'facebook/dinov3-vith16plus-pretrain-lvd1689m',
}
LABELS = {'cat': 1, 'not_cat': 0}
PARTS = ('base', 'animals', 'v1_cats', 'v1_animals', 'v1_dogs', 'v2_cats',
         'v2_animals', 'v2_dogs', 'old')
# short names for groups of parts
GROUPS = {'v1': ('v1_cats', 'v1_animals', 'v1_dogs'),
          'v2': ('v2_cats', 'v2_animals', 'v2_dogs'),
          'all': PARTS[:-1]}


def parts_of(text):
    """The parts a comma list names, groups spelled out; None if a name is
    unknown."""
    out = []
    for p in (x for x in str(text).split(',') if x):
        if p in GROUPS:
            out += GROUPS[p]
        elif p in PARTS:
            out.append(p)
        else:
            return None
    return out or None



# The previous gate's recipe (train_leash_vit.RECIPE), then what is new.
RECIPE = (
    ('model', str, 'vitl16'),
    ('framing', str, 'gate'),
    ('res', int, 448),
    ('unfreeze', int, 4),
    ('epochs', int, 12),
    ('stop_at', int, 4),
    ('batch', int, 16),
    ('lr_head', float, 1e-3),
    ('lr_backbone', float, 2e-5),
    ('layer_decay', float, 0.8),
    ('wd', float, 0.05),
    ('warmup_epochs', float, 1.0),
    ('clip', float, 1.0),
    ('head_dropout', float, 0.1),
    ('seed', int, 0),
    ('eval_batch', int, 0),
    ('parts', str, 'all'),
    ('holdout', str, 'val'),
    ('fold', int, -1),
    ('size_match', float, 0.0),
    ('shrink_p', float, 0.0),
    ('flags', str, ''),
    ('flag_mode', str, 'keep'),
    ('flag_weight', float, 0.25),
    ('label_smooth', float, 0.0),
    ('limit', int, 0),
)
SIZE_W = (0.25, 8.0)       # a size weight is held inside this range
SHRINK_FROM = 96           # px: a box this small on its short side or
SHRINK_TO = (16, 64)       # smaller is never shrunk; targets are log-uniform
SELFCHECK_N = 64
LOG = None


def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    if LOG:
        with open(LOG, 'a') as fh:
            fh.write(s + '\n')


def write_json(path, doc, **kw):
    tmp = path + '.part'
    with open(tmp, 'w') as fh:
        json.dump(doc, fh, **kw)
    os.replace(tmp, path)


def read_jsonl(path):
    out = []
    with open(path) as fh:
        for line in fh:
            if line.strip():
                out.append(json.loads(line))
    return out


# ── the recipe ──────────────────────────────────────────────────────────────
def resolve(params=None, sets=()):
    """(recipe, problems): defaults, then --params-json, then --set. Every
    unknown key is refused by name."""
    kinds = {k: t for k, t, _ in RECIPE}
    out = {k: d for k, _, d in RECIPE}
    bad = []
    given = dict(params or {})
    for item in sets:
        key, sep, value = str(item).partition('=')
        if not sep:
            bad.append('--set wants KEY=VALUE, got %r' % (item,))
            continue
        given[key.strip()] = value
    for key in sorted(given):
        if key not in kinds:
            bad.append('%s is not a recipe key (%s)'
                       % (key, ', '.join(k for k, _, _ in RECIPE)))
            continue
        try:
            out[key] = T._coerce(key, given[key], kinds[key])
        except ValueError as e:
            bad.append(str(e))
    if bad:
        return out, bad
    if out['model'] not in MODELS:
        bad.append('model %r is not one of %s' % (out['model'],
                                                  sorted(MODELS)))
    if out['framing'] not in lv.FRAMINGS:
        bad.append('framing %r is not one of %s' % (out['framing'],
                                                    sorted(lv.FRAMINGS)))
    if parts_of(out['parts']) is None:
        bad.append('parts %r: a comma list of %s' % (
            out['parts'], PARTS + tuple(GROUPS)))
    if out['holdout'] not in ('val', 'none'):
        bad.append('holdout is val or none, not %r' % (out['holdout'],))
    if out['flag_mode'] not in ('keep', 'drop', 'down'):
        bad.append('flag_mode is keep, drop or down')
    if out['flag_mode'] != 'keep' and not out['flags']:
        bad.append('flag_mode %s needs flags=<file>' % out['flag_mode'])
    for key in ('epochs', 'stop_at', 'batch', 'res'):
        if out[key] < 1:
            bad.append('%s is at least 1' % key)
    for key in ('unfreeze', 'seed', 'eval_batch', 'limit'):
        if out[key] < 0:
            bad.append('%s is not negative' % key)
    for key in ('lr_head', 'lr_backbone', 'clip'):
        if out[key] <= 0:
            bad.append('%s is above 0' % key)
    for key in ('size_match', 'shrink_p', 'flag_weight'):
        if not 0 <= out[key] <= 1:
            bad.append('%s is from 0 to 1' % key)
    if not 0 <= out['label_smooth'] < 0.5:
        bad.append('label_smooth is from 0 to below 0.5')
    if not 0 < out['layer_decay'] <= 1:
        bad.append('layer_decay is above 0 and at most 1')
    if out['res'] % 16:
        bad.append('res is a multiple of the 16 px patch')
    if out['fold'] >= 0 and out['holdout'] != 'none':
        out['holdout'] = 'none'      # a fold run holds its fold out instead
    if not bad and out['stop_at'] > out['epochs']:
        bad.append('stop_at is past the end of the schedule')
    return out, bad


# ── the pack ────────────────────────────────────────────────────────────────
def load_pack(pack):
    with open(os.path.join(pack, 'manifest.json')) as fh:
        man = json.load(fh)
    return man, read_jsonl(os.path.join(pack, 'items.jsonl')), \
        read_jsonl(os.path.join(pack, 'tests.jsonl'))


def choose(items, a, flags):
    """(train rows, scored rows, what was left out {reason: n})."""
    parts = set(parts_of(a['parts']))
    left = {}

    def skip(why):
        left[why] = left.get(why, 0) + 1

    used = []
    for it in items:
        if not (it['part'] in parts or ('old' in parts and it.get('old'))):
            skip('part ' + it['part'])
            continue
        if it['label'] not in LABELS:
            skip('label')
            continue
        used.append(it)
    if a['fold'] >= 0:
        tr = [it for it in used if it['fold'] != a['fold']]
        ev = [it for it in items if it['fold'] == a['fold']
              and it['label'] in LABELS]
    elif a['holdout'] == 'val':
        tr = [it for it in used if it['split'] == 'train']
        ev = [it for it in items if it['split'] == 'val'
              and it['label'] in LABELS]
    else:
        tr, ev = used, []
    if a['flag_mode'] == 'drop':
        n = len(tr)
        tr = [it for it in tr if it['uid'] not in flags]
        left['flagged, dropped'] = n - len(tr)
    tr.sort(key=lambda it: (it['split'], it['label'], it['uid']))
    ev.sort(key=lambda it: (it['label'], it['uid']))
    return tr, ev, left


def size_weights(rows, ref, strength):
    """One weight per training row: where the store holds a larger share of
    a size band than this class's training rows do, the band's rows weigh
    more. Mean 1 within a class, held inside SIZE_W."""
    w = np.ones(len(rows), np.float64)
    if strength <= 0 or not ref:
        return w
    bands, share = ref['bands'], ref['share']

    def band(px):
        for k, (lo, hi) in enumerate(bands):
            if lo <= px < hi:
                return k
        return len(bands) - 1

    b = np.array([band(float(r.get('short') or 0)) for r in rows])
    y = np.array([LABELS[r['label']] for r in rows])
    for c in (0, 1):
        m = y == c
        if not m.any():
            continue
        have = np.bincount(b[m], minlength=len(bands)) / m.sum()
        ratio = np.array([share[k] / have[k] if have[k] > 0 else 1.0
                          for k in range(len(bands))])
        wc = np.clip(ratio[b[m]] ** strength, *SIZE_W)
        w[m] = wc / wc.mean()
    return w


def shrink(arr, short, orig_long, rng):
    """A large crop as a distant one: scaled so its box's short side is a
    small number of pixels, then through a JPEG, as a small animal reaches
    production. The letterbox scales it back up afterwards.

    `short` is the box's short side in the frame's pixels and `orig_long`
    the crop file's long side: the array may be a capped copy of that file
    (decode_cached), so the scale is taken against the file, not the array."""
    t = math.exp(rng.uniform(math.log(SHRINK_TO[0]), math.log(SHRINK_TO[1])))
    im = Image.fromarray(arr)
    w, h = im.size
    f = (t / float(short)) * (float(orig_long) / max(w, h))
    nw = max(4, int(round(w * f)))
    nh = max(4, int(round(h * f)))
    if nw >= w or nh >= h:
        return arr
    im = im.resize((nw, nh), Image.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, 'JPEG', quality=int(rng.integers(75, 96)))
    out = Image.open(io.BytesIO(buf.getvalue()))
    out.load()
    return np.asarray(out.convert('RGB'), dtype=np.uint8).copy()


# ── numbers ─────────────────────────────────────────────────────────────────
def flat(val, sets):
    """The numbers one pass adds to results.csv, by name."""
    row = {}
    if val:
        row.update(val_ba=val.get('ba'), val_auc=val.get('auc'),
                   val_cats=val['at50']['cats_kept'],
                   val_passed=val['at50']['not_cats_passed'])
    for name, s in sorted(sets.items()):
        for cut in ('at50', 'at_eq'):
            tag = '%s_%s' % (name, 'eq' if cut == 'at_eq' else '50')
            row[tag + '_cats'] = s[cut]['cats_kept']
            row[tag + '_small'] = s[cut]['small_cats_kept']
            row[tag + '_passed'] = s[cut]['not_cats_passed']
            row[tag + '_macro'] = s[cut]['passed_macro']
            if s[cut].get('store'):
                # of what the gate lets through in the store, the share
                # that is not a cat (an estimate: see gate_metrics)
                row[tag + '_wrong'] = s[cut]['store'][
                    'not_cat_share_of_passed']
            for k, v in s[cut]['kinds'].items():
                row['%s_%s' % (tag, k)] = v['passed']
    return row


def write_results(path, hist):
    cols = []
    for h in hist:
        for k in h:
            if k not in cols:
                cols.append(k)
    tmp = path + '.part'
    with open(tmp, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for h in hist:
            w.writerow(['' if h.get(c) is None else
                        ('%d' % h[c] if c == 'epoch' else
                         ('%.6g' % h[c] if isinstance(h[c], float) else h[c]))
                        for c in cols])
    os.replace(tmp, path)


# ── main ────────────────────────────────────────────────────────────────────
def build_parser():
    ap = argparse.ArgumentParser(
        description=__doc__.split('\n')[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pack', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--params-json', default='')
    ap.add_argument('--set', action='append', default=[], metavar='KEY=VALUE')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--io-threads', type=int, default=8)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--no-tests', action='store_true',
                    help='do not score the dev tests after each pass')
    ap.add_argument('--check', action='store_true',
                    help='resolve the recipe and the rows, print, and stop: '
                         'no GPU is touched')
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    given = {}
    if a.params_json:
        given = json.loads(a.params_json)
    recipe, bad = resolve(given, a.set)
    if bad:
        for line in bad:
            print('refused: ' + line, file=sys.stderr)
        raise SystemExit('nothing was started')
    out = os.path.abspath(a.out)
    if os.path.exists(os.path.join(out, 'done')):
        print('%s is already done' % out)
        return 0
    man, items, tests = load_pack(a.pack)
    flags = set()
    if recipe['flags']:
        with open(recipe['flags']) as fh:
            flags = set(json.load(fh)['uids'])
    tr, ev, left = choose(items, recipe, flags)
    if recipe['limit']:
        rng = np.random.default_rng(12345)
        keep = sorted(rng.choice(len(tr), min(len(tr), recipe['limit']),
                                 replace=False).tolist())
        tr = [tr[i] for i in keep]
        ev = ev[:max(16, recipe['limit'] // 4)]
    ys = [LABELS[r['label']] for r in tr]
    if not tr or min(ys) == max(ys):
        raise SystemExit('nothing to train on: %d rows' % len(tr))
    dev = [] if (a.no_tests or recipe['fold'] >= 0) else [
        t for t in tests if t['half'] in ('dev', 'continuity')]
    if recipe['limit']:
        dev = dev[::max(1, len(dev) // 64)]
    if a.check:
        print(json.dumps({'recipe': recipe, 'train': len(tr),
                          'cats': int(sum(ys)), 'scored': len(ev),
                          'tests': len(dev), 'left_out': left}, indent=1))
        return 0
    os.makedirs(out, exist_ok=True)
    global LOG
    LOG = os.path.join(out, 'log.txt')
    write_json(os.path.join(out, 'recipe.json'),
               {'recipe': recipe, 'pack': man.get('name'),
                'argv': sys.argv[1:]}, indent=1)
    import torch
    run = {'t0': time.time()}
    try:
        return fit(torch, a, recipe, man, tr, ev, dev, flags, left, out, run)
    except BaseException as e:            # noqa: BLE001 - recorded, re-raised
        write_json(os.path.join(out, 'progress.json'),
                   dict(run.get('progress') or {}, phase='failed',
                        error='%s: %s' % (type(e).__name__, str(e)[:300]),
                        updated=time.time()))
        raise


def fit(torch, cli, a, man, tr, ev, dev, flags, left, out, run):
    res, framing = a['res'], a['framing']
    model_id = MODELS[a['model']]
    lv.MODEL_ID = model_id                # production's loader reads this
    pack = cli.pack
    dev_ = torch.device(cli.device)
    torch.set_num_threads(cli.threads)
    torch.backends.cuda.matmul.allow_tf32 = True
    log('== train_gate %s' % ' '.join(sys.argv[1:]))
    log('  recipe %s' % json.dumps(a))
    cuda = dev_.type == 'cuda'            # a CPU run is the kit's self-test
    gpu = torch.cuda.get_device_name(dev_) if cuda else 'cpu'
    log('  torch %s  device %s (%s)' % (torch.__version__, dev_, gpu))
    log('  train %d rows (%d cats), scored each pass: %d held-out + %d test'
        % (len(tr), sum(LABELS[r['label']] for r in tr), len(ev), len(dev)))
    if left:
        log('  left out: %s' % left)

    # ---- crops, once, into RAM
    t = time.time()

    def path_of(r, test=False):
        return os.path.join(pack, 'tests' if test else '', framing, r['uid'])

    def read(r, test=False):
        b = T.read_file(path_of(r, test))
        with Image.open(io.BytesIO(b)) as im:
            long_side = max(im.size)      # of the file, before any cap
        return T.decode_cached(b, res), long_side

    def load(rows, test=False):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(cli.io_threads) as ex:
            got = list(ex.map(lambda r: read(r, test), rows))
        return [g[0] for g in got], [g[1] for g in got]

    (x_tr, long_tr), (x_ev, _), (x_dev, _) = load(tr), load(ev), \
        load(dev, True)
    log('  loaded %d crops in %.0fs, %.1f GiB uint8 in RAM'
        % (len(tr) + len(ev) + len(dev), time.time() - t,
           sum(x.nbytes for x in x_tr + x_ev + x_dev) / 2 ** 30))

    # ---- model
    from transformers import AutoModel
    torch.manual_seed(a['seed'])
    backbone = AutoModel.from_pretrained(model_id, dtype=torch.float32)
    net = lv._make_net(torch, backbone, a['head_dropout'])
    T.init_head(torch, net)
    L = len(backbone.model.layer)
    unfreeze = min(a['unfreeze'], L)
    lv._freeze(backbone, unfreeze)
    blocks = T.blocks_of(backbone, unfreeze)
    n_all = sum(p.numel() for p in net.parameters())
    n_trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    bfp = {'frozen_sha256': lv._frozen_sha256(backbone),
           'commit': getattr(backbone.config, '_commit_hash', None)}
    log('  model %s: %d blocks, last %d train; params %s, trainable %s'
        % (model_id, L, unfreeze, format(n_all, ','),
           format(n_trainable, ',')))
    net.to(dev_)
    args = dict(a, unfreeze=unfreeze)
    groups = T.param_groups(net, blocks, args)
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8,
                            fused=cuda)
    trainable = [p for p in net.parameters() if p.requires_grad]

    y = np.array([LABELS[r['label']] for r in tr], np.float32)
    sw = size_weights(tr, man.get('size_ref'), a['size_match'])
    if a['flag_mode'] == 'down':
        hit = np.array([r['uid'] in flags for r in tr])
        sw[hit] *= a['flag_weight']
        log('  %d flagged crops weigh %g' % (hit.sum(), a['flag_weight']))
    # class weights n / (2 n_c), on the weighted counts: with every size
    # weight 1 these are train_leash_vit.class_weights' numbers
    w = np.empty(len(tr), np.float32)
    for c in (0, 1):
        m = y == c
        w[m] = sw[m] * (len(tr) / (2.0 * sw[m].sum()))
    short = np.array([float(r.get('short') or 0) for r in tr])
    spe, total, _warm, lr_mult = T.schedule(len(tr), args)
    stop_at = a['stop_at']
    eb = a['eval_batch'] or 2 * a['batch']
    ecfg = {'res': res, 'args': {'batch': a['batch'],
                                 'eval_batch': a['eval_batch']}}
    idx = np.arange(len(tr))

    def one(i, ep):
        arr = x_tr[i]
        if a['shrink_p'] > 0 and short[i] >= SHRINK_FROM:
            r2 = np.random.default_rng([a['seed'], 7, ep, int(i)])
            if r2.random() < a['shrink_p']:
                arr = shrink(arr, short[i], long_tr[i], r2)
        return T.letterbox(T.augment(arr, T.train_rng(a['seed'], ep, i)),
                           res)

    def build_train(ixs, ep):
        return np.stack([one(i, ep) for i in ixs]), y[ixs], w[ixs]

    x0, _, _ = build_train(idx[:2], 0)
    with torch.autocast(device_type=dev_.type, dtype=torch.bfloat16,
                        enabled=cuda):
        T.autograd_check(torch, net, torch.from_numpy(x0).to(dev_), blocks)
    opt.zero_grad(set_to_none=True)
    fwd = lv.Forward(net, ecfg, dev_)

    # ---- a run cut short continues from its last finished pass
    hist, step, ep0 = [], 0, 0
    ck = os.path.join(out, 'ckpt.pt')
    if os.path.exists(ck):
        st = torch.load(ck, map_location='cpu', weights_only=False)
        if st.get('recipe') == a and st.get('n_train') == len(tr):
            net.load_state_dict(st['net'], strict=False)
            opt.load_state_dict(st['opt'])
            hist, step, ep0 = st['hist'], st['step'], st['ep']
            # the random draws too (dropout): a resumed run then follows
            # the path the uncut run would have taken
            torch.set_rng_state(st['rng'])
            if cuda and st.get('rng_cuda') is not None:
                torch.cuda.set_rng_state_all(st['rng_cuda'])
            log('  resumed after pass %d' % ep0)
        else:
            log('  ckpt.pt is of another recipe: starting again')

    def progress(**kw):
        run['progress'] = dict(kw, run=os.path.basename(out),
                               passes=stop_at, steps=stop_at * spe,
                               started=run['t0'], updated=time.time(),
                               n_train=len(tr))
        write_json(os.path.join(out, 'progress.json'), run['progress'])

    def score(ep):
        """Held-out rows and the dev tests, through production's forward.
        t_eq is the cut that keeps 95% of the dev half's cats."""
        p_dev = T.predict(fwd, net, x_dev, res, cli.workers)
        t_eq, sets = GM.by_set(dev, p_dev) if dev else (0.5, {})
        p_ev = T.predict(fwd, net, x_ev, res, cli.workers)
        val = GM.summarise(ev, p_ev, t_eq) if len(ev) else None
        return t_eq, val, sets, p_ev, p_dev

    def peak_gib():
        return torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else 0.0

    if cuda:
        torch.cuda.reset_peak_memory_stats()
    p_ev = p_dev = None
    t_eq, val, sets = 0.5, None, {}
    for ep in range(ep0 + 1, stop_at + 1):
        te0 = time.time()
        net.train()
        order = T.train_rng(a['seed'], ep).permutation(idx)
        batches = [order[i:i + a['batch']]
                   for i in range(0, len(order), a['batch'])]
        losses, last = [], time.time()
        for xb, yb, wb in T.batch_iter(batches,
                                       lambda b: build_train(b, ep),
                                       cli.workers):
            m = lr_mult(step)
            for g in opt.param_groups:
                g['lr'] = g['base_lr'] * m
            opt.zero_grad(set_to_none=True)
            x = torch.from_numpy(xb).to(dev_, non_blocking=True)
            yt = torch.from_numpy(yb).to(dev_)
            wt = torch.from_numpy(wb).to(dev_)
            if a['label_smooth'] > 0:
                yt = yt * (1 - a['label_smooth']) + 0.5 * a['label_smooth']
            with torch.autocast(device_type=dev_.type, dtype=torch.bfloat16,
                                enabled=cuda):
                logit = net(x)
            loss = (wt * torch.nn.functional.binary_cross_entropy_with_logits(
                logit.float(), yt, reduction='none')).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, a['clip'])
            opt.step()
            lv_ = float(loss.item())
            if not math.isfinite(lv_):
                raise SystemExit('non-finite loss at pass %d step %d'
                                 % (ep, step))
            losses.append(lv_)
            step += 1
            if time.time() - last > 15:
                last = time.time()
                done = len(losses)
                progress(phase='train', **{'pass': ep}, step=step,
                         loss=float(np.mean(losses[-50:])),
                         img_s=done * a['batch'] / (last - te0),
                         pass_left=(spe - done) * (last - te0) / done)
        ttrain = time.time() - te0
        progress(phase='score', **{'pass': ep}, step=step,
                 loss=float(np.mean(losses[-50:])))
        t_eq, val, sets, p_ev, p_dev = score(ep)
        rec = {'epoch': ep, 'train_loss': float(np.mean(losses)),
               'lr': a['lr_head'] * lr_mult(step - 1),
               'train_s': round(ttrain, 1), 't_eq': t_eq}
        rec.update(flat(val, sets))
        rec['epoch_s'] = round(time.time() - te0, 1)
        hist.append(rec)
        write_results(os.path.join(out, 'results.csv'), hist)
        torch.save({'recipe': a, 'n_train': len(tr), 'ep': ep, 'step': step,
                    'hist': hist, 'opt': opt.state_dict(),
                    'rng': torch.get_rng_state(),
                    'rng_cuda': torch.cuda.get_rng_state_all() if cuda
                    else None,
                    'net': {n: p.detach().cpu() for n, p
                            in net.named_parameters() if p.requires_grad}},
                   ck + '.part')
        os.replace(ck + '.part', ck)
        if os.environ.get('GATE_SELFTEST_STOP_AFTER') == str(ep):
            raise SystemExit('stopped after pass %d (selftest.py)' % ep)
        d = sets.get('dev') or {}
        log('  pass %2d/%d loss %.4f train %.0fs (%.0f img/s)%s%s | peak GPU '
            '%.1fG' % (ep, stop_at, rec['train_loss'], ttrain,
                       len(tr) / ttrain,
                       ' | val BA %.4f AUC %.4f' % (val['ba'], val['auc'])
                       if val and val.get('ba') is not None else '',
                       ' | dev cats %.3f passed %.3f' % (
                           d['at50']['cats_kept'],
                           d['at50']['not_cats_passed'])
                       if d else '',
                       peak_gib()))
    if p_dev is None:                     # resumed after the last pass
        t_eq, val, sets, p_ev, p_dev = score(stop_at)

    # ---- the model, in the form leash_vit.load() reads
    progress(phase='save', **{'pass': stop_at}, step=step)
    sd = {n: p.detach().cpu().clone() for n, p in net.named_parameters()
          if p.requires_grad}
    sp = os.path.join(out, 'trainable.pt')
    torch.save(sd, sp)
    cfg = {'model_id': model_id, 'kind': lv.KIND, 'framing': framing,
           'res': res,
           'family': 'catbin', 'positive': 'cat', 'negative': 'not_cat',
           'unfreeze': unfreeze, 'head_dropout': a['head_dropout'],
           'nreg': net.nreg, 'threshold': 0.5, 't_eq': t_eq,
           'epochs_schedule': a['epochs'], 'stop_at': stop_at,
           'n_train': len(tr), 'smoke': bool(a['limit']),
           'trainable_keys': sorted(sd), 'state_sha256': T.file_sha(sp),
           'precision_train': 'bf16 autocast' if cuda else 'float32 (cpu)',
           'backbone': bfp,
           'recipe': a, 'torch': torch.__version__,
           'transformers': T._transformers_version(),
           'args': dict(a, unfreeze=unfreeze),
           'trainer': 'tools/catgate/cloud/train_gate.py',
           'holdout': a['holdout'], 'pack': man.get('name'),
           'code_sha': {n: T.file_sha(m.__file__)
                        for n, m in (('train_gate', sys.modules[__name__]),
                                     ('train_leash_vit', T),
                                     ('leash_vit', lv))}}
    write_json(os.path.join(out, 'config.json'), cfg, indent=1)
    del sd

    # ---- answers, by crop
    if len(ev):
        name = 'oof.json' if a['fold'] >= 0 else 'val_p.json'
        write_json(os.path.join(out, name),
                   {'fold': a['fold'], 'rows': [
                       {'uid': r['uid'], 'label': r['label'],
                        'p': round(float(p), 5)} for r, p in zip(ev, p_ev)]})
    write_json(os.path.join(out, 'scores.json'),
               {'run': os.path.basename(out), 'pack': man.get('name'),
                'halves': ['dev', 'continuity'], 't_eq': t_eq, 'val': val,
                'sets': sets,
                'p': {t['uid']: round(float(p), 5)
                      for t, p in zip(dev, p_dev)}})

    # ---- the reload check: off the disk, through production's loader
    n_sc = min(SELFCHECK_N, len(tr))
    p_mem = T.predict(fwd, net, x_tr[:n_sc], res, cli.workers)
    peak = peak_gib()
    fwd = opt = trainable = groups = net = backbone = None
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
    net2, cfg2, dev2 = lv.load(out, str(dev_), allow_smoke=bool(a['limit']))
    p_re = T.predict(lv.Forward(net2, cfg2, dev2), net2, x_tr[:n_sc], res,
                     cli.workers)
    gap = T.reload_gap(p_mem, p_re)
    write_json(os.path.join(out, 'selfcheck.json'),
               {'what': 'training crops and the p the model gave them in '
                        'memory (eval batch %d, bf16, TF32 on, through '
                        'leash_vit.Forward). The frames check on the '
                        'prediction PC re-cuts them and must reproduce p.'
                        % eb,
                'framing': framing, 'eval_batch': eb,
                'reload_max_abs_dp': float(np.abs(p_re - p_mem).max()),
                'items': [{'uid': r['uid'], 'p': float(p)}
                          for r, p in zip(tr[:n_sc], p_mem)]}, indent=1)
    if gap:
        log('  ' + gap)
        raise SystemExit(gap)
    log('  reload check: %d crops, max |dp| %.1e'
        % (n_sc, float(np.abs(p_re - p_mem).max())))
    summ = {'run': os.path.basename(out), 'recipe': a, 'model_id': model_id,
            'n_train': len(tr), 'n_trainable_params': n_trainable,
            'history': hist, 'seconds_total': round(time.time() - run['t0']),
            'seconds_per_pass': round(float(np.mean(
                [h['epoch_s'] for h in hist])), 1) if hist else None,
            'peak_gpu_gib': round(peak, 2), 'left_out': left,
            'torch': torch.__version__,
            'gpu': gpu}
    write_json(os.path.join(out, 'summary.json'), summ, indent=1)
    try:
        os.remove(ck)
    except OSError:
        pass
    progress(phase='done', **{'pass': stop_at}, step=step)
    with open(os.path.join(out, 'done'), 'w') as fh:
        fh.write(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()) + '\n')
    log('  done in %.0fs' % (time.time() - run['t0']))
    return 0


if __name__ == '__main__':
    sys.exit(main())
