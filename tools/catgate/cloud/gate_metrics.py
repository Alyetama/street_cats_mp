"""What a set of scored crops says about a cat gate. numpy only: the trainer,
the scorer and the pack builder all count with these functions, so a number
on the board means the same thing whoever wrote it.

A row is {label: cat | not_cat, kind, short, disputed}; p is P(cat).

Two cuts are reported:
  at50   p >= 0.5, the plain cut
  at_eq  p >= t_eq, the cut that keeps KEEP_CATS of the dev cats. Two gates
         compared at 0.5 can differ only in where they put their scores; at
         t_eq both keep the same share of cats, so "not-cats let through"
         compares like with like.

A crop marked disputed is left out of the main numbers and reported beside
them. (No cat test crop is marked so today.)

STORE WEIGHTS. A test drawn evenly across score bands of the gate in use
would say more about the draw than about cats if counted one crop one vote.
A row of such a set carries `sw`: how many store boxes it stands for. (No
cat test carries one today: the cat store has no gated pass to draw from.)
Where rows carry `sw`:
  cats_kept, small_cats_kept   are of real cats in the store, by weight
  t_eq                         keeps KEEP_CATS of those cats, by weight
  store.not_cat_share_of_passed  of the boxes a gate lets through, the share
                               that are not cats
and cats_kept_raw keeps the plain count. The weighted numbers are estimates,
good for setting two gates side by side on the same crops. Rates of not-cats by kind stay plain counts:
they are for comparing gates on hard crops, not store rates.
"""
import math

import numpy as np

LABELS = {'cat': 1, 'not_cat': 0}
KEEP_CATS = 0.95
SMALL = 64                 # px, short side of the gate crop
MACRO_MIN = 50             # a kind needs this many crops to enter the macro


def rate(k, n):
    return (float(k) / int(n)) if n else None


def wilson(k, n, z=1.96):
    """(low, high) of a share k of n."""
    if not n:
        return None
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, mid - half), min(1.0, mid + half)]


def auc(y, p):
    """Mann-Whitney AUC with ties at half."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return None
    allp = np.concatenate([pos, neg])
    order = np.argsort(allp, kind='mergesort')
    _, first, counts = np.unique(allp[order], return_index=True,
                                 return_counts=True)
    r = np.empty(len(allp))
    r[order] = np.repeat(first + (counts + 1) / 2.0, counts)
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2)
                 / (len(pos) * len(neg)))


def weights(rows):
    """Store weight of each row, NaN where it has none."""
    return np.array([float(r['sw']) if r.get('sw') else np.nan
                     for r in rows])


def threshold_keeping(p_cats, share=KEEP_CATS, w=None):
    """The highest cut at which at least `share` of these cats (by weight,
    when given) score at or above it."""
    p = np.asarray(p_cats, float)
    if not len(p):
        return 0.5
    w = np.ones(len(p)) if w is None else np.asarray(w, float)
    o = np.argsort(p, kind='mergesort')
    p, w = p[o], w[o]
    below = np.concatenate([[0.0], np.cumsum(w)[:-1]])
    ok = below <= (1.0 - share) * w.sum() * (1 + 1e-12)
    return float(p[np.nonzero(ok)[0][-1]])


def dev_threshold(rows, p):
    """t_eq: the cut that keeps KEEP_CATS of the dev half's undisputed
    cats -- of the store-weighted ones where any carry a weight. 0.5 when
    there are none."""
    p = np.asarray(p, float)
    m = np.array([r.get('half') == 'dev' and r['label'] == 'cat'
                  and not r.get('disputed') for r in rows], bool)
    if not m.any():
        return 0.5
    w = weights(rows)
    mw = m & ~np.isnan(w)
    if mw.any():
        return threshold_keeping(p[mw], w=w[mw])
    return threshold_keeping(p[m])


def _share(hit, m, w):
    """(share, basis, n) of rows m that `hit`: by store weight over the
    weighted rows when there are any, else by count. n is the number of
    rows behind it (the effective number, for a weighted share)."""
    mw = m & ~np.isnan(w)
    if mw.any():
        ww = w[mw]
        return (float((ww * hit[mw]).sum() / ww.sum()), 'store',
                float(ww.sum() ** 2 / (ww ** 2).sum()))
    if not m.any():
        return None, 'count', 0.0
    return float(hit[m].mean()), 'count', float(m.sum())


def summarise(rows, p, t_eq=0.5):
    p = np.asarray(p, float)
    y = np.array([LABELS[r['label']] for r in rows])
    kind = np.array([str(r.get('kind') or r['label']) for r in rows],
                    dtype=object)
    w = weights(rows)
    short = np.array([float(r.get('short') or 0) for r in rows])
    disputed = np.array([bool(r.get('disputed')) for r in rows])
    ok = ~disputed
    out = {'n': int(len(rows)), 'n_cat': int((ok & (y == 1)).sum()),
           'n_not_cat': int((ok & (y == 0)).sum()),
           'n_disputed': int(disputed.sum())}
    for name, t in (('at50', 0.5), ('at_eq', float(t_eq))):
        d, nd = ok & (y == 1), ok & (y == 0)
        sm = d & (short <= SMALL)
        hit = p >= t
        kept, basis, n_eff = _share(hit, d, w)
        small, _b, _n = _share(hit, sm, w)
        o = {'t': t,
             'cats_kept': kept, 'cats_basis': basis,
             'cats_n_eff': round(n_eff, 1),
             'cats_kept_ci': wilson(kept * n_eff, n_eff) if n_eff else None,
             'cats_kept_raw': rate(hit[d].sum(), d.sum()),
             'not_cats_passed': rate(hit[nd].sum(), nd.sum()),
             'small_cats_kept': small,
             'small_cats_kept_raw': rate(hit[sm].sum(), sm.sum()),
             'n_small_cats': int(sm.sum()), 'kinds': {}}
        if basis == 'store':
            # of what this gate lets through in the store, how much is not
            # a cat: the weighted not-cats passed over everything passed
            dw, nw = d & ~np.isnan(w), nd & ~np.isnan(w)
            pd_, pn = (w[dw] * hit[dw]).sum(), (w[nw] * hit[nw]).sum()
            o['store'] = {
                'not_cat_share_of_passed': float(pn / (pd_ + pn))
                if pd_ + pn > 0 else None,
                'n_passed_not_cats': int(hit[nw].sum()),
                'n_cats': int(dw.sum()), 'n_not_cats': int(nw.sum())}
        macro = []
        for k in sorted(set(kind[nd])):
            m = nd & (kind == k)
            passed = int(hit[m].sum())
            o['kinds'][k] = {'n': int(m.sum()),
                             'passed': rate(passed, m.sum()),
                             'ci': wilson(passed, int(m.sum()))}
            if m.sum() >= MACRO_MIN:
                macro.append(passed / float(m.sum()))
        # every kind of not-cat counted once, however many crops it has
        o['passed_macro'] = float(np.mean(macro)) if macro else None
        if disputed.any():
            dd, dn = disputed & (y == 1), disputed & (y == 0)
            o['disputed'] = {
                'n_cat': int(dd.sum()), 'n_not_cat': int(dn.sum()),
                'cats_kept': rate((p[dd] >= t).sum(), dd.sum()),
                'not_cats_passed': rate((p[dn] >= t).sum(), dn.sum())}
        out[name] = o
    if (y[ok] == 1).any() and (y[ok] == 0).any():
        out['auc'] = auc(y[ok], p[ok])
        d, nd = ok & (y == 1), ok & (y == 0)
        out['ba'] = float(0.5 * ((p[d] >= 0.5).mean()
                                 + (p[nd] < 0.5).mean()))
    return out


def by_set(rows, p, t_eq=None):
    """{set: summary} of test rows, plus `dev`: every row of the dev half
    together. t_eq defaults to dev_threshold(rows, p)."""
    p = np.asarray(p, float)
    if t_eq is None:
        t_eq = dev_threshold(rows, p)
    out = {}
    for name in sorted({r['set'] for r in rows}):
        m = [i for i, r in enumerate(rows) if r['set'] == name]
        out[name] = summarise([rows[i] for i in m], p[m], t_eq)
    for half in ('dev', 'sealed'):
        m = [i for i, r in enumerate(rows) if r.get('half') == half]
        if m:
            out[half] = summarise([rows[i] for i in m], p[m], t_eq)
    return t_eq, out


# ── two gates on the same crops ─────────────────────────────────────────────
def mcnemar(b, c):
    """Exact two-sided p for b crops only A gets right, c only B does."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n
    return float(min(1.0, 2 * tail))


def paired(rows, pa, pb, ta, tb, reps=2000, seed=0):
    """Cats kept and not-cats let through by A (cut ta) and B (cut tb) on
    the same crops: the difference B - A with a bootstrap 95% range, and
    McNemar's p on which crops each gets right."""
    pa, pb = np.asarray(pa, float), np.asarray(pb, float)
    y = np.array([LABELS[r['label']] for r in rows])
    ok = np.array([not r.get('disputed') for r in rows], bool)
    rng = np.random.default_rng(seed)
    out = {}
    for name, m, want in (('cats_kept', ok & (y == 1), True),
                          ('not_cats_passed', ok & (y == 0), True)):
        a, b = (pa[m] >= ta), (pb[m] >= tb)
        n = int(m.sum())
        if not n:
            continue
        idx = rng.integers(0, n, (reps, n))
        diff = b[idx].mean(1) - a[idx].mean(1)
        out[name] = {'n': n, 'a': float(a.mean()), 'b': float(b.mean()),
                     'diff': float(b.mean() - a.mean()),
                     'ci': [float(np.quantile(diff, 0.025)),
                            float(np.quantile(diff, 0.975))],
                     'only_a': int((a & ~b).sum()),
                     'only_b': int((b & ~a).sum()),
                     'p': mcnemar(int((a & ~b).sum()), int((b & ~a).sum()))}
    return out
