#!/usr/bin/env python3
"""Data for the second cat gate: frozen tests and a training pack.

    build_gate2.py facts  --stage DIR --dog-dataset DIR [--v2-boxes FILE]
    build_gate2.py tests  --stage DIR            (writes the frozen tests once)
    build_gate2.py rows   --stage DIR
    build_gate2.py cut    --stage DIR [--workers 4]     (run under cv2_python)
    build_gate2.py pack   --stage DIR --out PACK_DIR [--tar]
    build_gate2.py local  --stage DIR --out FILE [--pack PACK_DIR]
                          [--baseline NAME=LABEL=SCORES.json ...]

What the first gate (catbin_v1) lacked, and what this adds. Every label is a
person's answer about one animal or object in one frame; nothing a model
said makes a label.

  * Real cat-detector boxes. Every catbin_v1 crop is a box of the first DOG
    detector. Here a person's answer is also carried to the box a CAT
    detector drew on the same thing (IoU >= 0.5 with it, and under 0.3 with
    anything labelled otherwise): the detector in use (v1, the swept store)
    and the new one (v2, gate2_v2boxes.py).
  * Dogs the cat detector fires on. The dog project holds tens of thousands
    of boxes a person called a dog; thousands sit on a cat-detector hit.
    They are the cat gate's commonest mistake-in-waiting and none were in
    catbin_v1.
  * Livestock and other animals from the other-animals project.

Tests come first and are written once (data/gate/catgate_tests_v2.json):
whole uploaders, the 167 the cat detector tests already reserve plus a fifth
of the uploaders only the dog project knows; each uploader in a working half
(scored for every trial) or a sealed half (opened once, for the final gate).
The first gate's own test is carried along unsplit as a continuity set.

No training row may be of a test uploader, of a test frame, within 120 s and
50 m of a test frame, or a near copy of a test crop.

Machine paths come from the command line and from the repo's local config
files; none is written here.
"""
import argparse
import collections
import hashlib
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

SEED = 20261214
NAME = 'catgate_tests_v2'
TESTS = os.path.join(REPO, 'data', 'gate', NAME + '.json')
MANIFEST = os.path.join(REPO, 'data', 'gate', 'catbin_v1', 'manifest.parquet')
FACTS_CATS = os.path.join(REPO, 'data', 'detect', 'catdet_tiles_v2.stage', 'facts.json')
FACTS_ANIMALS = os.path.join(REPO, 'data', 'detect', 'catdet_tiles_v2.stage',
                             'facts_animals.json')
RESERVED = os.path.join(REPO, 'data', 'detect', 'catdet_test_v1.json')
GA_META = os.path.join(REPO, 'data', 'meta', 'ga_meta.parquet')
SWEEP_DET = os.path.join(REPO, 'data', 'sweep', 'shards', 'gen=0001', '*', '*', '*',
                         '*.det.parquet')
SWEEP_CFG = os.path.join(REPO, 'data', 'sweep', 'catsweep.json')
GATE_WORK = os.path.join(REPO, 'data', 'sweep', 'gate', 'work.parquet')

KIND = {'cat': 'cat', 'dog': 'dog', 'other_animal': 'other_animal',
        'not_animal': 'object'}
FRAMINGS = ('gate', 'pad050')
IOU_SAME, IOU_OTHER = 0.5, 0.3
V2_TEST_CONF = 0.25     # no counting confidence is chosen for v2 yet
V1_TRAIN_CONF = 0.25
V2_TRAIN_CONF = 0.10
EXTRA_FRAC = 0.20       # of the uploaders only the dog project knows
NEAR_S, NEAR_M = 120.0, 50.0
CAP_SEQ = 3
VAL_FRAC = 0.15
FOLDS = 5
NEAR_BITS = 2
SMALL = 64              # gate crop short side, px: catbin_v1's smallest band

PLAIN = {
    'v1_hits': ('Boxes of the cat detector in use',
                'What the gate judges today: boxes the first cat detector '
                'drew, at the confidence the count uses, on things a person '
                'labelled.'),
    'v2_hits': ('Boxes of the new cat detector',
                'What the gate will judge after the next sweep: boxes the '
                'second cat detector drew (confidence 0.25 or more) on things '
                'a person labelled.'),
    'animals': ('Livestock and other animals',
                'Boxes from the other-animals project, whether or not a cat '
                'detector fired on them.'),
    'old_test': ('First gate test',
                 'The test the first gate was chosen with: boxes of the first '
                 'dog detector. Kept to see nothing got worse.'),
}


def say(*a):
    print(*a, flush=True)


def hkey(*parts):
    h = hashlib.sha256(':'.join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:13], 16) / float(1 << 52)


def read_jsonl(p):
    with open(p) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_json(p, doc, indent=None):
    tmp = p + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(doc, fh, indent=indent)
    os.replace(tmp, p)


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def file_sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def duck():
    import duckdb
    con = duckdb.connect()
    con.execute('set threads=6')
    return con


# ── facts ───────────────────────────────────────────────────────────────────

def facts(a):
    con = duck()
    with open(RESERVED) as fh:
        reserved = set(str(c) for c in json.load(fh)['creators'])
    # A. the cat project, as catbin_v1 settled it
    cols = ('cand_id', 'split', 'drop_reason', 'label', 'image_id', 'seq',
            'creator', '"group"', 'x1', 'y1', 'x2', 'y2', 'frame_w', 'frame_h',
            'frame_path', 'crop_sha256')
    man = con.execute('select %s from read_parquet(?)' % ', '.join(cols),
                      [MANIFEST]).fetchall()
    frames, objs, blockers = {}, [], collections.defaultdict(list)
    with open(FACTS_CATS) as fh:
        fc = json.load(fh)['frames']
    with open(FACTS_ANIMALS) as fh:
        fa = json.load(fh)['frames']
    for iid, f in fc.items():
        # every box a person answered about on a cat-project frame, whatever
        # the answer: a detector box on one of these is never taken for
        # something else
        for row in f['rows']:
            blockers[str(iid)].append((row[2], [float(v) for v in row[3]]))
        for u in f.get('unrev') or []:
            blockers[str(iid)].append(('unreviewed', [float(v) for v in u[1]]))
    n_base = collections.Counter()
    for (cand, split, why, label, iid, seq, creator, group, x1, y1, x2, y2,
         fw, fh_, fpath, csha) in man:
        if split not in ('train', 'val', 'test') or label not in KIND:
            continue
        iid = str(iid)
        frames.setdefault(iid, {'path': fpath, 'w': int(fw), 'h': int(fh_)})
        objs.append({'oid': str(cand), 'src': 'cats', 'label': label,
                     'kind': KIND[label], 'image_id': iid,
                     'box': [x1, y1, x2, y2], 'role': split, 'group': group,
                     'seq': seq, 'creator': str(creator), 'sha_v1': csha})
        n_base[split] += 1
    cat_frames = set(str(i) for i in fc)
    # B. the other-animals project (frames the cat project judged are its own)
    n_an = collections.Counter()
    for iid, f in fa.items():
        iid = str(iid)
        for row in f['rows']:
            blockers[iid].append((row[2], [float(v) for v in row[3]]))
        for u in f.get('unrev') or []:
            blockers[iid].append(('unreviewed', [float(v) for v in u[1]]))
        if iid in cat_frames:
            n_an['frame_judged_by_cat_project'] += len(f['rows'])
            continue
        for row in f['rows']:
            cand, _, label, box = row[0], row[1], row[2], row[3]
            if label not in ('other_animal', 'not_animal'):
                n_an['label_' + label] += 1
                continue
            frames.setdefault(iid, {'path': f['src'], 'w': int(f['w']),
                                    'h': int(f['h'])})
            objs.append({'oid': 'oa_%s' % cand, 'src': 'animals',
                         'label': label, 'kind': KIND[label], 'image_id': iid,
                         'box': [float(v) for v in box], 'role': None,
                         'group': None, 'seq': f.get('seq'),
                         'creator': str(f.get('creator')), 'sha_v1': None})
            n_an['kept'] += 1
    # C. the dog project's dogs
    n_dog = collections.Counter()
    dog_crops = os.path.join(a.dog_dataset, 'crops.jsonl')
    for r in read_jsonl(dog_crops):
        iid = str(r['image_id'])
        if r.get('label') != 'dog':
            # what a person said is not a dog may be a cat: a detector box
            # that is also on one of these is never taken for the dog
            # (frames the cat or other-animals project judged carry their
            # own answers, the cat itself among them)
            if r.get('box') and iid not in cat_frames and iid not in fa:
                blockers[iid].append(('not_dog', [float(v) for v in r['box']]))
            continue
        if r.get('split') not in ('train', 'val'):
            continue
        if iid in cat_frames or iid in fa:
            n_dog['frame_of_another_project'] += 1
            continue
        fr = r['frame']
        # the audit's rows carry no frame size: the catalog's, checked
        # against the decoded frame where the new detector has read it
        frames.setdefault(iid, {'path': fr['path'], 'w': fr.get('w'),
                                'h': fr.get('h'), 'dogs': True})
        blockers[iid].append(('dog', [float(v) for v in r['box']]))
        objs.append({'oid': 'dg_%s' % r['uid'].rsplit('.', 1)[0], 'src': 'dogs',
                     'label': 'dog', 'kind': 'dog', 'image_id': iid,
                     'box': [float(v) for v in r['box']], 'role': None,
                     'group': None, 'seq': r.get('sequence'), 'creator': None,
                     'sha_v1': None})
        n_dog['kept'] += 1
    # who took each frame, when and where
    ids = sorted(frames)
    con.execute('create table f(image_id varchar)')
    con.executemany('insert into f values (?)', [(i,) for i in ids])
    meta = con.execute(
        'select f.image_id, cast(g.creator_id as varchar), g.seq, epoch(g.ts), g.lon, '
        'g.lat, g.width, g.height from f join read_parquet(?) g '
        'on cast(g.image_id as varchar) = f.image_id', [GA_META]).fetchall()
    for iid, creator, seq, ts, lon, lat, gw, gh in meta:
        f = frames[iid]
        f.update(creator=creator, seq=seq, ts=ts, lon=lon, lat=lat)
        if f['w'] is None and gw and gh:
            f['w'], f['h'] = int(gw), int(gh)
    no_meta = [i for i in ids if 'creator' not in frames[i]]
    no_size = [i for i in ids if not frames[i].get('w')]
    if no_size:
        drop = set(no_size)
        objs[:] = [o for o in objs if o['image_id'] not in drop]
        for i in no_size:
            del frames[i]
        ids = sorted(frames)
    for o in objs:
        f = frames[o['image_id']]
        if o['creator'] in (None, 'None'):
            o['creator'] = f.get('creator')
        if not o['seq']:
            o['seq'] = f.get('seq')
    # the cat detectors' boxes on these frames
    with open(SWEEP_CFG) as fh:
        count_conf = float(json.load(fh)['detector']['count_conf'])
    dets = collections.defaultdict(lambda: {'v1': [], 'v2': []})
    seen = set()
    q = con.execute(
        'select cast(s.image_id as varchar), s.det_idx, s.conf, s.x1, s.y1, '
        's.x2, s.y2 from read_parquet(?, hive_partitioning=true) s '
        'where cast(s.image_id as varchar) in (select image_id from f)',
        [SWEEP_DET]).fetchall()
    for iid, di, conf, x1, y1, x2, y2 in q:
        if (iid, di) in seen:      # the same frame held by two drives
            continue
        seen.add((iid, di))
        dets[iid]['v1'].append([int(di), round(float(conf), 4),
                                [x1, y1, x2, y2]])
    n_v2 = collections.Counter()
    if a.v2_boxes:
        for r in read_jsonl(a.v2_boxes):
            iid = str(r['image_id'])
            if iid not in frames:
                continue
            if 'error' in r:
                n_v2['frame_error'] += 1
                continue
            f = frames[iid]
            if (int(r['w']), int(r['h'])) != (f['w'], f['h']):
                if not f.get('dogs'):
                    n_v2['frame_size_differs'] += 1
                    continue
                # a dog-project frame: the decoded size is the fact
                f['w'], f['h'] = int(r['w']), int(r['h'])
                n_v2['size_taken_from_the_decode'] += 1
            n_v2['frames'] += 1
            for i, b in enumerate(r['boxes']):
                if b[0] == 0:
                    dets[iid]['v2'].append([i, b[1], b[2:6]])
                    n_v2['cat_boxes'] += 1
    doc = {'created': time.strftime('%Y-%m-%d'), 'seed': SEED,
           'count_conf_v1': count_conf, 'reserved': sorted(reserved),
           'inputs': {'manifest_sha256': file_sha(MANIFEST),
                      'reservation_sha256': file_sha(RESERVED),
                      'dog_dataset': os.path.basename(
                          os.path.normpath(a.dog_dataset)),
                      'dog_crops_sha256': file_sha(dog_crops),
                      'v2_boxes_sha256': file_sha(a.v2_boxes) if a.v2_boxes
                      else None},
           'counts': {'base': dict(n_base), 'animals': dict(n_an),
                      'dogs': dict(n_dog), 'v2': dict(n_v2),
                      'frames': len(frames), 'frames_without_meta': len(no_meta),
                      'frames_without_size': len(no_size),
                      'v1_boxes': sum(len(d['v1']) for d in dets.values())},
           'frames': frames, 'objs': objs,
           'blockers': {k: v for k, v in blockers.items() if k in frames},
           'dets': dets}
    write_json(os.path.join(a.stage, 'facts.json'), doc)
    say('facts: %d frames, %d labelled things; %s' % (len(frames), len(objs),
                                                      json.dumps(doc['counts'])))


def load_facts(stage):
    with open(os.path.join(stage, 'facts.json')) as fh:
        return json.load(fh)


# ── a person's answer, carried to a detector's box ──────────────────────────

def carry(doc, which, floor):
    """{oid: [det_idx, conf, box]}: for each labelled thing, the box of
    detector `which` (confidence >= floor) that is on it and on nothing
    labelled otherwise. One box per thing: the best overlap."""
    by_img = collections.defaultdict(list)
    for o in doc['objs']:
        by_img[o['image_id']].append(o)
    out, why = {}, collections.Counter()
    for iid, obs in by_img.items():
        boxes = [d for d in doc['dets'].get(iid, {}).get(which, [])
                 if d[1] >= floor]
        if not boxes:
            continue
        block = doc['blockers'].get(iid, [])
        best = {}
        for di, conf, box in boxes:
            cand = sorted(((iou(box, o['box']), k) for k, o in enumerate(obs)),
                          reverse=True)
            if not cand or cand[0][0] < IOU_SAME:
                continue
            v, k = cand[0]
            o = obs[k]
            # anything a person answered otherwise about, or left unanswered,
            # under the same box
            if any(lab != o['label'] and iou(box, bb) >= IOU_OTHER
                   for lab, bb in block):
                why['on_two_things'] += 1
                continue
            if k not in best or v > best[k][0]:
                best[k] = (v, [di, conf, box])
        for k, (v, d) in best.items():
            out[obs[k]['oid']] = d
    return out, dict(why)


def short_of(box, w, h):
    import catgate_vit as V
    r = V.rect_gate(box, w, h)
    return None if r is None else min(r[2] - r[0], r[3] - r[1])


# ── the tests ───────────────────────────────────────────────────────────────

def test_creators(doc):
    """(reserved, extra): the cat detector tests' uploaders, and a fifth of
    the uploaders only the dog project knows."""
    reserved = set(doc['reserved'])
    known = {o['creator'] for o in doc['objs'] if o['src'] != 'dogs'}
    only_dogs = {o['creator'] for o in doc['objs']
                 if o['src'] == 'dogs' and o['creator']} - known - reserved
    extra = {c for c in only_dogs if hkey(SEED, 'extra', c) < EXTRA_FRAC}
    return reserved, extra


def tests(a):
    if os.path.exists(TESTS) and not a.dry:
        raise SystemExit('%s exists: the tests are written once. A model has '
                         'been or will be scored on it.' % TESTS)
    doc = load_facts(a.stage)
    if not a.dry and not any(d['v2'] for d in doc['dets'].values()):
        raise SystemExit('facts.json holds no boxes of the new detector: run '
                         'gate2_v2boxes.py and facts --v2-boxes first')
    frames = doc['frames']
    reserved, extra = test_creators(doc)
    tc = reserved | extra
    v1, why1 = carry(doc, 'v1', doc['count_conf_v1'])
    v2, why2 = carry(doc, 'v2', V2_TEST_CONF)
    items, left = [], collections.Counter()
    seq_n = collections.Counter()

    def half_of(creator):
        return 'dev' if hkey(SEED, 'half', creator) < 0.5 else 'sealed'

    def add(o, set_, box, det=None, conf=None, half=None):
        f = frames[o['image_id']]
        short = short_of(box, f['w'], f['h'])
        if short is None:
            left['%s:too_small' % set_] += 1
            return
        tag = {'old_test': '', 'animals': '', 'v1_hits': '__v1d%d',
               'v2_hits': '__v2d%d'}[set_]
        uid = o['oid'] + (tag % det if tag else '') + '.jpg'
        items.append({'uid': uid, 'set': set_,
                      'half': half or half_of(o['creator']),
                      'label': 'cat' if o['label'] == 'cat' else 'not_cat',
                      'kind': o['kind'], 'name': o['label'], 'src': o['src'],
                      'oid': o['oid'], 'image_id': o['image_id'],
                      'creator': o['creator'], 'seq': o['seq'],
                      'box': [float(v) for v in box],
                      'w': f['w'], 'h': f['h'], 'short': short,
                      'conf': conf, 'disputed': False})

    for o in sorted(doc['objs'], key=lambda o: o['oid']):
        if o['src'] == 'cats':
            if o['role'] != 'test':
                continue
            add(o, 'old_test', o['box'], half='continuity')
        elif o['creator'] not in tc:
            continue
        elif o['src'] == 'animals':
            add(o, 'animals', o['box'])
        for which, got, set_ in (('v1', v1, 'v1_hits'), ('v2', v2, 'v2_hits')):
            d = got.get(o['oid'])
            if not d:
                continue
            if o['src'] != 'cats':
                key = (set_, o['seq'], o['kind'])
                if seq_n[key] >= CAP_SEQ:
                    left['%s:over_%d_per_sequence' % (set_, CAP_SEQ)] += 1
                    continue
                seq_n[key] += 1
            add(o, set_, d[2], det=d[0], conf=d[1])
    stray = [i['uid'] for i in items if i['creator'] not in tc]
    if stray:
        raise SystemExit('%d test item(s) are not of a test uploader, e.g. %s'
                         % (len(stray), stray[:3]))
    if len({i['uid'] for i in items}) != len(items):
        raise SystemExit('two test items share a file name')
    counts = collections.Counter()
    for i in items:
        counts['%s/%s/%s' % (i['set'], i['half'], i['kind'])] += 1
    ids = sorted({i['image_id'] for i in items})
    out = {'name': NAME, 'seed': SEED, 'created': time.strftime('%Y-%m-%d'),
           'purpose': 'Frozen tests of the cat gate, generation 2 onward. '
                      'Written once.',
           'sets': {k: {'label': v[0], 'what': v[1]} for k, v in PLAIN.items()},
           'halves': 'dev is scored for every trial. sealed is opened once, '
                     'for the final choice. continuity is the first gate\'s '
                     'own test, not split. An uploader is in one half only.',
           'rules': {'iou_same': IOU_SAME, 'iou_other': IOU_OTHER,
                     'v1_conf': doc['count_conf_v1'], 'v2_conf': V2_TEST_CONF,
                     'cap_per_sequence_and_kind': CAP_SEQ,
                     'extra_uploader_share': EXTRA_FRAC, 'small_px': SMALL},
           'creators': {'reserved': sorted(reserved), 'extra': sorted(extra)},
           'inputs': doc['inputs'], 'left_out': dict(left),
           'carried': {'v1': why1, 'v2': why2},
           'counts': dict(sorted(counts.items())),
           'image_ids': ids, 'items': items}
    target = os.path.join(a.stage, 'tests_try.json') if a.dry else TESTS
    write_json(target, out, indent=1)
    if not a.dry:
        os.chmod(target, 0o444)
    say('tests: %d items on %d frames, %d + %d uploaders -> %s'
        % (len(items), len(ids), len(reserved), len(extra), target))
    tab = collections.defaultdict(collections.Counter)
    for i in items:
        tab[(i['set'], i['half'])][i['kind']] += 1
    for k in sorted(tab):
        say('  %-9s %-10s %s' % (k[0], k[1], dict(sorted(tab[k].items()))))
    say('  left out %s' % dict(left))


def load_tests(a):
    p = os.path.join(a.stage, 'tests_try.json') if getattr(a, 'dry', False) \
        else TESTS
    with open(p) as fh:
        return json.load(fh)


# ── the training rows ───────────────────────────────────────────────────────

def near_test(frames, test_ids, cand_ids):
    """Frames of `cand_ids` taken within NEAR_S seconds and NEAR_M metres of
    a test frame."""
    ev = []
    for i in test_ids:
        f = frames[i]
        if f.get('ts') is not None and f.get('lon') is not None:
            ev.append((float(f['ts']), float(f['lon']), float(f['lat'])))
    ev.sort()
    ts = [e[0] for e in ev]
    import bisect
    out = set()
    for i in cand_ids:
        f = frames[i]
        if f.get('ts') is None or f.get('lon') is None:
            continue
        t, lon, lat = float(f['ts']), float(f['lon']), float(f['lat'])
        lo, hi = bisect.bisect_left(ts, t - NEAR_S), bisect.bisect_right(ts, t + NEAR_S)
        for _, lo2, la2 in ev[lo:hi]:
            dx = (lon - lo2) * 111320.0 * math.cos(math.radians(lat))
            dy = (lat - la2) * 110540.0
            if dx * dx + dy * dy <= NEAR_M * NEAR_M:
                out.add(i)
                break
    return out


def rows(a):
    doc = load_facts(a.stage)
    tdoc = load_tests(a)
    frames = doc['frames']
    tc = set(tdoc['creators']['reserved']) | set(tdoc['creators']['extra'])
    test_ids = set(tdoc['image_ids'])
    test_seqs = {i['seq'] for i in tdoc['items'] if i.get('seq')}
    v1, _ = carry(doc, 'v1', V1_TRAIN_CONF)
    v2, _ = carry(doc, 'v2', V2_TRAIN_CONF)
    cand = {o['image_id'] for o in doc['objs']
            if o['creator'] not in tc and o['image_id'] not in test_ids}
    near = near_test(frames, test_ids, cand)
    seq_group = {}
    for o in doc['objs']:
        if o['src'] == 'cats' and o['role'] in ('train', 'val') and o['seq']:
            seq_group.setdefault(o['seq'], (o['group'], o['role']))
    out, left = [], collections.Counter()
    seq_n = collections.Counter()

    def add(o, part, box, split, group, det=None, conf=None):
        f = frames[o['image_id']]
        short = short_of(box, f['w'], f['h'])
        if short is None:
            left['%s:too_small' % part] += 1
            return
        uid = o['oid'] + ('__%sd%d' % (part[:2], det) if det is not None else '') + '.jpg'
        out.append({'uid': uid, 'part': part, 'src': o['src'],
                    'old': part == 'base',
                    'label': 'cat' if o['label'] == 'cat' else 'not_cat',
                    'kind': o['kind'], 'name': o['label'], 'split': split,
                    'group': group, 'oid': o['oid'], 'image_id': o['image_id'],
                    'creator': o['creator'], 'seq': o['seq'],
                    'box': [float(v) for v in box],
                    'w': f['w'], 'h': f['h'], 'short': short, 'conf': conf})

    for o in sorted(doc['objs'], key=lambda o: o['oid']):
        src = o['src']
        if src == 'cats':
            if o['role'] not in ('train', 'val'):
                continue
            split, group = o['role'], o['group']
        else:
            if not o['creator']:
                left['%s:uploader_unknown' % src] += 1
                continue
            if o['creator'] in tc:
                continue           # a test uploader: the tests' rows
            if o['seq'] in seq_group:
                group, split = seq_group[o['seq']]
            else:
                group = 'g:%s' % (o['seq'] or 'i' + o['image_id'])
                split = 'val' if hkey(SEED, 'split', group) < VAL_FRAC else 'train'
        why = None
        if o['creator'] in tc:
            why = 'test_uploader'
        elif o['image_id'] in test_ids:
            why = 'test_frame'
        elif o['seq'] in test_seqs:
            why = 'test_sequence'
        elif o['image_id'] in near:
            why = 'taken_beside_a_test_frame'
        if why:
            left['%s:%s' % (src, why)] += 1
            continue
        if src == 'cats':
            add(o, 'base', o['box'], split, group)
        elif src == 'animals':
            key = ('animals', o['seq'], o['kind'])
            if seq_n[key] >= CAP_SEQ:
                left['animals:over_%d_per_sequence' % CAP_SEQ] += 1
            else:
                seq_n[key] += 1
                add(o, 'animals', o['box'], split, group)
        for which, got in (('v1', v1), ('v2', v2)):
            d = got.get(o['oid'])
            if not d:
                continue
            part = '%s_%s' % (which, src)
            if src != 'cats':
                key = (part, o['seq'], o['kind'])
                if seq_n[key] >= CAP_SEQ:
                    left['%s:over_%d_per_sequence' % (part, CAP_SEQ)] += 1
                    continue
                seq_n[key] += 1
            add(o, part, d[2], split, group, det=d[0], conf=d[1])
    both = collections.defaultdict(set)
    for r in out:
        both[r['group']].add(r['split'])
    bad = [g for g, s in both.items() if len(s) > 1]
    if bad:
        raise SystemExit('%d group(s) sit in both splits, e.g. %s' % (len(bad), bad[:3]))
    with open(os.path.join(a.stage, 'rows.jsonl'), 'w') as fh:
        for r in out:
            fh.write(json.dumps(r) + '\n')
    tab = collections.Counter((r['part'], r['split'], r['kind']) for r in out)
    write_json(os.path.join(a.stage, 'rows_report.json'),
               {'rows': len(out), 'left_out': dict(left),
                'by': {'%s/%s/%s' % k: v for k, v in sorted(tab.items())},
                'rules': {'v1_conf': V1_TRAIN_CONF, 'v2_conf': V2_TRAIN_CONF,
                          'near_s': NEAR_S, 'near_m': NEAR_M,
                          'cap_per_sequence_and_kind': CAP_SEQ,
                          'val_frac': VAL_FRAC}}, indent=1)
    say('rows: %d; left out %s' % (len(out), dict(left)))
    for part in sorted({r['part'] for r in out}):
        say('  %-11s %s' % (part, dict(sorted(collections.Counter(
            (r['split'], r['kind']) for r in out if r['part'] == part).items()))))


# ── cutting ─────────────────────────────────────────────────────────────────

def rect_pad(box, w, h, frac):
    """The dog repo's leash_vit.rect_pad, as cv/cut_pad050.py copied it."""
    import catgate_vit as V
    x1, y1, x2, y2 = (int(V.f32(v)) for v in box)
    pad = int(frac * max(x2 - x1, y2 - y1))
    return (max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad),
            min(h, y2 + pad))


def dhash64(im):
    from PIL import Image
    g = im.convert('L').resize((9, 8), Image.BILINEAR)
    px = list(g.getdata())
    v = 0
    for y in range(8):
        for x in range(8):
            v = (v << 1) | (1 if px[y * 9 + x] > px[y * 9 + x + 1] else 0)
    return v


def _cut_frame(job):
    """One decode, both framings. -> [(uid, record or None, why)]."""
    import catgate_vit as V
    path, lst, root = job
    try:
        im = V.open_frame(path)
    except Exception as e:       # noqa: BLE001
        return [(r['uid'], None, 'frame_unreadable: %s' % type(e).__name__)
                for r in lst]
    w, h = im.size
    res = []
    for r in lst:
        if (w, h) != (r['w'], r['h']):
            res.append((r['uid'], None, 'frame_size_mismatch'))
            continue
        rg = V.rect_gate(r['box'], w, h)
        if rg is None:
            res.append((r['uid'], None, 'too_small'))
            continue
        rec = {'frame_wh': [w, h], 'box': r['box'], 'cut': {}}
        for framing, rect in (('gate', rg),
                              ('pad050', rect_pad(r['box'], w, h, 0.5))):
            cr = im.crop(rect)
            cr.load()
            dst = os.path.join(root, framing, r['uid'])
            tmp = dst + '.tmp'
            cr.save(tmp, 'JPEG', quality=V.JPEG_Q)
            os.replace(tmp, dst)
            rec['cut'][framing] = {'rect': list(rect), 'sha256': file_sha(dst)}
            if framing == 'gate':
                rec['sha256'] = rec['cut'][framing]['sha256']
                rec['dhash'] = dhash64(cr)
                rec['wh'] = [rect[2] - rect[0], rect[3] - rect[1]]
            cr.close()
        res.append((r['uid'], rec, ''))
    im.close()
    return res


def cut(a):
    import multiprocessing as mp
    root = os.path.join(a.stage, 'cut')
    for f in FRAMINGS:
        os.makedirs(os.path.join(root, f), exist_ok=True)
    doc = load_facts(a.stage)
    tdoc = load_tests(a)
    want = read_jsonl(os.path.join(a.stage, 'rows.jsonl')) + tdoc['items']
    log = os.path.join(root, 'cut.jsonl')
    done = {}
    if os.path.exists(log):
        for rec in read_jsonl(log):
            done[rec['uid']] = rec
    # a crop is kept only if it was cut from this very box
    box_of = {r['uid']: r['box'] for r in want}
    have = {u: r for u, r in done.items() if r.get('rec')
            and r['rec'].get('box') == box_of.get(u) and all(
                os.path.exists(os.path.join(root, f, u)) for f in FRAMINGS)}
    by_frame, seen = collections.defaultdict(list), set()
    for r in want:
        if r['uid'] in have or r['uid'] in seen:
            continue
        seen.add(r['uid'])
        by_frame[doc['frames'][r['image_id']]['path']].append(
            {k: r[k] for k in ('uid', 'box', 'w', 'h')})
    jobs = [(p, lst, root) for p, lst in sorted(by_frame.items())]
    say('cut: %d crops off %d frames (%d already cut)'
        % (sum(len(j[1]) for j in jobs), len(jobs), len(have)))
    if jobs:
        try:
            os.nice(10)
        except OSError:
            pass
        t0, n = time.time(), 0
        with mp.Pool(a.workers) as pool, open(log, 'a') as fh:
            for res in pool.imap_unordered(_cut_frame, jobs, chunksize=4):
                for uid, rec, why in res:
                    row = {'uid': uid, 'rec': rec, 'why': why}
                    fh.write(json.dumps(row) + '\n')
                    have[uid] = row
                n += 1
                if n % 2000 == 0:
                    fh.flush()
                    say('  %d/%d frames, %.0f s' % (n, len(jobs), time.time() - t0))
    why = collections.Counter(have[r['uid']]['why'] for r in want
                              if have.get(r['uid'], {}).get('why'))
    # the first gate's own crops are the yardstick: the same box cut here
    # must be the same bytes
    v1sha = {o['oid']: o['sha_v1'] for o in doc['objs'] if o.get('sha_v1')}
    same = diff = 0
    for r in want:
        rec = have.get(r['uid'], {}).get('rec')
        if rec and r['uid'][:-4] in v1sha:
            if rec['sha256'] == v1sha[r['uid'][:-4]]:
                same += 1
            else:
                diff += 1
    say('cut: %d of %d wanted crops cut; not cut %s' % (
        sum(1 for r in want if have.get(r['uid'], {}).get('rec')), len(want),
        dict(why)))
    say('cut: against the first gate\'s own crop files: %d identical, %d differ'
        % (same, diff))
    write_json(os.path.join(a.stage, 'cut_report.json'),
               {'not_cut': dict(why), 'same_as_catbin_v1': same,
                'differ_from_catbin_v1': diff})


def load_cut(stage):
    return {r['uid']: r['rec'] for r in read_jsonl(
        os.path.join(stage, 'cut', 'cut.jsonl')) if r.get('rec')}


# ── the pack ────────────────────────────────────────────────────────────────

def size_ref(con=None):
    """Bands of the gate crop's short side with the share of the swept
    store's boxes in each (the boxes the gate is asked about today)."""
    con = con or duck()
    q = con.execute(
        'select quantile_cont(s, [0.10, 0.25, 0.50, 0.75, 0.90]), count(*) from ('
        'select least(x2 - x1, y2 - y1) + 2 * (cast(0.12 * greatest(x2 - x1, '
        'y2 - y1) as integer) + 4) as s from read_parquet(?))',
        [GATE_WORK]).fetchone()
    qs = [round(float(v), 1) for v in q[0]]
    edges = [0.0] + qs + [1e9]
    return {'bands': [[edges[i], edges[i + 1]] for i in range(len(edges) - 1)],
            'share': [0.10, 0.15, 0.25, 0.25, 0.15, 0.10], 'boxes': int(q[1]),
            'store': 'catdet_v1 sweep, boxes at the counting confidence',
            'what': 'short side of the gate crop, px; share of the store\'s '
                    'boxes in each band'}


def _link(src, dst):
    if os.path.exists(dst):
        return
    try:
        os.link(src, dst)
    except OSError:
        import shutil
        shutil.copyfile(src, dst + '.tmp')
        os.replace(dst + '.tmp', dst)


def near_hashes(rows_, hashes, bits):
    """uids of rows whose 64-bit dHash is within `bits` of one in hashes."""
    out = set()
    hs = list(hashes)
    exact = set(hs)
    for r in rows_:
        h = r['dhash']
        if h in exact or any(bin(h ^ t).count('1') <= bits for t in hs):
            out.add(r['uid'])
    return out


def pack(a):
    tdoc = load_tests(a)
    cutd = load_cut(a.stage)
    left = collections.Counter()
    t_items = []
    for i in tdoc['items']:
        if i['uid'] in cutd:
            t_items.append(i)
        else:
            left['test:%s:not_cut' % i['set']] += 1
    t_hash = [cutd[i['uid']]['dhash'] for i in t_items]
    t_sha = {cutd[i['uid']]['sha256'] for i in t_items}
    test_ids = set(tdoc['image_ids'])
    items = []
    rws = read_jsonl(os.path.join(a.stage, 'rows.jsonl'))
    for r in rws:
        r['dhash'] = (cutd.get(r['uid']) or {}).get('dhash')
    near = near_hashes([r for r in rws if r['dhash'] is not None], t_hash,
                       NEAR_BITS)
    seen = set()
    for r in rws:
        rec = cutd.get(r['uid'])
        if not rec:
            left['%s:not_cut' % r['part']] += 1
        elif r['uid'] in near or rec['sha256'] in t_sha:
            left['%s:near_copy_of_a_test_crop' % r['part']] += 1
        elif r['uid'] in seen:
            raise SystemExit('two rows share the file name %s' % r['uid'])
        else:
            seen.add(r['uid'])
            items.append({k: r[k] for k in (
                'uid', 'part', 'src', 'old', 'label', 'kind', 'split', 'group',
                'image_id', 'short', 'conf')})
    bad = [i['uid'] for i in items if i['image_id'] in test_ids]
    if bad:
        raise SystemExit('%d training row(s) are of a test frame (e.g. %s)'
                         % (len(bad), bad[:3]))
    for i in items:
        i['fold'] = int(hkey(SEED, 'fold', i['group']) * FOLDS)
    items.sort(key=lambda i: i['uid'])
    out = os.path.normpath(a.out)
    name = os.path.basename(out)
    for f in FRAMINGS:
        os.makedirs(os.path.join(out, f), exist_ok=True)
        os.makedirs(os.path.join(out, 'tests', f), exist_ok=True)
    say('pack: linking %d training and %d test crops in %d framings'
        % (len(items), len(t_items), len(FRAMINGS)))
    nbytes = 0
    for lst, sub in ((items, ''), (t_items, 'tests')):
        for i in lst:
            for f in FRAMINGS:
                src = os.path.join(a.stage, 'cut', f, i['uid'])
                _link(src, os.path.join(out, sub, f, i['uid']))
                nbytes += os.path.getsize(src)
    with open(os.path.join(out, 'items.jsonl'), 'w') as fh:
        for i in items:
            fh.write(json.dumps(i) + '\n')
    with open(os.path.join(out, 'tests.jsonl'), 'w') as fh:
        for i in t_items:
            fh.write(json.dumps({k: i[k] for k in (
                'uid', 'set', 'half', 'label', 'kind', 'name', 'src',
                'image_id', 'short', 'disputed', 'conf')}) + '\n')
    counts = collections.Counter('%s/%s/%s' % (i['part'], i['split'], i['label'])
                                 for i in items)
    tcounts = collections.Counter('%s/%s/%s' % (i['set'], i['half'], i['kind'])
                                  for i in t_items)
    man = {'name': name, 'created': time.strftime('%Y-%m-%d'),
           'family': 'catbin', 'classes': ['cat', 'not_cat'],
           'framings': list(FRAMINGS), 'jpeg_quality': 95, 'folds': FOLDS,
           'layout': '<framing>/<uid> for items.jsonl, tests/<framing>/<uid> '
                     'for tests.jsonl',
           'parts': {'base': 'the first gate\'s own training rows (boxes of '
                             'the first dog detector)',
                     'animals': 'the other-animals project\'s boxes',
                     'v1_*': 'a person\'s answer on the box the cat detector '
                             'in use drew on the same thing',
                     'v2_*': 'the same, on the new cat detector\'s box',
                     '*_cats / *_animals / *_dogs': 'whose answer: the cat '
                     'project, the other-animals project, the dog project'},
           'tests': tdoc['name'], 'test_sets': tdoc['sets'],
           'halves': tdoc['halves'], 'seed': SEED, 'rows': len(items),
           'test_rows': len(t_items), 'bytes': nbytes,
           'counts': dict(sorted(counts.items())),
           'test_counts': dict(sorted(tcounts.items())),
           'left_out': dict(left), 'small_px': SMALL,
           'small': {'cats_at_most_%dpx' % SMALL: sum(
               1 for i in items if i['label'] == 'cat' and i['short'] <= SMALL),
               'not_cats_at_most_%dpx' % SMALL: sum(
               1 for i in items if i['label'] != 'cat' and i['short'] <= SMALL)},
           'size_ref': size_ref(),
           'labels': 'every label is a person\'s answer; a detector only '
                     'supplies the rectangle.'}
    write_json(os.path.join(out, 'manifest.json'), man, indent=1)
    doc = load_facts(a.stage)
    fmap = {}
    by_uid = {r['uid']: r for r in rws}
    by_uid.update({i['uid']: i for i in tdoc['items']})
    for i in items + t_items:
        r = by_uid[i['uid']]
        fmap[i['uid']] = {'frame': doc['frames'][r['image_id']]['path'],
                          'box': r['box']}
    write_json(os.path.join(a.stage, 'frames_map.json'), fmap)
    say('  %d rows, %.1f GiB; left out %s' % (len(items), nbytes / 2 ** 30,
                                              dict(left)))
    for k, v in sorted(counts.items()):
        say('  %-28s %6d' % (k, v))
    if a.tar:
        import subprocess
        tar = out + '.tar'
        say('  writing %s' % tar)
        subprocess.run(['tar', '-cf', tar, '-C', os.path.dirname(out), name],
                       check=True)
        sha = file_sha(tar)
        with open(tar + '.sha256', 'w') as fh:
            fh.write('%s  %s\n' % (sha, os.path.basename(tar)))
        say('  %s  %.1f GiB  sha256 %s' % (tar, os.path.getsize(tar) / 2 ** 30, sha))
    say('pack -> %s' % out)


# ── what the board shows before a machine exists ────────────────────────────

def local(a):
    tdoc = load_tests(a)
    doc = {'built': time.strftime('%Y-%m-%d'), 'tests': {'name': tdoc['name'],
                                                         'sets': {}},
           'pack': None, 'baselines': []}
    for s, (label, what) in PLAIN.items():
        e = {'label': label, 'what': what}
        for half in ('dev', 'sealed', 'continuity'):
            c = collections.Counter(i['kind'] for i in tdoc['items']
                                    if i['set'] == s and i['half'] == half)
            if c:
                e[half] = dict(sorted(c.items()))
        doc['tests']['sets'][s] = e
    if a.pack:
        with open(os.path.join(a.pack, 'manifest.json')) as fh:
            man = json.load(fh)
        items = read_jsonl(os.path.join(a.pack, 'items.jsonl'))
        doc['pack'] = {
            'name': man['name'], 'rows': man['rows'],
            'size_gib': round(man['bytes'] / 2 ** 30, 1),
            'train': dict(collections.Counter(
                i['label'] for i in items if i['split'] == 'train')),
            'val': dict(collections.Counter(
                i['label'] for i in items if i['split'] == 'val')),
            'parts': dict(sorted(collections.Counter(
                i['part'] for i in items).items())),
            'kinds': dict(sorted(collections.Counter(
                i['kind'] for i in items).items()))}
    for spec in a.baseline or []:
        name, label, path = spec.split('=', 2)
        with open(path) as fh:
            sc = json.load(fh)
        doc['baselines'].append({'name': name, 'label': label,
                                 't_eq': sc.get('t_eq'), 'sets': sc['sets'],
                                 'stratifier': False,
                                 'note': 'Scored with the kit on the working '
                                         'half of the frozen tests.'})
    write_json(a.out, doc, indent=1)
    say('local -> %s' % a.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('facts', 'tests', 'rows', 'cut', 'pack', 'local'):
        p = sub.add_parser(name)
        p.add_argument('--stage', required=True)
        if name == 'facts':
            p.add_argument('--dog-dataset', required=True)
            p.add_argument('--v2-boxes')
        if name in ('tests', 'rows', 'cut', 'pack'):
            p.add_argument('--dry', action='store_true',
                           help='work from tests_try.json in the stage '
                                'instead of the frozen tests')
        if name == 'cut':
            p.add_argument('--workers', type=int, default=4)
        if name == 'pack':
            p.add_argument('--out', required=True)
            p.add_argument('--tar', action='store_true')
        if name == 'local':
            p.add_argument('--out', required=True)
            p.add_argument('--pack')
            p.add_argument('--baseline', action='append')
    a = ap.parse_args()
    os.makedirs(a.stage, exist_ok=True)
    globals()[a.cmd](a)


if __name__ == '__main__':
    main()
