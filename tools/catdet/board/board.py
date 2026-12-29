"""Cat detector training board: one page that shows what the rented GPU is doing.

A copy of the dog project's board (its tools/detect/board/board.py) with the
cat runs' names. Every minute this reads the run folders on the training
machine over SSH (small text files only: results tables, settings, log
tails), writes `out/board.json` and a self-contained `out/index.html`, and
serves both on localhost.

    python board.py --host ADDRESS --port SSH_PORT --key ~/.ssh/KEY

Open http://127.0.0.1:8778/ (--bind ADDRESS, repeatable, names the
interfaces served and replaces that default), or open out/index.html as a file (it reloads itself).
Nothing here holds an address or a key: they come from the command line.
`--offline` serves the last picture once the machine is gone.

The page has two tabs. "Detector" is the detector's training, read from the
machine above. "Cat gate" is the gate's training, read from its own machine:

    python board.py --offline --gate-host ADDRESS --gate-port SSH_PORT \
        --gate-key ~/.ssh/KEY [--gate-root /workspace/cat]

--offline says the detector's machine is gone (its last picture is served);
the gate machine is still read every minute. Without --gate-host the gate
tab shows the last gate picture saved in out/gate.json, and what was
prepared on this PC (out/gate_local.json, written by
tools/catgate/build_gate2.py local).
"""
import argparse
import functools
import http.server
import json
import math
import os
import shlex
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))

# What each run is, in plain words. Unknown runs get a description built
# from their settings.
META = {
    'c1_base': {
        'label': 'Baseline: cats and dogs',
        'what': 'Large model from general-purpose weights. Two classes: a '
                'dog is labelled as a dog, not left as background.'},
    'c1_cat_only': {
        'label': 'Cats only',
        'what': 'Same data with the dog labels dropped, so dogs are '
                'background the way the detector in use today was taught.'},
    'c1_init_dogdet': {
        'label': 'Start from the dog detector',
        'what': 'Same as baseline, but starting from the dog project\'s '
                'detector, which already knows these streets.'},
    'c1_tiles_only': {
        'label': 'Tiles only',
        'what': 'Same as baseline without the downscaled whole frames: only '
                'full-resolution tiles.'},
    'c1_bg_capped': {
        'label': 'Fewer empty views',
        'what': 'Same as baseline with empty views held to a quarter of the '
                'list, close to what the detector in use today saw.'},
    'c1_data_animals': {
        'label': 'More other animals',
        'what': 'Same as baseline plus empty views of cows, goats, sheep and '
                'other livestock from the other-animals project.'},
    'c2_final': {
        'label': 'Final run',
        'what': 'The long run, with the choices the short trials and the '
                'frozen tests settled.'},
}
RUNGS = {
    'c1': {'label': 'Short trials',
           'what': 'Quick runs on the same validation images, each changing '
                   'one thing. They rank choices; they are not final '
                   'scores.'},
}

# What the cost estimate assumes until a real run says otherwise. The page
# lets the reader change the first three; they are kept in out/settings.json.
FINAL_PASSES = 40
TESTS_HOURS = 1.0
LIMITS = {'price': (0.0, 1000.0), 'limit': (0.0, 1e6),
          'final_passes': (1, 500),
          # the gate machine: its own price per hour and spending limit
          'gate_price': (0.0, 1000.0), 'gate_limit': (0.0, 1e6)}

# Rough cost of a gate from the size of the model alone, relative to the
# first cat gate (ViT-L at 448 px):
#     time = model factor x (res / ref res) ** 2
# An estimate to rank candidates and to guess how long a trial not yet run
# will take, not a timing. No pass of a cat gate over the store has been
# timed, so there are no hours here: gate_local.json may carry them (a
# "speed" object with hours and boxes, see the gate tab's speed card).
GATE_SPEED = {
    'ref': {'model': 'vitl16', 'res': 448},
    'models': {'vits16': 0.12, 'vitb16': 0.33, 'vitl16': 1.0,
               'vith16plus': 2.9},
}


def clean(body):
    """Settings a reader may send: numbers in range, nothing else."""
    if not isinstance(body, dict):
        raise ValueError('not an object')
    out = {}
    for k, (lo, hi) in LIMITS.items():
        if k not in body:
            continue
        v = body[k]
        if v is None and k != 'final_passes':
            out[k] = None
            continue
        if (isinstance(v, bool) or not isinstance(v, (int, float))
                or not math.isfinite(v) or not lo <= v <= hi):
            raise ValueError(k)
        out[k] = int(v) if k == 'final_passes' else float(v)
    return out


# Runs on the training machine; prints one JSON object.
REMOTE = r'''
import csv, glob, json, os, re, shutil, subprocess, time
W = '/workspace'; R = W + '/runs'
out = {'now': time.time()}

def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=15).stdout
    except Exception:
        return ''

def secs(s):
    try:
        p = [float(x) for x in s.split(':')]
    except ValueError:
        return None
    t = 0
    for x in p:
        t = t * 60 + x
    return t

g = sh('nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader,nounits').strip().split(', ')
du = shutil.disk_usage(W)
m = {'disk_used': du.used, 'disk_total': du.total}
try:
    # when the container started: host boot time + this container's first process
    bt = next(int(l.split()[1]) for l in open('/proc/stat') if l.startswith('btime'))
    st = int(open('/proc/1/stat').read().rsplit(')', 1)[1].split()[19])
    m['up_since'] = bt + st / os.sysconf('SC_CLK_TCK')
except Exception:
    pass
if len(g) >= 6:
    def num(x):
        try:
            return float(x)
        except ValueError:
            return None
    m.update({'gpu_name': g[0], 'gpu_util': num(g[1]), 'mem_used': num(g[2]),
              'mem_total': num(g[3]), 'temp': num(g[4]), 'power': num(g[5])})
out['machine'] = m

steps = []
try:
    for line in open(W + '/logs/setup.log', errors='replace'):
        if line.startswith('[setup]'):
            steps.append(line[7:].strip())
except OSError:
    pass
out['setup'] = {'done': os.path.exists(W + '/.setup_done'), 'lines': steps[-14:]}

import yaml
rungs = []
for y in sorted(glob.glob(W + '/kit/search_*.yaml') + glob.glob(W + '/search_*.yaml')):
    try:
        cfg = yaml.safe_load(open(y))
        base = (cfg.get('base') or {}).get('args') or {}
        trials = []
        for name, t in cfg['trials'].items():
            a = dict(base); a.update((t or {}).get('args') or {})
            trials.append({'name': '%s_%s' % (cfg['rung'], name), 'epochs': a.get('epochs'),
                           'batch': a.get('batch')})
        rungs.append({'rung': cfg['rung'], 'trials': trials})
    except Exception:
        pass
out['rungs'] = rungs

active = {}
for pid in sh("pgrep -f 'dogdet/train.py'").split():
    try:
        env = open('/proc/%s/environ' % pid, 'rb').read().split(b'\0')
        for e in env:
            if e.startswith(b'RUN_NAME='):
                active[e[9:].decode()] = int(pid)
    except OSError:
        pass

TRAIN = re.compile(r'(\d+)/(\d+)\s+([\d.]+)G\s+[\d.naife+-]+\s+[\d.naife+-]+\s+[\d.naife+-]+\s+\d+\s+\d+:\s+(\d+)%.*?(\d+)/(\d+)\s+([\d.]+)(it/s|s/it)\s+([\d:.]+)<([\d:.]+)')
VAL = re.compile(r'mAP50-95\):\s+(\d+)%.*?(\d+)/(\d+)\s+([\d.]+)(it/s|s/it)\s+([\d:.]+)<([\d:.]+)')

def live(log):
    try:
        with open(log, 'rb') as f:
            f.seek(0, 2); n = f.tell(); f.seek(max(0, n - 6000))
            tail = f.read().decode('utf-8', 'replace')
    except OSError:
        return None
    lines = [l for l in re.split(r'[\r\n]+', tail) if l.strip()]
    last_train = None
    for l in reversed(lines):
        mt = TRAIN.search(l)
        if mt:
            last_train = mt
            break
    info = {}
    if last_train:
        e, n, mem, pct, i, tot, rate, unit, el, left = last_train.groups()
        r = float(rate); r = r if unit == 'it/s' else (1.0 / r if r else 0)
        info = {'epoch': int(e), 'epochs': int(n), 'mem': float(mem), 'pct': int(pct), 'step': int(i),
                'steps': int(tot), 'its': r, 'elapsed': secs(el), 'left': secs(left), 'phase': 'train'}
    for l in reversed(lines[-3:]):
        mv = VAL.search(l)
        if mv:
            pct, i, tot, rate, unit, el, left = mv.groups()
            info.update({'phase': 'val', 'val_pct': int(pct), 'val_left': secs(left)})
            break
    err = [l.strip()[:200] for l in lines[-25:] if re.search(r'Traceback|Error|out of memory|FAILED', l)]
    if err:
        info['error'] = err[-1]
    return info or None

def args_of(d):
    try:
        a = yaml.safe_load(open(d + '/args.yaml'))
    except Exception:
        return {}
    keep = ('epochs', 'batch', 'imgsz', 'optimizer', 'lr0', 'model', 'data', 'mosaic', 'close_mosaic')
    a = {k: a.get(k) for k in keep}
    a['model'] = os.path.basename(str(a.get('model') or ''))
    a['data'] = os.path.basename(str(a.get('data') or ''))
    return a

def rows_of(d):
    rows = []
    try:
        for r in csv.DictReader(open(d + '/results.csv')):
            r = {k.strip(): v for k, v in r.items()}
            def f(k):
                try:
                    return float(r[k])
                except (KeyError, ValueError):
                    return None
            rows.append({'e': int(float(r['epoch'])), 't': f('time'),
                         'p': f('metrics/precision(B)'), 'r': f('metrics/recall(B)'),
                         'm50': f('metrics/mAP50(B)'), 'm95': f('metrics/mAP50-95(B)'),
                         'tl': sum(x for x in (f('train/box_loss'), f('train/cls_loss'), f('train/dfl_loss')) if x is not None),
                         'vl': sum(x for x in (f('val/box_loss'), f('val/cls_loss'), f('val/dfl_loss')) if x is not None)})
    except Exception:
        pass
    return rows

runs = []
names = sorted({os.path.basename(p.rstrip('/')) for p in glob.glob(R + '/*/')}
               | {os.path.basename(p)[:-4] for p in glob.glob(R + '/*.log')})
for name in names:
    d = R + '/' + name
    log = d + '.log'
    run = {'name': name, 'args': args_of(d), 'rows': rows_of(d), 'active': name in active,
           'live': live(log), 'has_best': os.path.exists(d + '/weights/best.pt')}
    try:
        run['log_age'] = time.time() - os.path.getmtime(log)
    except OSError:
        pass
    # settings are written once when training starts, the table after each pass
    for k, f in (('t_start', d + '/args.yaml'), ('t_end', d + '/results.csv')):
        try:
            run[k] = os.path.getmtime(f)
        except OSError:
            pass
    # which training list this run reads
    try:
        y = yaml.safe_load(open(W + '/dataset_%s.yaml' % name))
        run['train_list'] = os.path.basename(str(y.get('train')))
        p = os.path.join(y['path'], y['train'])
        run['train_n'] = sum(1 for l in open(p) if l.strip()) if os.path.isfile(p) else None
    except Exception:
        pass
    runs.append(run)
out['runs'] = runs

# how many views each training list holds: a longer list is a longer pass
lists = {}
for p in glob.glob(W + '/data/*/*.txt'):
    try:
        lists[os.path.basename(p)] = sum(1 for l in open(p) if l.strip())
    except OSError:
        pass
out['lists'] = lists

search = []
for f in sorted(glob.glob(W + '/logs/search_*.log')):
    try:
        search += [l.strip()[:220] for l in open(f, errors='replace') if l.startswith('[dogdet]')][-12:]
    except OSError:
        pass
out['search_log'] = search[-12:]
out['backup'] = [l.strip() for l in sh("tmux capture-pane -p -t catdet:backup 2>/dev/null | grep '^\\[push\\]' | tail -3").splitlines()]

# the trials' quick scores, then the full ones (which win where both exist)
scores = {}
for f in sorted(glob.glob(W + '/scores_trials/*.json')) + sorted(glob.glob(W + '/scores/*.json')):
    try:
        d = json.load(open(f))
        for body in (d.get('modes') or {}).values():
            body.pop('items', None)          # per-frame detail stays on the machine
        scores[os.path.basename(f)[:-5]] = d
    except Exception:
        pass
out['scores'] = [{'name': k, 'data': v} for k, v in scores.items()]
print(json.dumps(out))
'''


# Runs on the gate's training machine; prints one JSON object. The root can
# be pointed elsewhere for tests only (BOARD_GATE_ROOT, see collect_gate).
REMOTE_GATE = r'''
import csv, glob, json, os, re, shutil, subprocess, time
W = os.environ.get('BOARD_GATE_ROOT') or '/workspace'
G = W + '/gate'; R = G + '/runs'
out = {'now': time.time()}

def sh(cmd):
    try:
        return subprocess.run(cmd, shell=not isinstance(cmd, list), capture_output=True, text=True, timeout=15).stdout
    except Exception:
        return ''

def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None

g = sh('nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader,nounits').strip().split(', ')
du = shutil.disk_usage(W)
m = {'disk_used': du.used, 'disk_total': du.total}
try:
    # when the container started: host boot time + this container's first process
    bt = next(int(l.split()[1]) for l in open('/proc/stat') if l.startswith('btime'))
    st = int(open('/proc/1/stat').read().rsplit(')', 1)[1].split()[19])
    m['up_since'] = bt + st / os.sysconf('SC_CLK_TCK')
except Exception:
    pass
if len(g) >= 6:
    def num(x):
        try:
            return float(x)
        except ValueError:
            return None
    m.update({'gpu_name': g[0], 'gpu_util': num(g[1]), 'mem_used': num(g[2]),
              'mem_total': num(g[3]), 'temp': num(g[4]), 'power': num(g[5])})
out['machine'] = m

steps = []
try:
    for line in open(W + '/logs/setup.log', errors='replace'):
        if line.startswith('[setup]'):
            steps.append(line[7:].strip())
except OSError:
    pass
out['setup'] = {'done': os.path.exists(W + '/.setup_done'), 'lines': steps[-14:]}

# the plan: one file per rung, trials in the order they will run. The rungs
# come in the order the kit runs them: the first rung, the held-out fifths,
# then the rest.
rungs = []
try:
    import yaml
except ImportError:
    yaml = None
def turn(path):
    n = os.path.basename(path)
    return ({'gate_r1.yaml': 0, 'gate_folds.yaml': 1}.get(n, 2), n)
for y in sorted(glob.glob(W + '/kit/gate_*.yaml'), key=turn) if yaml else []:
    try:
        cfg = yaml.safe_load(open(y))
        rung = str(cfg['rung'])
        base = (cfg.get('base') or {}).get('set') or {}
        trials = []
        for name, t in (cfg.get('trials') or {}).items():
            t = t or {}
            own = t.get('set') or {}
            a = dict(base); a.update(own)
            trials.append({'name': '%s_%s' % (rung, name), 'trial': str(name),
                           'label': str(t.get('label') or name), 'what': str(t.get('what') or ''),
                           'seed_of': '%s_%s' % (rung, t['seed_of']) if t.get('seed_of') else None,
                           'set': own, 'passes': a.get('stop_at') or a.get('epochs')})
        rungs.append({'rung': rung, 'label': str(cfg.get('label') or rung),
                      'what': str(cfg.get('what') or ''), 'base': base, 'trials': trials})
    except Exception:
        pass
out['rungs'] = rungs

# which runs are training this minute: the folder each trainer writes to
active = set()
for pid in sh(['pgrep', '-f', 'train_gate[.]py']).split():
    try:
        argv = open('/proc/%s/cmdline' % pid, 'rb').read().decode('utf-8', 'replace').split('\0')
    except OSError:
        continue
    for i, x in enumerate(argv):
        o = argv[i + 1] if x == '--out' and i + 1 < len(argv) else (x[6:] if x.startswith('--out=') else None)
        if o and (not os.path.isabs(o) or os.path.realpath(os.path.dirname(o.rstrip('/'))) == os.path.realpath(R)):
            active.add(os.path.basename(o.rstrip('/')))

def rows_of(d):
    rows = []
    try:
        with open(d + '/results.csv', newline='') as f:
            for r in csv.DictReader(f):
                row = {}
                for k, v in r.items():
                    k = (k or '').strip(); v = (v or '').strip() if isinstance(v, str) else ''
                    if not k or not v:
                        continue                 # an empty cell: not available
                    try:
                        row[k] = float(v)
                    except ValueError:
                        pass
                if 'epoch' in row:
                    row['epoch'] = int(row['epoch'])
                    rows.append(row)
    except Exception:
        pass
    return rows

def error_in(log):
    try:
        with open(log, 'rb') as f:
            f.seek(0, 2); n = f.tell(); f.seek(max(0, n - 6000))
            tail = f.read().decode('utf-8', 'replace')
    except OSError:
        return None
    lines = [l for l in re.split(r'[\r\n]+', tail) if l.strip()]
    err = [l.strip()[:200] for l in lines[-25:] if re.search(r'Traceback|Error|out of memory|FAILED|refused', l)]
    return err[-1] if err else None

RECIPE = ('model', 'framing', 'res', 'unfreeze', 'epochs', 'stop_at', 'batch', 'lr_head', 'lr_backbone',
          'layer_decay', 'wd', 'seed', 'parts', 'holdout', 'fold', 'size_match', 'shrink_p', 'flag_mode',
          'label_smooth')
SUMMARY = ('seconds_total', 'seconds_per_pass', 'peak_gpu_gib', 'n_train', 'gpu')
REPORT = ('run', 'model', 'label', 'note', 'pack', 'halves', 't_eq', 'val', 'sets')

runs = []
names = sorted({os.path.basename(p.rstrip('/')) for p in glob.glob(R + '/*/')}
               | {os.path.basename(p)[:-4] for p in glob.glob(R + '/*.log')})
for name in names:
    d = R + '/' + name
    log = d + '.log'
    rec = load(d + '/recipe.json')
    rec = rec if isinstance(rec, dict) else {}
    recipe = rec.get('recipe') if isinstance(rec.get('recipe'), dict) else None
    prog = load(d + '/progress.json')
    prog = prog if isinstance(prog, dict) else None
    summ = load(d + '/summary.json')
    sc = load(d + '/scores.json')                # its per-crop answers ("p") stay on the machine
    run = {'name': name,
           'recipe': {k: recipe.get(k) for k in RECIPE if k in recipe} if recipe else None,
           'pack': rec.get('pack'), 'rows': rows_of(d), 'progress': prog,
           'summary': {k: summ.get(k) for k in SUMMARY} if isinstance(summ, dict) else None,
           'done': os.path.exists(d + '/done'), 'active': name in active,
           'scores': {k: sc.get(k) for k in ('t_eq', 'val', 'sets')} if isinstance(sc, dict) else None,
           'error': None}
    try:
        run['log_age'] = time.time() - os.path.getmtime(log)
    except OSError:
        pass
    if not run['done']:
        err = prog.get('error') if prog and prog.get('phase') == 'failed' else None
        run['error'] = str(err or error_in(log) or '')[:300] or None
    runs.append(run)
out['runs'] = runs

scores = []
for f in sorted(glob.glob(G + '/scores/*.json')):
    d = load(f)
    if isinstance(d, dict) and 'a' in d and 'b' in d:
        continue                 # two reports compared, not one gate's scores
    if isinstance(d, dict):
        scores.append({'name': os.path.basename(f)[:-5], 'data': {k: d[k] for k in REPORT if k in d}})
out['scores'] = scores

search = []
try:
    search = [l.strip()[:220] for l in open(W + '/logs/gate_search.log', errors='replace') if l.startswith('[gate]')]
except OSError:
    pass
out['search_log'] = search[-12:]
out['backup'] = [l.strip() for l in sh("tmux capture-pane -p -t gate:backup 2>/dev/null | grep '^\\[push\\]' | tail -3").splitlines()]
print(json.dumps(out, default=str))
'''


def ask(cmd, script):
    """Run a script through `cmd`; the last line it prints is the answer."""
    r = subprocess.run(cmd, input=script, capture_output=True, text=True,
                       timeout=90)
    line = next((l for l in reversed(r.stdout.splitlines())
                 if l.startswith('{')), None)
    if not line:
        raise RuntimeError((r.stderr or r.stdout or 'no answer').strip()
                           .splitlines()[-1][:200])
    return json.loads(line)


def ssh(host, port, user, key, env=''):
    return ['ssh', '-i', os.path.expanduser(key), '-o', 'IdentitiesOnly=yes',
            '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20',
            '-o', 'ServerAliveInterval=10', '-p', str(port),
            '%s@%s' % (user, host), env + 'python -']


def collect(a):
    return ask(ssh(a.host, a.port, a.user, a.key), REMOTE)


def finite(x):
    """The same thing with every NaN or infinity turned into None: one of
    them in the page's data would stop the whole page from loading."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {str(k): finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [finite(v) for v in x]
    return x


def collect_gate(a):
    root = os.environ.get('BOARD_GATE_ROOT')
    if root:        # tests only: a folder on this PC laid out like the machine
        return finite(ask([sys.executable, '-'], REMOTE_GATE))
    # --gate-root: the kit's folder on a machine that holds another kit in
    # /workspace (deploy.sh ROOT=...); the script there reads it from the
    # same variable the tests use
    env = ('BOARD_GATE_ROOT=%s ' % shlex.quote(a.gate_root)
           if a.gate_root else '')
    return finite(ask(ssh(a.gate_host, a.gate_port, a.gate_user,
                          a.gate_key or a.key, env), REMOTE_GATE))


class Gate:
    """The gate tab's side of the picture. It has its own machine, so it
    succeeds or fails on its own: nothing here can take the detector's
    picture down. The last good picture is kept in out/gate.json."""

    EMPTY = {'machine': {}, 'setup': {}, 'rungs': [], 'runs': [],
             'scores': [], 'search_log': [], 'backup': [],
             'collected_at': None}

    def __init__(self, a):
        self.a = a
        self.live = bool(not a.gate_offline and (
            a.gate_host or os.environ.get('BOARD_GATE_ROOT')))
        self.path = os.path.join(a.out, 'gate.json')
        self.local = os.path.join(a.out, 'gate_local.json')
        self.last = self.read(self.path)

    @staticmethod
    def read(path):
        try:
            with open(path) as f:
                d = finite(json.load(f))
            return d if isinstance(d, dict) else None
        except (OSError, ValueError):
            return None

    def stamp(self):
        """Changes when a file the offline picture is made of changes."""
        def mtime(p):
            try:
                return os.path.getmtime(p)
            except OSError:
                return None
        return mtime(self.path), mtime(self.local)

    def picture(self):
        problem = None
        if self.live:
            try:
                g = collect_gate(self.a)
                g['collected_at'] = time.time()
                tmp = self.path + '.part'
                with open(tmp, 'w') as f:
                    json.dump(g, f, separators=(',', ':'))
                os.replace(tmp, self.path)
                self.last = g
            except Exception as e:      # keep showing the last good picture
                problem = str(e)[:200] or type(e).__name__
                print('gate collect failed: %s' % problem, flush=True)
        else:
            self.last = self.read(self.path) or self.last
        g = dict(self.EMPTY)
        g.update(self.last or {})
        g['problem'] = problem
        g['offline'] = not self.live
        g['local'] = self.read(self.local)      # what was prepared on this PC
        g['speed'] = GATE_SPEED
        g['every'] = self.a.every
        return g


def dress(data, a):
    """Add what only this side knows: plain-word names, kinds, money."""
    rung_of = {t['name']: (g['rung'], t) for g in data.get('rungs', [])
               for t in g['trials']}
    known = {r['name']: r for r in data.get('runs', [])}
    runs = []
    for name in list(rung_of) + [n for n in known if n not in rung_of]:
        r = known.get(name) or {'name': name, 'rows': [], 'args': {},
                                'active': False, 'live': None}
        meta = META.get(name, {})
        rung, t = rung_of.get(name, (None, {}))
        r['kind'] = 'trial' if rung else (
            'final' if 'final' in name else 'other')
        r['rung'] = rung
        r['label'] = meta.get('label') or name
        r['what'] = meta.get('what') or ''
        r['speed'] = meta.get('speed', 1.0)
        r['epochs'] = (r.get('args') or {}).get('epochs') or t.get('epochs')
        r['batch'] = (r.get('args') or {}).get('batch') or t.get('batch')
        done = len(r['rows'])
        err = (r.get('live') or {}).get('error')
        if r['epochs'] and done >= r['epochs']:
            r['status'] = 'done'
        elif r.get('active'):
            r['status'] = 'running'
        elif name not in known:
            r['status'] = 'queued'
        elif err or any(('%s FAILED' % name) in l
                        for l in data.get('search_log', [])):
            r['status'] = 'failed'
        else:
            r['status'] = 'stopped'
        runs.append(r)
    data['runs'] = runs
    data['rung_info'] = RUNGS
    data['plan'] = {'tests_hours': TESTS_HOURS}
    data['every'] = a.every
    return data


def write(a, data):
    os.makedirs(a.out, exist_ok=True)
    blob = json.dumps(data, separators=(',', ':'))
    with open(os.path.join(HERE, 'board.html')) as f:
        page = f.read().replace('__BOARD_DATA__', blob.replace('</', '<\\/'))
    for name, text in (('board.json', blob), ('index.html', page)):
        tmp = os.path.join(a.out, name + '.part')
        with open(tmp, 'w') as f:
            f.write(text)
        os.replace(tmp, os.path.join(a.out, name))


class State:
    """The last picture and the reader's settings, written together."""

    def __init__(self, a):
        self.a = a
        self.lock = threading.Lock()
        self.data = None
        self.path = os.path.join(a.out, 'settings.json')
        self.settings = {'price': a.price, 'limit': a.credit,
                         'final_passes': FINAL_PASSES,
                         'gate_price': a.gate_price,
                         'gate_limit': a.gate_credit}
        try:
            with open(self.path) as f:
                self.settings.update(clean(json.load(f)))
        except (OSError, ValueError):
            pass

    def show(self, data):
        with self.lock:
            self.data = data
            data['settings'] = dict(self.settings)
            write(self.a, data)

    def save(self, new):
        with self.lock:
            self.settings.update(new)
            tmp = self.path + '.part'
            with open(tmp, 'w') as f:
                json.dump(self.settings, f)
            os.replace(tmp, self.path)
            if self.data is not None:
                self.data['settings'] = dict(self.settings)
                write(self.a, self.data)
            return dict(self.settings)


class Quiet(http.server.SimpleHTTPRequestHandler):
    state = None

    def end_headers(self):
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()

    def log_message(self, *args):
        pass

    def do_POST(self):
        """POST /settings with a JSON object: price, limit, final_passes,
        gate_price, gate_limit."""
        def answer(code, obj):
            blob = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)
        if self.path.split('?')[0].rstrip('/') != '/settings':
            return answer(404, {'error': 'not found'})
        # a JSON content type keeps other sites' pages from posting here
        if 'application/json' not in (self.headers.get('Content-Type') or ''):
            return answer(415, {'error': 'send application/json'})
        try:
            n = int(self.headers.get('Content-Length') or 0)
            if not 0 < n <= 2000:
                raise ValueError('size')
            new = clean(json.loads(self.rfile.read(n)))
        except ValueError as e:
            return answer(400, {'error': 'bad value: %s' % e})
        answer(200, self.state.save(new))


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--host')
    p.add_argument('--port', type=int, default=22)
    p.add_argument('--user', default='root')
    p.add_argument('--key', default='~/.ssh/id_ed25519')
    p.add_argument('--every', type=int, default=60, help='seconds')
    p.add_argument('--serve', type=int, default=8778,
                   help='port to serve on, 0 for none')
    p.add_argument('--bind', action='append',
                   help='address to serve on; repeat for several '
                        '(default 127.0.0.1)')
    p.add_argument('--out', default=os.path.join(HERE, 'out'))
    p.add_argument('--price', type=float,
                   help='dollars per hour, until the page says otherwise')
    p.add_argument('--credit', type=float,
                   help='spending limit in dollars, until the page says '
                        'otherwise')
    p.add_argument('--once', action='store_true')
    p.add_argument('--offline', action='store_true',
                   help='the detector machine is gone: serve its last '
                        'picture and do not contact it')
    p.add_argument('--gate-host',
                   help='the machine training the cat gate; without it the '
                        'gate tab shows the last picture saved')
    p.add_argument('--gate-port', type=int, default=22)
    p.add_argument('--gate-root',
                   help='the gate kit\'s folder on its machine, when it is '
                        'not /workspace (deploy.sh ROOT=...)')
    p.add_argument('--gate-user', default='root')
    p.add_argument('--gate-key', help='default: the same as --key')
    p.add_argument('--gate-offline', action='store_true',
                   help='the gate machine is gone: serve its last picture '
                        'and do not contact it')
    p.add_argument('--gate-price', type=float,
                   help='dollars per hour of the gate machine, until the '
                        'page says otherwise')
    p.add_argument('--gate-credit', type=float,
                   help='spending limit of the gate machine in dollars, '
                        'until the page says otherwise')
    a = p.parse_args()
    if not a.offline and not a.host:
        p.error('--host is required unless --offline')

    os.makedirs(a.out, exist_ok=True)
    state = Quiet.state = State(a)
    if a.serve and not a.once:
        for addr in a.bind or ['127.0.0.1']:
            srv = http.server.ThreadingHTTPServer(
                (addr, a.serve), functools.partial(Quiet, directory=a.out))
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            print('serving http://%s:%d/' % (addr, a.serve), flush=True)

    gate = Gate(a)
    if a.offline:
        with open(os.path.join(a.out, 'board.json')) as f:
            data = json.load(f)
        data['offline'] = True
        data['problem'] = None
        seen = None
        while True:
            # the gate has its own machine: keep reading it; with none, the
            # page is written again only when the gate's files here change
            if gate.live or gate.stamp() != seen:
                data['gate'] = gate.picture()
                data['written_at'] = time.time()
                state.show(data)
                seen = gate.stamp()
            if a.once:
                return
            time.sleep(a.every)

    last = None
    while True:
        try:
            data = dress(collect(a), a)
            data['collected_at'] = time.time()
            data['problem'] = None
            last = data
        except Exception as e:      # keep showing the last good picture
            data = dict(last or {'runs': [], 'rungs': [], 'machine': {},
                                 'setup': {}, 'scores': [], 'backup': [],
                                 'rung_info': RUNGS, 'every': a.every})
            data['problem'] = str(e)[:200]
            data.setdefault('collected_at', None)
            print('collect failed: %s' % data['problem'], flush=True)
        data['gate'] = gate.picture()
        data['written_at'] = time.time()
        state.show(data)
        if a.once:
            return
        time.sleep(a.every)


if __name__ == '__main__':
    main()
