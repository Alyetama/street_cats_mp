#!/usr/bin/env python3
"""Print what a gate run leaves behind, one line per file:
name <TAB> path on the machine <TAB> key under the results prefix.

    python plan_put.py RUNG.yaml [RUNG.yaml ...] [--final NAME ...]

The trial names come from the rung files, so the backup list and the search
cannot drift apart. Weights are listed for trials and final fits, not for the
held-out fifths (they are five throwaway fits)."""
import argparse
import re

RUN_FILES = ('recipe.json', 'results.csv', 'progress.json', 'scores.json',
             'summary.json', 'config.json', 'selfcheck.json', 'val_p.json',
             'oof.json', 'log.txt')
RUNS = '/workspace/gate/runs'
SCORES = '/workspace/gate/scores'


def read_rung(path):
    """(rung, [trial names]) of a rung file. Read by its layout (a top-level
    `rung:` line; trial names two spaces in under `trials:`), so this runs
    in a Python without PyYAML; search_gate.py reads the same file with it,
    and selftest.py holds the two readings together."""
    rung, trials, inside = None, [], False
    with open(path) as fh:
        for line in fh:
            m = re.match(r'rung:\s*(\S+)', line)
            if m:
                rung = m.group(1)
            if re.match(r'\S', line):
                inside = line.startswith('trials:')
            m = re.match(r'  ([A-Za-z0-9_]+):', line)
            if inside and m:
                trials.append(m.group(1))
    if not rung or not trials:
        raise SystemExit('%s: no rung name or no trials' % (path,))
    return rung, trials


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rungs', nargs='+')
    ap.add_argument('--final', action='append', default=['final'])
    a = ap.parse_args()
    runs = []
    for path in a.rungs:
        rung, trials = read_rung(path)
        for t in trials:
            runs.append(('%s_%s' % (rung, t), rung != 'f'))
        for ext in ('txt', 'json'):
            n = '%s_summary.%s' % (rung, ext)
            print('%s\t%s/%s\t%s' % (n, RUNS, n, n))
    runs += [(n, True) for n in a.final]
    for run, weights in runs:
        for f in RUN_FILES + (('trainable.pt',) if weights else ()):
            print('%s/%s\t%s/%s/%s\truns/%s/%s' % (run, f, RUNS, run, f,
                                                    run, f))
        print('%s/train.log\t%s/%s.log\truns/%s/train.log' % (run, RUNS, run,
                                                              run))
    names = ['gen1', 'gen1_sealed']
    for n in a.final:
        names += [n, n + '_sealed', n + '_vs_gen1', n + '_vs_gen1_sealed']
    for n in names:
        print('scores/%s\t%s/%s.json\tscores/%s.json' % (n, SCORES, n, n))
    print('flags.json\t/workspace/gate/flags.json\tflags.json')
    print('sealed_openings\t/workspace/pack/sealed_openings.jsonl\t'
          'sealed_openings.jsonl')
    for n in ('setup.log', 'gate_search.log'):
        print('logs/%s\t/workspace/logs/%s\tlogs/%s' % (n, n, n))


if __name__ == '__main__':
    main()
