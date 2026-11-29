#!/usr/bin/env python3
"""Compare two full10 score dirs: per-window differences, 0.5 crossings, and the full10 metrics (th 0.5 and dead time at <= 4 misses)."""
import csv, json, sys
from pathlib import Path
import numpy as np
sys.path[:0] = ['/home/atao/vsdevel/skyball/gameplay/scripts', '/home/atao/vsdevel/skyball/gameplay']
import evaluate_rally as ev

def load(d):
    return {p.parent.name: np.array([float(r['score_gameplay']) for r in csv.DictReader(open(p))]) for p in sorted(Path(d).glob('*/scores.csv'))}
ref, new = load(sys.argv[1]), load(sys.argv[2])
assert set(ref) == set(new)
THS = [0.9, 0.7, 0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01]
flips = {t: sum(int(((ref[k] >= t) != (new[k] >= t)).sum()) for k in ref) for t in THS}
d = np.concatenate([new[k] - ref[k] for k in ref])
print('windows', len(d), '| max abs diff', f'{np.abs(d).max():.4f}', '| mean abs', f'{np.abs(d).mean():.6f}', '| > 0.01:', int((np.abs(d) > .01).sum()))
print('threshold crossings changed', flips)
for name, dir_ in (('reference', sys.argv[1]), ('new', sys.argv[2])):
    pol = ev.evaluate(ev.load_full10(Path(dir_)), 2.0, 1.0, [(t, 0.0) for t in THS])['fixed_policies']
    print(name, {t: (pol[f'{t}:0.0']['events_missed'], round(100 * pol[f'{t}:0.0']['dead_time_rejection'], 2)) for t in THS})

# pass = same events missed at every threshold from 0.5 to 0.1, and dead time rejected within 0.2 points
def pol_of(d):
    return ev.evaluate(ev.load_full10(Path(d)), 2.0, 1.0, [(t, 0.0) for t in THS])['fixed_policies']
A, B = pol_of(sys.argv[1]), pol_of(sys.argv[2])
bad = [t for t in THS if .1 <= t <= .5 and (A[f'{t}:0.0']['events_missed'] != B[f'{t}:0.0']['events_missed']
                                             or abs(A[f'{t}:0.0']['dead_time_rejection'] - B[f'{t}:0.0']['dead_time_rejection']) > .002)]
print('CHECK', 'FAIL at thresholds ' + str(bad) if bad else 'PASS')
sys.exit(1 if bad else 0)
