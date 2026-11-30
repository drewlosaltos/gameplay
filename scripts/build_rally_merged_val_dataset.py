#!/usr/bin/env python3
"""Rally dataset with one monolithic validation set: BASE's train and val rows, plus HOLDOUT's val rows.

No window is changed; BASE and HOLDOUT are read only and frames are placed as real files. Refuses to write over an existing
output, and fails if a cut is in both train and val, a window id repeats, or a frame file is missing.
"""
import argparse, hashlib, json
from collections import Counter
from pathlib import Path

from rally_frames import place_frames


def load(d):
    return [json.loads(l) for l in open(d / 'metadata' / 'windows.jsonl')]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--holdout', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error(f'{a.output} exists')
    base, hold = load(a.base), load(a.holdout)
    assert all(r['split'] == 'val' for r in hold)
    rows = base + hold
    assert len({r['window_id'] for r in rows}) == len(rows), 'duplicate window id'
    tr = {r['video_id'] for r in rows if r['split'] == 'train'}
    va = {r['video_id'] for r in rows if r['split'] == 'val'}
    assert not tr & va, f'cuts in train and val: {tr & va}'
    links = {}
    for d in (a.base, a.holdout):
        for l in d.iterdir():
            if l.is_dir() and l.name.startswith('frames'):
                assert links.setdefault(l.name, l.resolve()) == l.resolve(), l.name
    miss = {f for r in rows if r['split'] == 'val' for f in r['frame_paths']
            if not (links[f.split('/')[0]] / f.split('/', 1)[1]).is_file()}
    assert not miss, f'{len(miss)} missing val frames'
    (a.output / 'metadata').mkdir(parents=True)
    for n, t in links.items():
        place_frames(t, a.output / n)
    blob = ''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows)
    (a.output / 'metadata/windows.jsonl').write_text(blob)
    (a.output / 'metadata/class_to_idx.json').write_bytes((a.base / 'metadata/class_to_idx.json').read_bytes())
    s = {'base': str(a.base), 'holdout': str(a.holdout), 'val_cuts': sorted(va), 'train_cuts': len(tr),
         'window_counts': {'|'.join(k): v for k, v in sorted(Counter((r.get('source', 'sparse_v4'), r['split'], r['class_name']) for r in rows).items())},
         'val_events': len({e for r in rows if r['split'] == 'val' for e in r['covered_event_ids']}),
         'windows_sha256': hashlib.sha256(blob.encode()).hexdigest()}
    (a.output / 'metadata/summary.json').write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


main()
