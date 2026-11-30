#!/usr/bin/env python3
"""Add the sparse v5 cohort (human touches on 3-min cuts) to a rally window dataset (2026-11-28).

Events come straight from ``annotations/indoor/sparse/<version>/skill/<cut>.zip`` (Pascal VOC, frame numbers
from 1). Every class counts as a rally event except ``referee_*`` signals, the same policy as sparse v4
(verified: the parser reproduces v4's events.json apart from class renames). Cuts listed in ``--cuts`` without
a zip have no touches and become all no-rally. Frames come from the cut mp4 at integer seconds of REAL time
(true fps per video; the v4 builder assumed 30), 1024 px long edge, Lanczos, JPEG q88; four-frame windows
t..t+3, rally when the centre t+1.5 s is within ``--margin-sec`` of an event.

Base rows, and so the validation set, are copied unchanged. ``--holdout`` cuts never enter the training set:
they go to a separate val-only dataset (``--holdout-output``) for scoring.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from skyball_gameplay.data_root import data_root, dataset_path  # noqa: E402
from build_rally_autolabel_dataset import extract  # noqa: E402
from build_rally_hardcases_dataset import probe  # noqa: E402
from rally_frames import place_frames  # noqa: E402


def xml_events(path: Path) -> list[tuple[int, str]]:
    """(frame number from 1, class) for every non-referee object; a missing zip means no touches."""
    out = []
    if not path.exists():
        return out
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not name.endswith('.xml') or '__MACOSX' in name or name.endswith(' 2.xml'):
                continue
            frame = int(re.search(r'(\d{6})\.xml$', name).group(1))
            out += [(frame, o.findtext('name')) for o in ET.fromstring(z.read(name)).findall('object')]
    return sorted(e for e in out if not e[1].startswith('referee_'))


def rows_for(cut: str, split: str, fps: float, events: list[tuple[int, str]], frames: dict[int, str],
             margin: float, version: str) -> list[dict]:
    secs = [(f - 1) / fps for f, _ in events]
    rows = []
    for s in sorted(frames):
        if s + 3 not in frames:
            break
        centre = s + 1.5
        dist = min((abs(centre - e) for e in secs), default=float('inf'))
        label = int(dist <= margin)
        rows.append({'window_id': f'{cut}_w{s:06d}_t{s * 1000:010d}', 'source_video': f'{cut}.mp4', 'video_id': cut,
                     'split': split, 'source': f'sparse_{version}_cohort',
                     'frame_paths': [frames[s + k] for k in range(4)], 'times_sec': [float(s + k) for k in range(4)],
                     'source_frames': [round((s + k) * fps) + 1 for k in range(4)], 'center_sec': centre,
                     'nearest_event_sec': round(dist, 4) if secs else None,
                     'covered_event_ids': sorted({f'{cut}:{f}' for (f, _), e in zip(events, secs) if s <= e < s + 4}),
                     'class_name': 'rally' if label else 'no_rally', 'binary_label': label,
                     'label_policy': f'center_within_{margin}s_of_human_event',
                     'annotation_provenance': f'sparse_{version}_human_events'})
    return rows


def write(out: Path, rows: list[dict], summary: dict) -> None:
    (out / 'metadata').mkdir(parents=True, exist_ok=True)
    text = ''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows)
    (out / 'metadata/windows.jsonl').write_text(text)
    (out / 'metadata/class_to_idx.json').write_text(json.dumps({'no_rally': 0, 'rally': 1}) + '\n')
    counts = Counter(f"{r.get('source', 'sparse_v4')}|{r['split']}|{r['class_name']}" for r in rows)
    summary = {**summary, 'window_counts': dict(counts), 'windows_sha256': hashlib.sha256(text.encode()).hexdigest()}
    (out / 'metadata/summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(out.name, json.dumps(dict(counts), indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--cuts', type=Path, required=True, help='text file, one <cut>.mp4 per line')
    p.add_argument('--version', default='v5')
    p.add_argument('--frames-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--holdout', nargs='*', default=[], help='cut names kept out of training')
    p.add_argument('--holdout-output', type=Path)
    p.add_argument('--margin-sec', type=float, default=2.0)
    p.add_argument('--workers', type=int, default=6)
    args = p.parse_args()
    base, out, froot = dataset_path(args.base), dataset_path(args.output), dataset_path(args.frames_root)
    hold = dataset_path(args.holdout_output) if args.holdout_output else None
    if out.exists() or (hold and hold.exists() and args.holdout):
        p.error('Use new versioned output directories')
    cuts = sorted(Path(c).stem for c in args.cuts.read_text().split())
    if not set(args.holdout) <= set(cuts):
        p.error('--holdout names a cut not in --cuts')
    if args.holdout and hold is None:
        p.error('--holdout needs --holdout-output')
    froot.mkdir(parents=True, exist_ok=True)
    video = data_root() / 'video'
    todo = [(video / f'{c}.mp4', froot, c) for c in cuts if not (froot / 'frames_hard' / c).is_dir()]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(extract, todo))
    out.mkdir(parents=True)
    for link in sorted(q.name for q in base.iterdir() if q.name.startswith('frames')):
        place_frames(base / link, out / link)
    link = f'frames_{args.version}'
    place_frames(froot / 'frames_hard', out / link)
    base_rows = [json.loads(line) for line in (base / 'metadata/windows.jsonl').open()]
    train, held, per_cut = [], [], []
    for c in cuts:
        count, fps = probe(video / f'{c}.mp4')
        events = xml_events(data_root() / f'annotations/indoor/sparse/{args.version}/skill/{c}.zip')
        frames = {int(f.stem.rsplit('_t', 1)[1]) // 1000: f'{link}/{c}/{f.name}'
                  for f in sorted((froot / 'frames_hard' / c).glob('*.jpg'))}
        rows = rows_for(c, 'val' if c in args.holdout else 'train', fps, events, frames, args.margin_sec, args.version)
        (held if c in args.holdout else train).extend(rows)
        covered = {e for r in rows for e in r['covered_event_ids']}
        per_cut.append({'cut': c, 'split': 'holdout' if c in args.holdout else 'train', 'fps': fps, 'frames': count,
                        'events': len(events), 'events_uncovered_by_windows': len({f for f, _ in events}) - len(covered),
                        'windows': len(rows), 'rally_windows': sum(r['binary_label'] for r in rows),
                        'skills': dict(Counter(k for _, k in events))})
    summary = {'base': str(base), 'base_rows': len(base_rows), 'per_cut': per_cut,
               'args': {k: str(v) for k, v in vars(args).items()}}
    write(out, base_rows + train, summary)
    if args.holdout:
        hold.mkdir(parents=True)
        place_frames(froot / 'frames_hard', hold / link)
        write(hold, held, summary)


if __name__ == '__main__':
    main()
