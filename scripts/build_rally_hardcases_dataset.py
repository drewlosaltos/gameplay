#!/usr/bin/env python3
"""Add human-labeled rally hard cases to a rally window dataset (2026-11-22).

Hard cases: ``hard_cases/rally_classification/<version>`` under the data root, 30-s clips
centred on a touch the prod model called and a coach deleted (``clips.csv``,
``touches.csv``). Windows match ``build_rally_sparse_dataset.py``: frames at integer clip
seconds, 1024 px long edge (Lanczos, JPEG q88), four-frame windows t..t+3, rally when the
centre t+1.5 is within ``--margin-sec`` (2 s) of a touch labeled ``good``. False-positive
touches are not events, so the deleted plays label as no rally.

Split by club (``clips.csv`` ``club``): ``--val-clubs`` are forced into validation and
further clubs are drawn (seeded) until ``--val-fraction`` of clips is held out.

Output: a new dataset holding the base rows unchanged (``frames/`` hardlinked, never
symlinked) plus the hard-case rows (``frames_hard/``), each tagged with ``source``. Training
hard-case rows can be repeated with ``--hard-train-repeat``.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from skyball_gameplay.data_root import data_root, dataset_path  # noqa: E402
from rally_frames import place_frames  # noqa: E402

LONG_EDGE = 1024


def probe(video: Path) -> tuple[int, float]:
    out = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_packets', '-show_entries',
                          'stream=nb_read_packets,r_frame_rate', '-of', 'json', str(video)],
                         check=True, capture_output=True, text=True).stdout
    s = json.loads(out)['streams'][0]
    num, den = (int(x) for x in s['r_frame_rate'].split('/'))
    return int(s['nb_read_packets']), num / den


def extract(job: tuple[Path, Path, str]) -> dict:
    """Frames at integer seconds (frame index round(s * fps)), resized like the base dataset."""
    from PIL import Image
    video, out_root, stem = job
    count, fps = probe(video)
    seconds = [s for s in range(int(count / fps) + 1) if round(s * fps) < count]
    rel_dir = Path('frames_hard') / stem
    (out_root / rel_dir).mkdir(parents=True, exist_ok=True)
    picks = '+'.join(f'eq(n\\,{round(s * fps)})' for s in seconds)
    raw = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(video), '-vf', f"select='{picks}'",
                          '-vsync', '0', '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1'],
                         check=True, capture_output=True).stdout
    w, h = (int(x) for x in subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                                            'stream=width,height', '-of', 'csv=p=0', str(video)],
                                           check=True, capture_output=True, text=True).stdout.split(','))
    size = w * h * 3
    if len(raw) != size * len(seconds):
        raise RuntimeError(f'{video}: got {len(raw) // size} frames, expected {len(seconds)}')
    paths = {}
    for i, s in enumerate(seconds):
        rel = rel_dir / f'{stem}_t{s * 1000:010d}.jpg'
        im = Image.frombytes('RGB', (w, h), raw[i * size:(i + 1) * size])
        scale = LONG_EDGE / max(im.size)
        im.resize((round(w * scale), round(h * scale)), Image.LANCZOS).save(out_root / rel, quality=88)
        paths[s] = str(rel)
    return {'stem': stem, 'fps': fps, 'frames': count, 'paths': paths}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, required=True, help='base rally dataset (e.g. rally_sparse_v4_m2_20261105_r2)')
    p.add_argument('--hard', type=Path, default=Path('hard_cases/rally_classification/v1'))
    p.add_argument('--output', type=Path, required=True, help='new directory; relative = under the data root')
    p.add_argument('--margin-sec', type=float, default=2.0)
    p.add_argument('--val-clubs', default='Nova,SC', help='forced into validation (full10 club teams)')
    p.add_argument('--val-fraction', type=float, default=0.1, help='target share of clips')
    p.add_argument('--seed', type=int, default=20261122)
    p.add_argument('--hard-train-repeat', type=int, default=1)
    p.add_argument('--frames-from', type=Path, help='reuse frames_hard from an earlier build')
    p.add_argument('--workers', type=int, default=12)
    args = p.parse_args()
    hard, out = dataset_path(args.hard), dataset_path(args.output)
    if out.exists():
        p.error('Use a new versioned output directory')
    clips = list(csv.DictReader(open(hard / 'clips.csv')))
    touches = defaultdict(list)
    for t in csv.DictReader(open(hard / 'touches.csv')):
        touches[t['clip']].append(t)
    clubs = sorted({c['club'] for c in clips})
    forced = {c for c in args.val_clubs.split(',') if c}
    missing = forced - set(clubs)
    if missing:
        p.error(f'val clubs not in clips.csv: {sorted(missing)}')
    val = set(forced)
    rest = [c for c in clubs if c not in val]
    random.Random(args.seed).shuffle(rest)
    clips_per_club = defaultdict(int)
    for c in clips:
        clips_per_club[c['club']] += 1
    target = round(args.val_fraction * len(clips))
    for club in rest:
        held = sum(clips_per_club[c] for c in val)
        if held >= target:
            break
        if held + clips_per_club[club] <= target + 1:
            val.add(club)
    (out / 'metadata').mkdir(parents=True)
    place_frames(args.base / 'frames', out / 'frames')
    if args.frames_from:
        place_frames(args.frames_from / 'frames_hard', out / 'frames_hard')
        extracted = None
    jobs = [(hard / 'clips' / c['clip'], out, Path(c['clip']).stem) for c in clips]
    if not args.frames_from:
        with ProcessPoolExecutor(args.workers) as pool:
            extracted = {r['stem']: r for r in pool.map(extract, jobs)}
    rows = []
    for line in (args.base / 'metadata/windows.jsonl').open():
        rows.append(dict(json.loads(line), source='sparse_v4'))
    per_clip = []
    for c in clips:
        stem = Path(c['clip']).stem
        if extracted is not None:
            paths = extracted[stem]['paths']
        else:
            paths = {int(f.stem.rsplit('_t', 1)[1]) // 1000: str(Path('frames_hard') / stem / f.name)
                     for f in sorted((out / 'frames_hard' / stem).glob('*.jpg'))}
        split = 'val' if c['club'] in val else 'train'
        good = sorted((float(t['touch_clip_s']), t['event_id']) for t in touches[c['clip']] if t['touch_label'] == 'good')
        fake = [float(t['touch_clip_s']) for t in touches[c['clip']] if t['touch_label'] != 'good']
        n = 0
        for s in sorted(paths):
            if s + 3 not in paths:
                break
            centre = s + 1.5
            dist = min((abs(centre - t) for t, _ in good), default=float('inf'))
            label = int(dist <= args.margin_sec)
            row = {'window_id': f'{stem}_w{s:06d}_t{s * 1000:010d}', 'source_video': c['clip'], 'video_id': stem,
                   'split': split, 'source': 'hard_rally_' + hard.name, 'kind': c['kind'], 'club': c['club'],
                   'frame_paths': [paths[s + k] for k in range(4)], 'times_sec': [float(s + k) for k in range(4)],
                   'center_sec': centre, 'nearest_event_sec': round(dist, 4) if good else None,
                   'nearest_false_touch_sec': round(min((abs(centre - t) for t in fake), default=float('inf')), 4)
                   if fake else None,
                   'covered_event_ids': [f'{c["job"]}:{e}' for t, e in good if s <= t < s + 4],
                   'class_name': 'rally' if label else 'no_rally', 'binary_label': label,
                   'label_policy': f'center_within_{args.margin_sec}s_of_good_touch',
                   'annotation_provenance': 'coach deletions checked by chad (hard_cases README)'}
            repeat = args.hard_train_repeat if split == 'train' else 1
            rows += [dict(row, repeat_copy=k) if k else row for k in range(repeat)]
            n += 1
        per_clip.append({'clip': c['clip'], 'club': c['club'], 'kind': c['kind'], 'split': split, 'windows': n,
                         'good_touches': len(good), 'false_touches': len(fake)})
    text = ''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows)
    (out / 'metadata/windows.jsonl').write_text(text)
    (out / 'metadata/class_to_idx.json').write_text((args.base / 'metadata/class_to_idx.json').read_text())
    counts = defaultdict(int)
    for r in rows:
        counts[f"{r['source']}|{r['split']}|{r['class_name']}"] += 1
    summary = {'base': str(args.base.resolve()), 'hard': str(hard), 'args': {k: str(v) for k, v in vars(args).items()},
               'val_clubs': sorted(val), 'train_clubs': sorted(set(clubs) - val), 'window_counts': dict(counts),
               'windows_sha256': hashlib.sha256(text.encode()).hexdigest(), 'per_clip': per_clip}
    (out / 'metadata/summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({'val_clubs': len(val), 'clubs': len(clubs), 'window_counts': dict(counts)}, indent=1))


if __name__ == '__main__':
    main()
