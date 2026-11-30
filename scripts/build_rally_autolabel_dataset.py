#!/usr/bin/env python3
"""Add pipeline pseudo-labelled rally windows to a rally dataset (2026-11-22).

Source: 6-min cuts of unlabeled match film (``--cuts``: ``cuts.json`` from the cut selector, each with
``cut`` video path) and, per cut, a pipeline run directory under ``--runs`` named after the cut stem.
The run used the old prod gate: v8 gameplay (threshold 0.9, 5 s padding) then the detector, so
touches exist only where v8 admits play; v8 rarely drops real play, and detector false touches make
extra rally windows (the safe direction for the rally net).

Windows match the other rally builders: frames at integer seconds of real time (frame round(s*fps),
true fps per video), 1024 px long edge (Lanczos, JPEG q88), four-frame windows t..t+3, rally when the
centre t+1.5 is within ``--margin-sec`` of a detected touch (actions.csv + floor_bounce_actions.csv).
All auto-labelled rows are training rows; base rows (and so validation) are copied unchanged.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from skyball_gameplay.data_root import dataset_path  # noqa: E402
from rally_frames import place_frames  # noqa: E402
from build_rally_hardcases_dataset import LONG_EDGE, probe  # noqa: E402


def extract(job: tuple[Path, Path, str]) -> dict:
    """Frames at integer seconds (frame round(s * fps)), like build_rally_hardcases_dataset.extract but with a
    compact select expression (frame n is kept when n == round(round(n / fps) * fps)) for long cuts."""
    import subprocess
    from PIL import Image
    video, out_root, stem = job
    count, fps = probe(video)
    seconds = [s for s in range(int(count / fps) + 1) if round(s * fps) < count]
    rel_dir = Path('frames_hard') / stem
    (out_root / rel_dir).mkdir(parents=True, exist_ok=True)
    w, h = (int(x) for x in subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                                            'stream=width,height', '-of', 'csv=p=0', str(video)],
                                           check=True, capture_output=True, text=True).stdout.split(','))
    size = w * h * 3
    proc = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(video), '-vf',
                             f"select='eq(n\\,round(round(n/{fps!r})*{fps!r}))'", '-vsync', '0', '-f', 'rawvideo',
                             '-pix_fmt', 'rgb24', 'pipe:1'], stdout=subprocess.PIPE)
    paths = {}
    for s in seconds:
        raw = proc.stdout.read(size)
        if len(raw) < size:
            break
        rel = rel_dir / f'{stem}_t{s * 1000:010d}.jpg'
        im = Image.frombytes('RGB', (w, h), raw)
        scale = LONG_EDGE / max(im.size)
        im.resize((round(w * scale), round(h * scale)), Image.LANCZOS).save(out_root / rel, quality=88)
        paths[s] = str(rel)
    proc.stdout.close()
    proc.wait()
    if len(paths) < len(seconds) - 1:
        raise RuntimeError(f'{video}: got {len(paths)} frames, expected {len(seconds)}')
    return {'stem': stem, 'fps': fps, 'frames': count, 'paths': paths}


def touches(run: Path, fps: float) -> list[tuple[float, str]]:
    out = []
    for name in ('actions.csv', 'floor_bounce_actions.csv'):
        if (run / name).exists():
            out += [((int(r['fnum']) - 1) / fps, r['skill-class']) for r in csv.DictReader(open(run / name))]
    return sorted(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, required=True, help='rally dataset to extend (rows copied unchanged)')
    p.add_argument('--cuts', type=Path, required=True, help='cuts.json from the cut selector')
    p.add_argument('--runs', type=Path, required=True, help='pipeline outputs, one directory per cut stem')
    p.add_argument('--frames-root', type=Path, required=True,
                   help='where frames_auto/ is (or will be) extracted; relative = under the data root')
    p.add_argument('--output', type=Path, required=True, help='new directory; relative = under the data root')
    p.add_argument('--margin-sec', type=float, default=2.0)
    p.add_argument('--source-tag', default='autolabel_v1')
    p.add_argument('--frames-link', default='frames_auto',
                   help='name of the link to the new frames inside the output (must differ from links in --base)')
    p.add_argument('--workers', type=int, default=12)
    args = p.parse_args()
    base, out, froot = dataset_path(args.base), dataset_path(args.output), dataset_path(args.frames_root)
    if out.exists():
        p.error('Use a new versioned output directory')
    cuts = json.load(open(args.cuts))['picked']
    stems = [Path(c['cut']).stem for c in cuts]
    bad = [s for s in stems if not (args.runs / s / 'run.log').exists()
           or 'exit 0' not in (args.runs / s / 'run.log').read_text().splitlines()[-1]]
    if bad:
        p.error(f'{len(bad)} cuts have no finished pipeline run, e.g. {bad[:3]}')
    froot.mkdir(parents=True, exist_ok=True)
    todo = [(Path(c['cut']), froot, Path(c['cut']).stem) for c in cuts
            if not (froot / 'frames_hard' / Path(c['cut']).stem).is_dir()]
    if todo:
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(extract, todo))
    (out / 'metadata').mkdir(parents=True)
    for link in sorted(q.name for q in base.iterdir() if q.name.startswith('frames')):
        if link == args.frames_link:
            p.error(f'--base already has {link}; pass another --frames-link')
        place_frames(base / link, out / link)
    place_frames(froot / 'frames_hard', out / args.frames_link)
    rows = [json.loads(line) for line in (base / 'metadata/windows.jsonl').open()]
    n_base = len(rows)
    per_cut = []
    for c, stem in zip(cuts, stems):
        _, fps = probe(Path(c['cut']))
        t = touches(args.runs / stem, fps)
        secs = [t for t, _ in t]
        paths = {int(f.stem.rsplit('_t', 1)[1]) // 1000: str(Path(args.frames_link) / stem / f.name)
                 for f in sorted((froot / 'frames_hard' / stem).glob('*.jpg'))}
        n = pos = 0
        for s in sorted(paths):
            if s + 3 not in paths:
                break
            centre = s + 1.5
            dist = min((abs(centre - x) for x in secs), default=float('inf'))
            label = int(dist <= args.margin_sec)
            rows.append({'window_id': f'{stem}_w{s:06d}_t{s * 1000:010d}', 'source_video': Path(c['cut']).name,
                         'video_id': stem, 'split': 'train', 'source': args.source_tag,
                         'raw_video_path': c['raw_video_path'], 'cut_start_sec': c['start_sec'],
                         'frame_paths': [paths[s + k] for k in range(4)], 'times_sec': [float(s + k) for k in range(4)],
                         'center_sec': centre, 'nearest_event_sec': round(dist, 4) if secs else None,
                         'covered_event_ids': [f'{stem}:{x:.2f}' for x in secs if s <= x < s + 4],
                         'class_name': 'rally' if label else 'no_rally', 'binary_label': label,
                         'label_policy': f'center_within_{args.margin_sec}s_of_pipeline_touch',
                         'annotation_provenance': 'pipeline pseudo-label: v8 gameplay 0.9/pad5 -> v2x15 detector'})
            n += 1
            pos += label
        per_cut.append({'cut': stem, 'fps': fps, 'windows': n, 'rally_windows': pos, 'touches': len(secs),
                        'skills': dict(Counter(k for _, k in t)), 'gameplay_sec_human': c['gameplay_sec']})
    text = ''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows)
    (out / 'metadata/windows.jsonl').write_text(text)
    (out / 'metadata/class_to_idx.json').write_text((base / 'metadata/class_to_idx.json').read_text())
    counts = Counter(f"{r.get('source', 'sparse_v4')}|{r['split']}|{r['class_name']}" for r in rows)
    summary = {'base': str(base), 'base_rows': n_base, 'cuts': str(args.cuts), 'runs': str(args.runs),
               'args': {k: str(v) for k, v in vars(args).items()}, 'window_counts': dict(counts),
               'windows_sha256': hashlib.sha256(text.encode()).hexdigest(), 'per_cut': per_cut}
    (out / 'metadata/summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({'window_counts': dict(counts), 'cuts': len(per_cut)}, indent=1))


if __name__ == '__main__':
    main()
