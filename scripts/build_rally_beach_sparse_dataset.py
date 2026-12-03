#!/usr/bin/env python3
"""Build the beach rally window dataset from beach sparse human touches (2026-12-03).

Same label policy as the indoor rally nets: a window of frames at t, t+1, t+2, t+3 s is ``rally`` when its
centre t+1.5 s is within ``--margin-sec`` (2.0) of a human event; every class counts except ``referee_*``.
Events come from ``annotations/beach/sparse/<version>/skill/<cut>.zip`` (Pascal VOC). Beach frame files are
``images_full/<cut>/<cut>_NNNNNN.jpg`` numbered from 0, and the XML names use the same number, so an event at
frame f is at f / fps seconds. Frames are taken at integer seconds of REAL time (frame round(s * fps), true
fps per cut), 1024 px long edge, Lanczos, JPEG q88, written as new files under the output folder (no links).

fps: ``annotations/beach/sparse/<version>/cuts.json`` for cuts listed there; otherwise ffprobe of
``video/<cut>.mp4``. ``--val-cuts`` are written with split ``val`` (whole films held out); all others ``train``.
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
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from skyball_gameplay.data_root import data_root, dataset_path  # noqa: E402
from build_rally_hardcases_dataset import probe  # noqa: E402

LONG_EDGE = 1024


def xml_events(path: Path) -> list[tuple[int, str]]:
    """(frame number from 0, class) for every non-referee object in a beach skill zip."""
    out = []
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not name.endswith('.xml') or '__MACOSX' in name or name.endswith(' 2.xml'):
                continue
            frame = int(re.search(r'_(\d{6})\.xml$', name).group(1))
            out += [(frame, o.findtext('name')) for o in ET.fromstring(z.read(name)).findall('object')]
    return sorted(e for e in out if not e[1].startswith('referee_'))


def extract(job: tuple[str, float, int, Path]) -> dict[int, str]:
    from PIL import Image
    cut, fps, count, out = job
    rel_dir = Path('frames') / cut
    (out / rel_dir).mkdir(parents=True, exist_ok=True)
    frames = {}
    s = 0
    while round(s * fps) < count:
        rel = rel_dir / f'{cut}_t{s * 1000:010d}.jpg'
        dst = out / rel
        if not dst.exists():
            src = data_root() / 'images_full' / cut / f'{cut}_{round(s * fps):06d}.jpg'
            with Image.open(src) as im:
                im = im.convert('RGB')
                scale = LONG_EDGE / max(im.size)
                im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
                tmp = dst.with_suffix('.tmp.jpg')
                im.save(tmp, quality=88)
                tmp.rename(dst)
        frames[s] = str(rel)
        s += 1
    return frames


def rows_for(cut, split, fps, events, frames, margin, version):
    secs = [f / fps for f, _ in events]
    rows = []
    for s in sorted(frames):
        if s + 3 not in frames:
            break
        centre = s + 1.5
        dist = min((abs(centre - e) for e in secs), default=float('inf'))
        label = int(dist <= margin)
        rows.append({'window_id': f'{cut}_w{s:06d}_t{s * 1000:010d}', 'source_video': f'{cut}.mp4', 'video_id': cut,
                     'split': split, 'source': f'beach_sparse_{version}',
                     'frame_paths': [frames[s + k] for k in range(4)], 'times_sec': [float(s + k) for k in range(4)],
                     'source_frames_from0': [round((s + k) * fps) for k in range(4)], 'center_sec': centre,
                     'nearest_event_sec': round(dist, 4) if secs else None,
                     'covered_event_ids': sorted({f'{cut}:{f}' for (f, _), e in zip(events, secs) if s <= e < s + 4}),
                     'class_name': 'rally' if label else 'no_rally', 'binary_label': label,
                     'label_policy': f'center_within_{margin}s_of_human_event',
                     'annotation_provenance': f'beach_sparse_{version}_human_events'})
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--version', default='v1')
    p.add_argument('--output', type=Path, required=True,
                   help='new versioned folder, e.g. derived/gameplay/rally_beach_sparse_v1_m2_<date>_r1')
    p.add_argument('--val-cuts', nargs='+', required=True)
    p.add_argument('--margin-sec', type=float, default=2.0)
    p.add_argument('--workers', type=int, default=12)
    args = p.parse_args()
    out = dataset_path(args.output)
    if out.exists():
        p.error('Use a new versioned output directory')
    ann = data_root() / f'annotations/beach/sparse/{args.version}'
    meta = json.loads((ann / 'cuts.json').read_text())['cuts']
    cuts = sorted(z.stem for z in (ann / 'skill').glob('*.zip'))
    if not set(args.val_cuts) <= set(cuts):
        p.error(f'unknown val cuts: {sorted(set(args.val_cuts) - set(cuts))}')
    info = {}
    for c in cuts:
        count = len(list((data_root() / 'images_full' / c).glob(f'{c}_*.jpg')))
        if c in meta:
            fps, fps_source = float(Fraction(meta[c]['fps'])), 'cuts.json'
        else:
            fps, fps_source = probe(data_root() / 'video' / f'{c}.mp4')[1], 'ffprobe'
        if abs(count / fps - 180) > 2:
            p.error(f'{c}: {count} frames at {fps} fps is not ~180 s')
        info[c] = (fps, count, fps_source)
    out.mkdir(parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        frame_maps = dict(zip(cuts, pool.map(extract, [(c, info[c][0], info[c][1], out) for c in cuts])))
    rows, per_cut = [], []
    for c in cuts:
        fps, count, fps_source = info[c]
        split = 'val' if c in args.val_cuts else 'train'
        events = xml_events(ann / 'skill' / f'{c}.zip')
        r = rows_for(c, split, fps, events, frame_maps[c], args.margin_sec, args.version)
        rows += r
        covered = {e for w in r for e in w['covered_event_ids']}
        per_cut.append({'cut': c, 'split': split, 'kind': meta.get(c, {}).get('kind', 'sparse_v0'), 'fps': fps,
                        'fps_source': fps_source, 'frames': count, 'events': len(events),
                        'events_uncovered_by_windows': len({f'{c}:{f}' for f, _ in events}) - len(covered),
                        'windows': len(r), 'rally_windows': sum(w['binary_label'] for w in r),
                        'skills': dict(Counter(k for _, k in events))})
    (out / 'metadata').mkdir()
    text = ''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows)
    (out / 'metadata/windows.jsonl').write_text(text)
    (out / 'metadata/class_to_idx.json').write_text(json.dumps({'no_rally': 0, 'rally': 1}) + '\n')
    counts = Counter(f"{r['split']}|{r['class_name']}" for r in rows)
    summary = {'label_policy': f'window centre (t+1.5 s) within {args.margin_sec} s of a human beach sparse '
                               f'{args.version} event (all classes except referee_*)',
               'annotations': f'annotations/beach/sparse/{args.version}', 'long_edge': LONG_EDGE,
               'val_cuts': sorted(args.val_cuts), 'window_counts': dict(counts),
               'windows_sha256': hashlib.sha256(text.encode()).hexdigest(), 'per_cut': per_cut,
               'args': {k: str(v) for k, v in vars(args).items()}}
    (out / 'metadata/summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(dict(counts), indent=1))


if __name__ == '__main__':
    main()
