#!/usr/bin/env python3
"""Rebuild the validation windows of v4 cuts whose video is not ~30 fps, at true 1 s spacing (2026-11-29).

The v4 builder assumed 30 fps, so a 60-fps cut gave frames 0.5 s apart. This replaces only those cuts' val rows
in BASE (every other row is copied unchanged) with windows sampled at integer seconds of real time, which is what
the production pipeline sees after decimating to ~30 fps. Frames come from ``images_full`` (native frame numbers),
1024 px long edge, Lanczos, JPEG q88, same as before. Events are the same human v4 events.
``--only-output`` writes a val-only set of just the rebuilt cuts, for scoring.
"""
import argparse, hashlib, json, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from skyball_gameplay.data_root import data_root, dataset_path  # noqa: E402
from build_rally_sparse_v5_dataset import rows_for, write  # noqa: E402
from build_rally_hardcases_dataset import probe  # noqa: E402
from rally_frames import place_frames  # noqa: E402

DATA = data_root()
PSEUDO = DATA / ('derived/detector/pseudo/sparse_v4_xl_dense_fullcls_ctx12_active6_stable_'
                 'ballactor_h085_low035_deduptrackids_human_events')


def extract(job):
    from PIL import Image
    cut, fps, count, root = job
    d = root / 'frames_val30' / cut
    d.mkdir(parents=True, exist_ok=True)
    out = {}
    for s in range(int((count - 1) / fps) + 1):
        f = round(s * fps) + 1
        if f > count:
            break
        dst = d / f'{cut}_t{s * 1000:010d}.jpg'
        if not dst.exists():
            with Image.open(DATA / 'images_full' / cut / f'{f:06d}.jpg') as im:
                im = im.convert('RGB')
                sc = 1024 / max(im.size)
                im = im.resize((round(im.width * sc), round(im.height * sc)), Image.LANCZOS)
                tmp = dst.with_suffix('.tmp.jpg')
                im.save(tmp, quality=88)
                tmp.rename(dst)
        out[s] = f'frames_val30/{cut}/{dst.name}'
    return cut, out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--frames-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--only-output', type=Path, required=True)
    p.add_argument('--fps-min', type=float, default=28.0, help='cuts with fps in [fps-min, 31] are left alone')
    a = p.parse_args()
    base, froot, out, only = (dataset_path(x) for x in (a.base, a.frames_root, a.output, a.only_output))
    if out.exists() or only.exists():
        p.error('Use new versioned output directories')
    rows = [json.loads(l) for l in open(base / 'metadata/windows.jsonl')]
    cuts = sorted({r['video_id'] for r in rows if r['split'] == 'val' and not r.get('source')})  # v4 val cuts
    info = {}
    for c in cuts:
        count, fps = probe(DATA / 'video' / f'{c}.mp4')
        if not a.fps_min <= fps <= 31:
            n = int(json.loads((PSEUDO / c / 'metadata.json').read_text())['num_frames'])
            assert abs(n - count) <= 2, (c, n, count)
            info[c] = (n, fps)
    print('rebuilding', {c: (n, round(f, 2)) for c, (n, f) in info.items()})
    with ProcessPoolExecutor(6) as ex:
        frames = dict(ex.map(extract, [(c, f, n, froot) for c, (n, f) in info.items()]))
    new, rep = [], {}
    for c, (n, fps) in info.items():
        ev = sorted((int(e['frame']), e['skill']) for e in json.loads((PSEUDO / c / 'events.json').read_text())['events'])
        r = rows_for(c, 'val', fps, ev, frames[c], 2.0, 'v4')
        for x in r:
            x['source'] = 'sparse_v4_fpsfix'
        new += r
        cov = {e for x in r for e in x['covered_event_ids']}
        old = [x for x in rows if x['video_id'] == c]
        oc = {e for x in old for e in x['covered_event_ids']}
        rep[c] = {'fps': fps, 'frames': n, 'events': len({f for f, _ in ev}), 'windows_old': len(old), 'windows_new': len(r),
                  'rally_old': sum(x['binary_label'] for x in old), 'rally_new': sum(x['binary_label'] for x in r),
                  'uncovered_events': sorted(oc - cov)}
    kept = [x for x in rows if x['video_id'] not in info]
    out.mkdir(parents=True)
    for l in base.iterdir():
        if l.is_dir() and l.name.startswith('frames'):
            place_frames(l, out / l.name)
    place_frames(froot / 'frames_val30', out / 'frames_val30')
    s = {'base': str(base), 'rebuilt': rep}
    write(out, kept + new, s)
    only.mkdir(parents=True)
    place_frames(froot / 'frames_val30', only / 'frames_val30')
    write(only, new, s)
    print(json.dumps(rep, indent=1))


main()
