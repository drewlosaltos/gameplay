#!/usr/bin/env python3
"""Decode the full10 matches once, at 1 Hz, with the same sampling and geometry as score_gameplay_pipeline_inputs.py (letterbox models).

One uint8 array per match, (frames, H, W, 3) after LetterboxResize, plus a JSON note. CPU only.
"""
import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

REPO = Path('/home/atao/vsdevel/skyball/gameplay')  # the checkout the reference scorer runs from
sys.path[:0] = [str(REPO / 'scripts'), str(REPO), '/home/atao/vsdevel/skyball/pipeline']


def build(job):
    from PIL import Image
    from gameplay_wide_video import iter_wide_rgb_frames
    from skyball_gameplay.preprocessing import LetterboxResize
    path, out, size = job
    manifest, timing = json.loads(path.read_text()), json.loads((path.parent / 'gameplay_timing.json').read_text())
    video, name = Path(manifest['video']), path.parent.name
    dst = out / f'{name}.npy'
    if dst.exists():
        return name, 'cached'
    t = time.monotonic()
    geometry = LetterboxResize(size)
    from skyball_pipeline.gameplay_runtime import probe_video
    info = probe_video(video)
    n, tmp = timing['sampled_frames'], out / f'{name}.tmp.npy'
    mm = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.uint8, shape=(n, size[0], size[1], 3))
    k = 0
    for frame in iter_wide_rgb_frames(video, sample_fps=1., duration_limit_sec=timing['source_frames'] / info['fps'],
                                      long_edge=max(size)):
        if k >= n:
            raise RuntimeError(f'{name}: more than {n} frames')
        mm[k] = np.asarray(geometry(Image.fromarray(frame)))
        k += 1
    if k != n:
        raise RuntimeError(f'{name}: {k} frames, expected {n}')
    mm.flush()
    (out / f'{name}.json').write_text(json.dumps({'video': str(video), 'video_bytes': video.stat().st_size, 'frames': n, 'image_size': size,
                                                  'decode_sec': round(time.monotonic() - t, 1)}) + '\n')
    tmp.rename(dst)
    return name, f'{n} frames, {time.monotonic() - t:.0f} s'


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pipeline-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--size', type=int, nargs=2, default=[384, 672])
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args()
    from skyball_gameplay.full10 import validate_full10_inputs
    a.output.mkdir(parents=True, exist_ok=True)
    jobs = [(q, a.output, a.size) for q in validate_full10_inputs(a.pipeline_root)]
    with ProcessPoolExecutor(a.workers) as pool:
        for r in pool.map(build, jobs):
            print(*r, flush=True)
    print('all matches cached', flush=True)
