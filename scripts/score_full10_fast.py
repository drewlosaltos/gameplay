#!/usr/bin/env python3
"""Fast full10 scoring for letterbox rally nets: cached frames, large batches, bf16 (or FP32) encoder.

Output layout equals score_gameplay_pipeline_inputs.py (scores.csv + metadata.json per match), so full10_metrics.py reads it.
Needs the frame cache from build_full10_frame_cache.py. Checked against the FP32 scorer by compare_full10_scores.py.
"""
import argparse, csv, hashlib, json, sys, threading, queue, time
from pathlib import Path
import numpy as np
import torch

REPO = Path('/home/atao/vsdevel/skyball/gameplay')
sys.path[:0] = [str(REPO / 'scripts'), str(REPO), '/home/atao/vsdevel/skyball/pipeline']
from skyball_gameplay.full10 import validate_full10_inputs
from evaluate_gameplay_gate import load_model, score_embeddings, atomic_write_scores

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--checkpoint', type=Path, required=True)
p.add_argument('--pipeline-root', type=Path, required=True)
p.add_argument('--cache', type=Path, required=True)
p.add_argument('--output-root', type=Path, required=True)
p.add_argument('--dtype', choices=('bf16', 'fp32'), default='bf16')
p.add_argument('--batch', type=int, default=64)
p.add_argument('--shard', type=int, default=0)
p.add_argument('--num-shards', type=int, default=1)
a = p.parse_args()
paths = validate_full10_inputs(a.pipeline_root)
torch.set_num_threads(4)
device = torch.device('cuda:0')
t0 = time.monotonic()
model, meta = load_model(a.checkpoint, device)
assert meta['input_frames'] == 4 and meta['resize_mode'] == 'letterbox'
sha = hashlib.sha256()
with a.checkpoint.open('rb') as f:
    for block in iter(lambda: f.read(8 << 20), b''):
        sha.update(block)
size = list(meta['image_size'])
mean = torch.tensor(meta['normalization_mean'], device=device)[None, :, None, None]
std = torch.tensor(meta['normalization_std'], device=device)[None, :, None, None]
amp = torch.autocast('cuda', torch.bfloat16, enabled=a.dtype == 'bf16')
print(f'model loaded in {time.monotonic() - t0:.1f} s', flush=True)


def batches(frames):
    q = queue.Queue(4)
    def load():
        for s in range(0, len(frames), a.batch):
            q.put(torch.from_numpy(np.ascontiguousarray(frames[s:s + a.batch])).pin_memory())
        q.put(None)
    threading.Thread(target=load, daemon=True).start()
    while (x := q.get()) is not None:
        yield x


for path in paths[a.shard::a.num_shards]:
    name, start = path.parent.name, time.monotonic()
    manifest = json.loads(path.read_text())
    timing = json.loads((path.parent / 'gameplay_timing.json').read_text())
    note = json.loads((a.cache / f'{name}.json').read_text())
    video = Path(manifest['video'])
    assert video.stat().st_size == note['video_bytes'] == manifest['inputs']['video']['size_bytes'] and note['image_size'] == size
    frames = np.load(a.cache / f'{name}.npy', mmap_mode='r')
    assert len(frames) == timing['sampled_frames']
    embeddings = []
    with torch.inference_mode():
        for x in batches(frames):
            x = x.to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.).sub_(mean).div_(std)
            with amp:
                e = torch.flatten(model.encoder(x), 1)
            embeddings.append(e.float().cpu())
    scores = score_embeddings(torch.cat(embeddings), model, device, 4, meta['gameplay_class_index'], 2048)
    assert len(scores) == timing['windows']
    out = a.output_root / name
    out.mkdir(parents=True, exist_ok=False)
    atomic_write_scores(out / 'scores.csv', list(range(len(scores))), scores, 4.)
    sec = time.monotonic() - start
    (out / 'metadata.json').write_text(json.dumps({'match': name, 'checkpoint': str(a.checkpoint), 'checkpoint_sha256': sha.hexdigest(),
        'video': str(video), 'runtime': f'score_full10_fast.py {a.dtype}, batch {a.batch}, cached frames {a.cache}',
        'model': meta, 'score_count': len(scores), 'sampled_frames': len(frames), 'elapsed_sec': sec}, indent=2) + '\n')
    print('COMPLETE', name, len(scores), round(sec, 1), f'{len(frames) / sec:.0f} frames/s', flush=True)
print(f'TOTAL {time.monotonic() - t0:.1f} s', flush=True)
