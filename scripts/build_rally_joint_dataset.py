#!/usr/bin/env python3
"""Build a joint rally window list from existing rally datasets, without copying or linking frames (2026-12-03).

The output folder holds only ``metadata/``. Each row is copied from a source dataset's window list with its
``frame_paths`` rewritten as ``../<source folder>/<path>``, so frames stay in the source folders (which own them)
and the loader resolves them as ``<output>/../<source>/...``. Keep the source folders next to the output.

``--train SRC:LIST`` adds the train rows of ``SRC/metadata/LIST``; ``--val SRC:LIST`` adds its val rows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from skyball_gameplay.data_root import dataset_path  # noqa: E402


def rows(spec: str, split: str, out: Path) -> list[dict]:
    src, name = spec.split(':')
    src = dataset_path(src)
    if src.parent != out.parent:
        raise SystemExit(f'{src} must sit next to {out}')
    picked = []
    for line in (src / 'metadata' / name).open():
        r = json.loads(line)
        if r['split'] != split:
            continue
        r['frame_paths'] = [f'../{src.name}/{p}' for p in r['frame_paths']]
        r['joint_source'] = f'{src.name}/metadata/{name}'
        picked.append(r)
    return picked


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--train', nargs='+', required=True, metavar='SRC:LIST')
    p.add_argument('--val', nargs='+', required=True, metavar='SRC:LIST')
    args = p.parse_args()
    out = dataset_path(args.output)
    if out.exists():
        p.error('Use a new versioned output directory')
    all_rows = [r for s in args.train for r in rows(s, 'train', out)] + \
               [r for s in args.val for r in rows(s, 'val', out)]
    missing = [f for r in all_rows for f in r['frame_paths'] if not (out / f).resolve().is_file()]
    if missing:
        raise SystemExit(f'{len(missing)} frames missing, e.g. {missing[:3]}')
    (out / 'metadata').mkdir(parents=True)
    text = ''.join(json.dumps(r, sort_keys=True) + '\n' for r in all_rows)
    (out / 'metadata/windows.jsonl').write_text(text)
    (out / 'metadata/class_to_idx.json').write_text(json.dumps({'no_rally': 0, 'rally': 1}) + '\n')
    counts = Counter(f"{r['joint_source']}|{r['split']}|{r['class_name']}" for r in all_rows)
    summary = {'train': args.train, 'val': args.val, 'window_counts': dict(counts),
               'windows_sha256': hashlib.sha256(text.encode()).hexdigest(),
               'note': 'frames are not in this folder: frame_paths point to ../<source folder>/ (no links, no copies)'}
    (out / 'metadata/summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(dict(counts), indent=1))


if __name__ == '__main__':
    main()
