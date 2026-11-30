"""Rally datasets own real frame files; unified_dataset must not contain symlinks."""
import importlib.util
from pathlib import Path

REPO = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location('rally_frames', REPO / 'scripts/rally_frames.py')
rally_frames = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rally_frames)


def test_place_frames_makes_real_files(tmp_path):
    (tmp_path / 'real/cut').mkdir(parents=True)
    (tmp_path / 'real/cut/a.jpg').write_bytes(b'x')
    (tmp_path / 'base').symlink_to(tmp_path / 'real')
    rally_frames.place_frames(tmp_path / 'base', tmp_path / 'out/frames')
    assert (tmp_path / 'out/frames/cut/a.jpg').read_bytes() == b'x'
    assert not any(p.is_symlink() for p in (tmp_path / 'out').rglob('*'))


def test_builders_create_no_symlinks():
    for f in (REPO / 'scripts').glob('build_rally_*.py'):
        assert 'symlink_to' not in f.read_text(), f.name
