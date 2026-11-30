"""Give a dataset its own frame folder as real files (unified_dataset holds no symlinks: it is archived to Drive)."""
import os
import shutil
from pathlib import Path


def place_frames(src: Path, dst: Path) -> None:
    """Hardlink every file under SRC into the new folder DST (a copy where hardlinks are not possible)."""
    src, dst = Path(src).resolve(), Path(dst)
    if not src.is_dir():
        raise FileNotFoundError(src)
    dst.mkdir(parents=True)
    for root, _, names in os.walk(src):
        folder = dst / Path(root).relative_to(src)
        folder.mkdir(exist_ok=True)
        for name in names:
            try:
                os.link(Path(root) / name, folder / name)
            except OSError:
                shutil.copy2(Path(root) / name, folder / name)
