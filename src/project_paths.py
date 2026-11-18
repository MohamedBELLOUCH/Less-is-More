"""Repository data paths and source discovery, independent of notebook cwd."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / 'src'


def source_directory(root, package=''):
    """Locate shared Python code or a root-level native/vendor package."""
    root = Path(root)
    base = root / 'src' if (root / 'src').is_dir() else root
    if package in ('ns3_backend', 'third_party') or package.startswith('third_party/'):
        base = root
    return base / package


def source_files(root, packages=(), *, recursive=False):
    """Stable source inventory for cache invalidation; never scans result folders."""
    paths = list(source_directory(root).glob('*.py'))
    # Stage dispatch and shared orchestration affect every training/prediction
    # cache, including callers that request only their own engine package.
    paths.extend(source_directory(root, 'experiment_pipeline').glob('*.py'))
    for package in packages:
        folder = source_directory(root, package)
        paths.extend(folder.rglob('*.py') if recursive else folder.glob('*.py'))
    return sorted(set(paths))


def source_name(path, root):
    """Logical module path, unchanged when shared code moves under src/."""
    path, root = Path(path), Path(root)
    base = root / 'src' if path.is_relative_to(root / 'src') else root
    return path.relative_to(base).as_posix()
