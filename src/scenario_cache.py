"""Atomic scenario storage with one retained object per scenario cache directory."""
import os
from pathlib import Path
import pickle
import tempfile


def cache_directory(folder):
    """Seed/role subfolders share their enclosing Scenario or Scenarios cache."""
    folder = Path(folder).resolve()
    return next((p for p in (folder, *folder.parents)
                 if p.name.casefold() in ('scenario', 'scenarios')), folder)


def scenario_files(folder):
    root = cache_directory(folder)
    paths = []
    if not root.exists():
        return paths
    for base, directories, names in os.walk(root, followlinks=False):
        directories[:] = [name for name in directories
                          if not (Path(base) / name).is_symlink()
                          and not getattr(Path(base) / name, 'is_junction', lambda: False)()]
        for name in names:
            path = Path(base) / name
            if path.suffix == '.pkl' and not path.is_symlink() and path.is_file():
                paths.append(path)
    return paths


def latest_scenario_path(folder):
    return max(scenario_files(folder), key=lambda p: (p.stat().st_mtime_ns, p.name), default=None)


def resolve_scenario_path(path):
    """Resolve a saved figure's superseded path to its cache's current scenario."""
    path = Path(path)
    if path.is_file():
        return path
    latest = latest_scenario_path(path.parent)
    if latest is None:
        raise FileNotFoundError(f'No scenario remains in {cache_directory(path.parent)}; rerun its generation cell.')
    return latest


def retain_scenario(path):
    """Delete older scenario files only after the retained file exists."""
    keep = Path(path).resolve(strict=True)
    root = cache_directory(keep.parent)
    for candidate in scenario_files(root):
        resolved = candidate.resolve(strict=True)
        if not resolved.is_relative_to(root):
            raise ValueError(f'Scenario cache path escaped its directory: {candidate}')
        if resolved != keep:
            candidate.unlink()
    return keep


def save_scenario(scenario, destination):
    """Publish the new complete object, then remove all earlier cache entries."""
    destination = Path(destination)
    root = cache_directory(destination.parent)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / destination.name
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='wb', dir=root, prefix='.scenario-', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            pickle.dump(scenario, stream, protocol=pickle.HIGHEST_PROTOCOL)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
        return retain_scenario(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
