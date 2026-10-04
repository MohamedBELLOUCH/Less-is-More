"""Launch the built worker with its ns-3 shared-library search path (stdlib only)."""
import json
import os
from pathlib import Path
import sys


def launch(root, arguments):
    root = Path(root).resolve()
    build = json.loads((root/'lim-worker.json').read_text(encoding='utf-8'))
    executable = Path(build['executable']).resolve(strict=True)
    if not executable.is_relative_to(root/'build'):
        raise RuntimeError('Worker executable must be inside this ns-3 build directory')
    environment = dict(os.environ)
    environment['LD_LIBRARY_PATH'] = str(root/'build/lib') + (
        ':'+environment['LD_LIBRARY_PATH'] if environment.get('LD_LIBRARY_PATH') else '')
    os.execve(str(executable), [str(executable), *arguments], environment)


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit('Usage: python3 launch.py /path/to/ns-3.45 [worker arguments]')
    launch(sys.argv[1], sys.argv[2:])
