"""Idempotent notebook setup with visible output; no scenario generation or training."""
from collections import deque
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

from .client import check_runtime


def _stop_setup(process):
    if process.poll() is not None:
        return
    if sys.platform == 'win32':
        # Only the process tree created by this cell; never stop the WSL service.
        subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'],
                       capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
    else:
        process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def _stream_setup(command, project, log_path):
    environment = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8')
    tail = deque(maxlen=30)
    options = {'creationflags': subprocess.CREATE_NO_WINDOW} if sys.platform == 'win32' else {}
    with log_path.open('w', encoding='utf-8') as log:
        log.write('Command: '+json.dumps(command)+'\n')
        log.flush()
        process = subprocess.Popen(command, cwd=project, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace',
            bufsize=1, env=environment, **options)
        try:
            for line in process.stdout:
                tail.append(line.rstrip())
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            code = process.wait()
        except BaseException:
            _stop_setup(process)
            raise
        finally:
            process.stdout.close()
    if code:
        raise RuntimeError(f'ns-3 setup failed (exit {code}). Full log: {log_path}\n'
                           + '\n'.join(tail))


def ensure_backend(project_root, *, distribution='Ubuntu', jobs=2, rebuild=False, radio_backend=None,
                   parameters_path=None):
    """Reuse a checked worker or build it, then reread and verify the saved JSON.

    Run before loading simulation parameters. OS restart requirements are shown
    in the build output and cannot be bypassed by a notebook cell. A failed setup
    never starts training or silently selects the analytical backend.
    radio_backend overrides the JSON selection in memory, for notebook controls.
    """
    if isinstance(jobs, bool) or not isinstance(jobs, int) or jobs < 1:
        raise ValueError('Build jobs must be a positive integer')
    if not isinstance(distribution, str) or not distribution.strip():
        raise ValueError('A WSL distribution name is required')
    project = Path(project_root).resolve()
    parameters = (project/'Experiment 1/simulation_parameters.json' if parameters_path is None
                  else Path(parameters_path).resolve())
    params = json.loads(parameters.read_text(encoding='utf-8'))
    backend = params.get('radio_backend', 'python') if radio_backend is None else radio_backend
    params['radio_backend'] = backend
    if backend == 'python':
        print('Python radio backend selected; ns-3 setup skipped.')
        return {'status': 'skipped', 'radio_backend': 'python'}
    if backend != 'ns3':
        raise ValueError('radio_backend must be python or ns3')
    try:
        runtime = check_runtime(params)
    except RuntimeError:
        # Scientific configuration errors (ValueError) are NOT installation issues.
        runtime = None
    if runtime is not None and not rebuild:
        print('ns-3 Wi-Fi 7 backend is ready. Reusing the existing build.')
        return {'status': 'ready', 'runtime': runtime}
    if sys.platform != 'win32':
        raise RuntimeError('Automatic notebook installation currently supports Windows/WSL. '
                           'Build the Linux worker using ns3_backend/README.md and set ns3.command.')
    directory = project/'tmp/ns3-setup'
    directory.mkdir(parents=True, exist_ok=True)
    log_path = directory/('notebook-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f')+'.log')
    command = [sys.executable, '-u', str(project/'ns3_backend/setup_windows.py'),
               '--distribution', distribution, '--jobs', str(jobs)]
    if parameters_path is not None:
        command += ['--parameters', str(parameters)]
    print('Setting up ns-3. Compiler/install output will appear below.', flush=True)
    print('Log:', log_path, flush=True)
    _stream_setup(command, project, log_path)
    fresh = json.loads(parameters.read_text(encoding='utf-8'))
    runtime = check_runtime(fresh)
    print('ns-3 is ready and the JSON is updated. Continue with the next notebook cell.')
    return {'status': 'built', 'runtime': runtime, 'log_path': str(log_path)}
