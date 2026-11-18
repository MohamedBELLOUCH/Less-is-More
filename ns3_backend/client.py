"""Persistent, checked subprocess protocol. Never substitute a Python radio."""
import hashlib
import json
from pathlib import Path
import queue
import subprocess
import threading
import numpy as np

from .scenario import manifest_lines, ns_time

SETUP_HELP = ('ns-3 Wi-Fi 7 backend is unavailable. Build the pinned worker using '
              'the notebook cell "Set up / check the ns-3 backend" before loading parameters. '
              'See ns3_backend/README.md. On Windows you can also run '
              r'.\.venv\Scripts\python.exe ns3_backend\setup_windows.py from the project folder; '
              'it builds/checks the worker and sets ns3.command automatically. '
              'No analytical fallback or training has been performed.')


def validate_config(params):
    config = params.get('ns3', {})
    if config.get('version') != '3.45' or config.get('standard') != '802.11be':
        raise ValueError('This backend is pinned to ns-3.45 and single-link 802.11be')
    sensitivity = config.get('cca_sensitivity_dbm', np.nan)
    if (isinstance(sensitivity, bool) or not np.isfinite(sensitivity)
            or not -110 <= sensitivity <= -10 or config.get('cca_ed_dbm') != -62):
        raise ValueError('Wi-Fi CCA sensitivity must be between -110 and -10 dBm; energy detection stays -62 dBm')
    if config.get('reward_mode') != 'shannon_demand_load_v1':
        raise ValueError('Select ns3.reward_mode="shannon_demand_load_v1" to explicitly enable '
                         'the linear-SINR Shannon training reward; the legacy dB reward is not valid here')
    for key in ('noise_figure_db', 'path_loss_exponent', 'reference_loss_db', 'measurement_max_age_s'):
        if not np.isfinite(config.get(key, np.nan)) or config[key] < 0:
            raise ValueError(f'ns3.{key} must be finite and nonnegative')
    if not 0 <= config.get('downlink_fraction', -1) <= 1:
        raise ValueError('ns3.downlink_fraction must be in [0,1]')
    if not isinstance(config.get('packet_size_bytes'), int) or not 64 <= config['packet_size_bytes'] <= 1400:
        raise ValueError('ns3.packet_size_bytes must be 64..1400')
    if not isinstance(config.get('mcs'), int) or not 0 <= config['mcs'] <= 13:
        raise ValueError('ns3.mcs must be 0..13')
    command = config.get('command')
    if not isinstance(command, list) or not command or not all(isinstance(v, str) and v for v in command):
        raise RuntimeError(SETUP_HELP)
    return config


def check_runtime(params):
    config = validate_config(params)
    try:
        run = subprocess.run([*config['command'], '--self-check'], capture_output=True,
                             text=True, encoding='utf-8', errors='replace', timeout=30,
                             creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if run.returncode:
            detail = (run.stderr or run.stdout).replace('\x00', '')[-2000:].strip()
            raise RuntimeError(SETUP_HELP + f' Worker exited with {run.returncode}: {detail}')
        info = json.loads(run.stdout)
        if info.get('protocol') != 1 or info.get('ns3_version') != '3.45':
            raise ValueError('Wrong worker version')
        source = Path(__file__).resolve().parent / 'cpp/lim-wifi7.cc'
        if info.get('worker_sha256') != hashlib.sha256(source.read_bytes()).hexdigest():
            raise ValueError('Worker source changed; rebuild with ns3_backend/build.py')
        return info
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        raise RuntimeError(SETUP_HELP + ' Cause: ' + str(error)) from error


def source_fingerprint():
    root = Path(__file__).resolve().parent
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob('*')) if p.suffix in ('.py', '.cc', '.h')}


class Session:
    def __init__(self, scenario, seed=42):
        self.runtime = check_runtime(scenario['simulation_params'])
        self.config = scenario['simulation_params']['ns3']
        self.process = subprocess.Popen(self.config['command'], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding='utf-8',
            bufsize=1, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        self.messages, self.errors = queue.Queue(), []
        def read_stdout():
            for line in self.process.stdout:
                self.messages.put(line)
            self.messages.put(None)
        def read_stderr():
            for line in self.process.stderr:
                self.errors.append(line)
                self.errors[:] = self.errors[-30:]
        self.readers = [threading.Thread(target=read_stdout, daemon=True),
                        threading.Thread(target=read_stderr, daemon=True)]
        for reader in self.readers:
            reader.start()
        self.time = 0.
        self.scenario = scenario
        self.ap_ids = [a.ap_id for a in scenario['APs']]
        self.sta_ids = [s.sta_id for s in scenario['STAs']]
        self.ap_index = {identifier: i for i, identifier in enumerate(self.ap_ids)}
        self.sta_index = {identifier: i for i, identifier in enumerate(self.sta_ids)}
        try:
            for line in manifest_lines(scenario, seed):
                self.process.stdin.write(line + '\n')
            self.process.stdin.flush()
            self.snapshot = self._read()
            if self.snapshot.get('protocol') != 1 or self.snapshot.get('time_ns') != 0:
                raise RuntimeError('Invalid initial ns-3 snapshot')
        except BaseException:
            self.close()
            raise

    def _read(self):
        try:
            line = self.messages.get(timeout=float(self.config.get('timeout_s', 120)))
        except queue.Empty as error:
            self.close()
            raise RuntimeError('Timed out waiting for ns-3; worker stopped. ' + ''.join(self.errors)) from error
        if line is None:
            raise RuntimeError('ns-3 exited: ' + ''.join(self.errors))
        result = json.loads(line)
        if 'error' in result:
            raise RuntimeError('ns-3: ' + result['error'])
        if 'ap_ids' in result and (result['ap_ids'] != self.ap_ids or result['sta_ids'] != self.sta_ids):
            raise RuntimeError('ns-3 observation ID ordering differs from the exported scenario')
        return result

    def _command(self, line):
        self.process.stdin.write(line + '\n')
        self.process.stdin.flush()
        return self._read()

    def associate(self, assignments):
        if assignments:
            line = 'SET ' + str(len(assignments)) + ' ' + ' '.join(
                f'{s} {-1 if a is None else a}' for s, a in assignments.items())
            if self._command(line).get('ok') is not True:
                raise RuntimeError('ns-3 did not acknowledge association commands')

    def advance(self, t):
        if ns_time(t) < ns_time(self.time):
            raise ValueError('ns-3 time cannot move backwards')
        self.snapshot = self._command(f'ADVANCE {ns_time(t)}')
        if self.snapshot.get('protocol') != 1 or self.snapshot.get('time_ns') != ns_time(t):
            raise RuntimeError('ns-3 did not stop at the requested control instant')
        self.time = float(t)
        return self.snapshot

    def set_cca(self, thresholds):
        """Set per-device Wi-Fi CCA sensitivity, without advancing simulation time."""
        entries = []
        for (kind, identifier), value in thresholds.items():
            if (kind not in ('ap', 'sta') or not np.isfinite(value) or not -110 <= value <= -10
                    or identifier not in (self.ap_index if kind == 'ap' else self.sta_index)):
                raise ValueError('Invalid CCA device or sensitivity')
            entries.append(f'{kind.upper()} {identifier} {float(value)}')
        if entries and self._command(f'CCA {len(entries)} ' + ' '.join(entries)).get('ok') is not True:
            raise RuntimeError('ns-3 did not acknowledge CCA settings')

    def close(self):
        process = getattr(self, 'process', None)
        if process is not None:
            if process.poll() is None:
                try:
                    process.stdin.write('CLOSE\n')
                    process.stdin.flush()
                    process.wait(timeout=3)
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    process.kill()
                    process.wait(timeout=3)
            for stream in (process.stdin, process.stdout, process.stderr):
                # Wait for EOF readers before closing their handles on Windows.
                if stream is process.stdout:
                    for reader in self.readers:
                        reader.join(timeout=1)
                stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
