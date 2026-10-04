"""Build/check the WSL worker and configure Experiment 1. No experiment or training."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def wsl_text(data):
    return data.decode('utf-16-le' if b'\x00' in data else 'utf-8', errors='replace').strip()


def setup(distribution='Ubuntu', jobs=2, parameters_path=None):
    project = Path(__file__).resolve().parents[1]
    prefix = ['wsl.exe', '--distribution', distribution, '--user', 'root', '--']
    probe = subprocess.run([*prefix, '/bin/true'], capture_output=True, timeout=60)
    if probe.returncode:
        listing = subprocess.run(['wsl.exe', '--list', '--quiet'], capture_output=True, timeout=30)
        listing_text = wsl_text(listing.stdout+listing.stderr)
        if listing.returncode and ('E_ACCESSDENIED' in listing_text or 'Access is denied' in listing_text):
            raise RuntimeError('Windows denied access to the WSL service. Run Jupyter under your '
                               'normal Windows account with WSL access.\n'+listing_text)
        installed = [line.strip() for line in wsl_text(listing.stdout).splitlines()]
        if distribution not in installed:
            print('Installing the selected WSL distribution:', distribution, flush=True)
            subprocess.run(['wsl.exe', '--install', '--distribution', distribution,
                            '--no-launch', '--web-download'], check=True)
            probe = subprocess.run([*prefix, '/bin/true'], capture_output=True, timeout=60)
    if probe.returncode:
        raise RuntimeError(
            'WSL/Ubuntu is not ready. Finish its Windows installation and restart if requested, '
            'then rerun this command. No experiment settings were changed.\n' +
            wsl_text(probe.stdout+probe.stderr))
    linux_project = wsl_text(subprocess.check_output([*prefix, 'wslpath', '-a', str(project)], timeout=30))
    print('Installing compiler dependencies and building ns-3. This may take several minutes.', flush=True)
    subprocess.run([*prefix, 'python3', linux_project+'/ns3_backend/setup_linux.py',
                    linux_project, '--jobs', str(jobs)], check=True)
    command = ['wsl.exe', '--distribution', distribution, '--user', 'limns3', '--',
               'python3', linux_project+'/ns3_backend/launch.py', '/home/limns3/ns-3.45']
    check = subprocess.run([*command, '--self-check'], capture_output=True, text=True,
                           encoding='utf-8', errors='replace', timeout=60, check=True)
    runtime = json.loads(check.stdout)
    digest = hashlib.sha256((project/'ns3_backend/cpp/lim-wifi7.cc').read_bytes()).hexdigest()
    if (runtime.get('protocol') != 1 or runtime.get('ns3_version') != '3.45'
            or runtime.get('worker_sha256') != digest):
        raise RuntimeError('Built worker failed version/source verification; JSON unchanged')
    subprocess.run([sys.executable, str(project/'ns3_backend/smoke_check.py'),
                    '--command-json', json.dumps(command)], check=True)
    path = (project/'Experiment 1/simulation_parameters.json' if parameters_path is None
            else Path(parameters_path).resolve())
    old = path.read_text(encoding='utf-8')
    params = json.loads(old)
    params['radio_backend'] = 'ns3'
    params['ns3']['command'] = command
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(params, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
        if path.read_text(encoding='utf-8') != old:
            raise RuntimeError('The JSON changed during setup; refusing to overwrite your edits')
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print('Backend built, packet smoke check passed, and ns3.command configured.')
    print('Continue with the Experiment_1 parameter cell to reload the updated JSON.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--distribution', default='Ubuntu')
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--parameters', type=Path, help='Experiment JSON to configure')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    setup(args.distribution, args.jobs, args.parameters)
