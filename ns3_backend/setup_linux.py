"""WSL provisioning helper, invoked by setup_windows.py as Linux root; stdlib only."""
import argparse
import os
from pathlib import Path
import pwd
import subprocess


def setup(project, jobs):
    if os.geteuid() != 0:
        raise RuntimeError('Run this provisioning helper via WSL --user root')
    project = Path(project).resolve()
    # ns-3's build CLI deliberately rejects root. Use a dedicated build account.
    account = 'limns3'
    try:
        entry = pwd.getpwnam(account)
    except KeyError:
        subprocess.run(['useradd', '--create-home', '--shell', '/bin/bash', account], check=True)
        entry = pwd.getpwnam(account)
    if entry.pw_uid == 0 or entry.pw_dir != '/home/limns3':
        raise RuntimeError('Existing limns3 account has unexpected settings; no account was changed')
    root = Path(entry.pw_dir)/'ns-3.45'
    environment = dict(os.environ, DEBIAN_FRONTEND='noninteractive')
    subprocess.run(['apt-get', 'update'], env=environment, check=True)
    subprocess.run(['apt-get', 'install', '-y', 'build-essential', 'cmake', 'ninja-build',
                    'python3', 'git', 'pkg-config', 'ca-certificates'], env=environment, check=True)
    prefix = ['runuser', '-u', account, '--']
    if not root.exists():
        subprocess.run([*prefix, 'git', 'clone', '--branch', 'ns-3.45', '--depth', '1',
                        'https://github.com/nsnam/ns-3-dev-git.git', str(root)], check=True)
    else:
        if root.stat().st_uid != entry.pw_uid or not (root/'VERSION').is_file():
            raise RuntimeError('Existing ns-3 source directory has unexpected ownership/content')
        # Never reset or overwrite another checkout to make a build succeed.
        head = subprocess.check_output([*prefix, 'git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
        tag = subprocess.check_output([*prefix, 'git', '-C', str(root), 'rev-parse', 'ns-3.45^{commit}'], text=True).strip()
        if head != tag:
            raise RuntimeError('Existing source is not the ns-3.45 tag; no checkout was reset')
    subprocess.run([*prefix, 'python3', str(project/'ns3_backend/build.py'), str(root),
                    '--jobs', str(jobs)], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project')
    parser.add_argument('--jobs', type=int, default=2)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    setup(args.project, args.jobs)
