"""Run under Linux/WSL: python3 ns3_backend/build.py /path/to/ns-3.45.

Applies two narrowly scoped, idempotent hooks to the pinned ns-3 source tree.
The packet hook reports attempted payload receptions, including decoding failures.
The association hook restarts the existing MAC association procedure, not an
instantaneous/ideal BSSID overwrite. Does not run an experiment.
"""
import hashlib
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def replace_once(path, old, new):
    text = path.read_text(encoding='utf-8')
    if new in text:
        return
    if text.count(old) != 1:
        raise RuntimeError(f'Pinned ns-3.45 patch does not match {path}; no guessed patch applied')
    backup = path.with_suffix(path.suffix + '.lim-original')
    if not backup.exists():
        shutil.copy2(path, backup)
    path.write_text(text.replace(old, new), encoding='utf-8')


def patch_cli_for_python314(root):
    """Preserve ns-3.45 subcommand flags without zero-argument positionals.

    Python 3.14's argparse rejects positional ``store_true`` actions. The
    selected subparser already identifies these commands, so defaults give
    exactly the same flags without defining an invalid positional argument.
    Apply on all Python versions to keep the pinned build tree consistent.
    """
    launcher = Path(root) / 'ns3'
    replace_once(launcher, '''    parser_help.add_argument(
        "help", help="Print a summary of available commands", action="store_true", default=False
    )''', '    parser_help.set_defaults(help=True)')
    for command in ('configure', 'clean', 'distclean', 'install', 'uninstall'):
        replace_once(
            launcher,
            f'    parser_{command}.add_argument("{command}", action="store_true", default=False)',
            f'    parser_{command}.set_defaults({command}=True)',
        )
    replace_once(launcher, '''    parser_shell.add_argument(
        "shell",
        help="Export necessary environment variables and open a shell",
        action="store_true",
        default=False,
    )''', '    parser_shell.set_defaults(shell=True)')


def build(root, jobs=2):
    root = Path(root).resolve()
    version = (root / 'VERSION').read_text(encoding='utf-8').strip()
    if version not in ('3.45', 'ns-3.45'):
        raise RuntimeError(f'Requires ns-3.45, found {version}')
    patch_cli_for_python314(root)
    model = root / 'src/wifi/model'
    old = 'class WifiPhy : public Object\n{\n  public:'
    replace_once(model / 'wifi-phy.h', old, old +
                 '\n    TracedCallback<Ptr<const Packet>, double, double> m_rapsovaRxTrace;')
    old = '    signalNoise.noise = WToDbm(event->GetRxPower(channelWidthAndBand.second) / snrPer.snr);'
    replace_once(model / 'phy-entity.cc', old, old +
                 '\n    m_wifiPhy->m_rapsovaRxTrace(mpdu->GetProtocolDataUnit(), signalNoise.signal, signalNoise.noise);')
    old = 'class StaWifiMac : public WifiMac\n{\n  public:'
    replace_once(model / 'sta-wifi-mac.h', old, old + '\n    void RapsovaReassociate(Ssid ssid);')
    old = 'void\nStaWifiMac::NotifyChannelSwitching(uint8_t linkId)'
    new = '''void
StaWifiMac::RapsovaReassociate(Ssid ssid)
{
    SetSsid(ssid);
    m_assocRequestEvent.Cancel();
    m_beaconWatchdog.Cancel();
    if (IsAssociated()) { Disassociated(); }
    else { StartScanning(); }
}

''' + old
    replace_once(model / 'sta-wifi-mac.cc', old, new)
    source = Path(__file__).resolve().parent / 'cpp/lim-wifi7.cc'
    # A dedicated scratch directory keeps the generated header beside its source.
    folder = root / 'scratch/lim-wifi7'
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, folder / source.name)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    (folder / 'lim-build-id.h').write_text(f'#define LIM_WORKER_SHA256 "{digest}"\n')
    (folder / 'CMakeLists.txt').write_text('''build_exec(
  EXECNAME lim-wifi7
  SOURCE_FILES lim-wifi7.cc
  LIBRARIES_TO_LINK ${libcore} ${libnetwork} ${libmobility} ${libpropagation} ${libspectrum} ${libwifi}
  EXECUTABLE_DIRECTORY_PATH ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/scratch/lim-wifi7
)
''')
    subprocess.run([sys.executable, 'ns3', 'configure', '--build-profile=optimized',
                    '--enable-modules=core;network;mobility;propagation;spectrum;wifi',
                    '--disable-examples', '--disable-tests'], cwd=root, check=True)
    subprocess.run([sys.executable, 'ns3', 'build', 'lim-wifi7', '-j', str(jobs)], cwd=root, check=True)
    candidates = [p for p in (root/'build/scratch/lim-wifi7').glob('*lim-wifi7*')
                  if p.is_file() and os.access(p, os.X_OK)]
    if len(candidates) != 1:
        raise RuntimeError(f'Expected one worker executable; found {candidates}')
    manifest = {'executable': str(candidates[0].resolve()), 'library_directory': str(root/'build/lib')}
    (root/'lim-worker.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    subprocess.run([sys.executable, str(source.parent.parent/'launch.py'), str(root), '--self-check'], check=True)
    print('Build completed:', candidates[0])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root')
    parser.add_argument('--jobs', type=int, default=2)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    build(args.root, args.jobs)
