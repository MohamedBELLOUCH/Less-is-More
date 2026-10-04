"""Offline setup safety checks: no installers, compilers or packet workers run."""
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ns3_backend import build, launch, setup_windows


class WindowsSetupTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.project = Path(self.directory.name) / 'Project with spaces'
        self.config = self.project / 'Experiment 1/simulation_parameters.json'
        self.config.parent.mkdir(parents=True)
        self.original = {'radio_backend': 'python', 'beta': 123, 'seed': 91,
                         'ns3': {'command': ['old-worker'], 'mcs': 4}}
        self.original_text = json.dumps(self.original, indent=2)
        self.config.write_text(self.original_text, encoding='utf-8')
        source = self.project / 'ns3_backend/cpp/lim-wifi7.cc'
        source.parent.mkdir(parents=True)
        source.write_bytes(b'fixture-worker-source')
        self.identity = {'protocol': 1, 'ns3_version': '3.45',
                         'worker_sha256': hashlib.sha256(source.read_bytes()).hexdigest()}
        self.linux_project = '/mnt/c/Project with spaces'
        self.failure = None
        self.calls = []
        self.file_patch = patch.object(setup_windows, '__file__',
                                      str(self.project / 'ns3_backend/setup_windows.py'))
        self.file_patch.start()
        self.addCleanup(self.file_patch.stop)

    def fake_output(self, args, **kwargs):
        if '--list' in args:
            return b'Ubuntu\n'
        self.assertIn('wslpath', args)
        return self.linux_project.encode()

    def fake_run(self, args, **kwargs):
        self.calls.append(list(args))
        self.assertNotIn('shell', kwargs)
        if '/bin/true' in args:
            return subprocess.CompletedProcess(args, 1 if self.failure == 'probe' else 0,
                                               stdout=b'', stderr=b'WSL not booted')
        if '--list' in args:
            return subprocess.CompletedProcess(args, 0, stdout=b'Ubuntu\n', stderr=b'')
        if any(str(arg).endswith('/setup_linux.py') for arg in args):
            if self.failure == 'build':
                raise subprocess.CalledProcessError(2, args)
            return subprocess.CompletedProcess(args, 0)
        if '--self-check' in args:
            identity = dict(self.identity)
            if self.failure == 'identity':
                identity['worker_sha256'] = 'stale-worker'
            return subprocess.CompletedProcess(args, 0, stdout=json.dumps(identity), stderr='')
        if '--command-json' in args:
            # Native verification must precede all experiment configuration writes.
            self.assertEqual(self.config.read_text(encoding='utf-8'), self.original_text)
            if self.failure == 'smoke':
                raise subprocess.CalledProcessError(1, args)
            return subprocess.CompletedProcess(args, 0)
        self.fail(f'Unexpected external command: {args}')

    def invoke(self):
        with patch.object(setup_windows.subprocess, 'run', side_effect=self.fake_run), \
             patch.object(setup_windows.subprocess, 'check_output', side_effect=self.fake_output), \
             patch('builtins.print'):
            setup_windows.setup('Ubuntu', jobs=2)

    def assert_unchanged(self):
        self.assertEqual(self.config.read_text(encoding='utf-8'), self.original_text)
        self.assertEqual(list(self.config.parent.glob('*.tmp')), [])

    def test_success_preserves_parameters_and_only_commits_after_smoke(self):
        self.invoke()
        updated = json.loads(self.config.read_text(encoding='utf-8'))
        command = updated['ns3'].pop('command')
        self.assertEqual(command,
                         ['wsl.exe', '--distribution', 'Ubuntu', '--user', 'limns3', '--',
                          'python3', self.linux_project + '/ns3_backend/launch.py',
                          '/home/limns3/ns-3.45'])
        expected = json.loads(self.original_text)
        expected['radio_backend'] = 'ns3'
        expected['ns3'].pop('command')
        self.assertEqual(updated, expected)
        smoke = next(command for command in self.calls if '--command-json' in command)
        self.assertEqual(json.loads(smoke[-1]), command)
        self.assertEqual(list(self.config.parent.glob('*.tmp')), [])

    def test_unbootable_existing_distribution_does_not_reinstall_or_change_json(self):
        self.failure = 'probe'
        with self.assertRaises(RuntimeError):
            self.invoke()
        self.assert_unchanged()
        self.assertFalse(any('--install' in args for args in self.calls))
        self.assertFalse(any('--self-check' in args for args in self.calls))

    def test_missing_distribution_is_installed_once_before_build(self):
        regular_run = self.fake_run
        installed = False

        def missing_distribution(args, **kwargs):
            nonlocal installed
            if '/bin/true' in args and not installed:
                self.calls.append(list(args))
                return subprocess.CompletedProcess(args, 1, stdout=b'', stderr=b'Not installed')
            if '--list' in args:
                self.calls.append(list(args))
                return subprocess.CompletedProcess(args, 0, stdout=b'', stderr=b'')
            if '--install' in args:
                self.calls.append(list(args))
                self.assertIn('--no-launch', args)
                installed = True
                return subprocess.CompletedProcess(args, 0)
            return regular_run(args, **kwargs)

        self.fake_run = missing_distribution
        self.invoke()
        self.assertEqual(sum('--install' in args for args in self.calls), 1)
        self.assertEqual(json.loads(self.config.read_text())['radio_backend'], 'ns3')

    def test_failed_build_does_not_configure_or_start_smoke(self):
        self.failure = 'build'
        with self.assertRaises(subprocess.CalledProcessError):
            self.invoke()
        self.assert_unchanged()
        self.assertFalse(any('--self-check' in args or '--command-json' in args
                             for args in self.calls))

    def test_wrong_worker_identity_does_not_configure_or_start_smoke(self):
        self.failure = 'identity'
        with self.assertRaisesRegex(RuntimeError, 'verification'):
            self.invoke()
        self.assert_unchanged()
        self.assertFalse(any('--command-json' in args for args in self.calls))

    def test_failed_packet_smoke_does_not_change_json(self):
        self.failure = 'smoke'
        with self.assertRaises(subprocess.CalledProcessError):
            self.invoke()
        self.assert_unchanged()

    def test_concurrent_json_edits_are_kept(self):
        actual_dump = json.dump
        edited_text = json.dumps({'beta': 456, 'edited_by_user': True})

        def edit_while_serializing(*args, **kwargs):
            actual_dump(*args, **kwargs)
            self.config.write_text(edited_text, encoding='utf-8')

        with patch.object(setup_windows.json, 'dump', side_effect=edit_while_serializing):
            with self.assertRaisesRegex(RuntimeError, 'changed during setup'):
                self.invoke()
        self.assertEqual(self.config.read_text(encoding='utf-8'), edited_text)
        self.assertEqual(list(self.config.parent.glob('*.tmp')), [])

    def test_failed_atomic_replace_preserves_previous_settings(self):
        with patch.object(setup_windows.os, 'replace', side_effect=PermissionError('busy')):
            with self.assertRaises(PermissionError):
                self.invoke()
        self.assert_unchanged()

    def test_failed_json_serialization_cleans_temporary_file(self):
        with patch.object(setup_windows.json, 'dump', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                self.invoke()
        self.assert_unchanged()

    def test_wsl_status_decodes_utf16_and_utf8(self):
        for encoding in ('utf-16-le', 'utf-8'):
            self.assertEqual(setup_windows.wsl_text('Ubuntu\r\n'.encode(encoding)), 'Ubuntu')


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name) / 'ns-3.45'
        self.root.mkdir()

    def make_manifest(self, executable):
        executable.parent.mkdir(parents=True, exist_ok=True)
        executable.write_bytes(b'not executed by these tests')
        (self.root / 'lim-worker.json').write_text(
            json.dumps({'executable': str(executable)}), encoding='utf-8')

    def test_launcher_preserves_literal_arguments_and_library_environment(self):
        worker = self.root / 'build/scratch/lim-wifi7/native worker'
        self.make_manifest(worker)
        with patch.dict(launch.os.environ, {'LD_LIBRARY_PATH': '/existing/lib', 'KEEP': 'yes'}, clear=True), \
             patch.object(launch.os, 'execve') as execute:
            launch.launch(self.root, ['--self-check', 'literal $() argument'])
        executable, arguments, environment = execute.call_args.args
        self.assertEqual(executable, str(worker.resolve()))
        self.assertEqual(arguments, [executable, '--self-check', 'literal $() argument'])
        self.assertEqual(environment['LD_LIBRARY_PATH'], str(self.root / 'build/lib') + ':/existing/lib')
        self.assertEqual(environment['KEEP'], 'yes')

    def test_launcher_rejects_manifest_pointing_outside_the_build(self):
        self.make_manifest(Path(self.directory.name) / 'outside-worker')
        with patch.object(launch.os, 'execve') as execute:
            with self.assertRaisesRegex(RuntimeError, 'inside'):
                launch.launch(self.root, [])
        execute.assert_not_called()


class BuildSetupTests(unittest.TestCase):
    def test_wrong_version_fails_before_compiler_or_source_mutation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'VERSION').write_text('3.44', encoding='utf-8')
            with patch.object(build.subprocess, 'run') as external:
                with self.assertRaisesRegex(RuntimeError, 'Requires ns-3.45'):
                    build.build(root)
            external.assert_not_called()
            self.assertEqual(sorted(path.name for path in root.iterdir()), ['VERSION'])

    def test_compile_failure_does_not_publish_worker_manifest(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'VERSION').write_text('3.45', encoding='utf-8')
            model = root / 'src/wifi/model'
            model.mkdir(parents=True)
            fixtures = {
                'wifi-phy.h': 'class WifiPhy : public Object\n{\n  public:',
                'sta-wifi-mac.h': 'class StaWifiMac : public WifiMac\n{\n  public:',
                'sta-wifi-mac.cc': 'void\nStaWifiMac::NotifyChannelSwitching(uint8_t linkId)',
                'phy-entity.cc': '    signalNoise.noise = WToDbm(event->GetRxPower(channelWidthAndBand.second) / snrPer.snr);',
            }
            for name, content in fixtures.items():
                (model / name).write_text(content, encoding='utf-8')
            responses = [subprocess.CompletedProcess([], 0), subprocess.CalledProcessError(1, ['ns3', 'build'])]
            with patch.object(build, 'patch_cli_for_python314') as patch_cli, \
                 patch.object(build.subprocess, 'run', side_effect=responses) as external:
                with self.assertRaises(subprocess.CalledProcessError):
                    build.build(root, jobs=2)
            patch_cli.assert_called_once_with(root)
            self.assertFalse((root / 'lim-worker.json').exists())
            configure = external.call_args_list[0].args[0]
            self.assertIn('--enable-modules=core;network;mobility;propagation;spectrum;wifi', configure)
            self.assertIn('--disable-tests', configure)
            self.assertEqual(external.call_args_list[1].args[0][-2:], ['-j', '2'])

    def test_python314_cli_patch_preserves_subcommand_flags_and_original_backup(self):
        # The affected declarations are copied from the pinned ns-3.45 launcher.
        # Exercise their argparse behavior, without invoking that launcher's main.
        original = '''import argparse

def make_parser():
    parser = argparse.ArgumentParser()
    sub_parser = parser.add_subparsers()
    parser_help = sub_parser.add_parser("help")
    parser_help.add_argument(
        "help", help="Print a summary of available commands", action="store_true", default=False
    )
    parser_configure = sub_parser.add_parser("configure")
    parser_configure.add_argument("configure", action="store_true", default=False)
    parser_configure.add_argument("--build-profile")
    parser_clean = sub_parser.add_parser("clean")
    parser_clean.add_argument("clean", action="store_true", default=False)
    parser_distclean = sub_parser.add_parser("distclean")
    parser_distclean.add_argument("distclean", action="store_true", default=False)
    parser_install = sub_parser.add_parser("install")
    parser_install.add_argument("install", action="store_true", default=False)
    parser_uninstall = sub_parser.add_parser("uninstall")
    parser_uninstall.add_argument("uninstall", action="store_true", default=False)
    parser_shell = sub_parser.add_parser("shell")
    parser_shell.add_argument(
        "shell",
        help="Export necessary environment variables and open a shell",
        action="store_true",
        default=False,
    )
    return parser
'''
        with TemporaryDirectory() as directory:
            root = Path(directory)
            launcher = root / 'ns3'
            launcher.write_text(original, encoding='utf-8')
            build.patch_cli_for_python314(root)
            patched = launcher.read_bytes()
            build.patch_cli_for_python314(root)
            self.assertEqual(launcher.read_bytes(), patched)
            self.assertEqual((root / 'ns3.lim-original').read_text(encoding='utf-8'), original)
            namespace = {}
            exec(compile(patched, str(launcher), 'exec'), namespace)
            parser = namespace['make_parser']()
            for command in ('help', 'configure', 'clean', 'distclean', 'install', 'uninstall', 'shell'):
                with self.subTest(command=command):
                    self.assertIs(getattr(parser.parse_args([command]), command), True)
            args = parser.parse_args(['configure', '--build-profile=optimized'])
            self.assertIs(args.configure, True)
            self.assertEqual(args.build_profile, 'optimized')

    def test_python314_cli_patch_rejects_unexpected_source(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            launcher = root / 'ns3'
            original = '# unexpected upstream argument parser\n'
            launcher.write_text(original, encoding='utf-8')
            with self.assertRaisesRegex(RuntimeError, 'Pinned ns-3.45 patch does not match'):
                build.patch_cli_for_python314(root)
            self.assertEqual(launcher.read_text(encoding='utf-8'), original)
            self.assertFalse((root / 'ns3.lim-original').exists())


if __name__ == '__main__':
    unittest.main()
