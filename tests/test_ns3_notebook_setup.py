"""Notebook setup contracts without WSL, installation, radio or training runs."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ns3_backend import notebook_setup


ROOT = Path(__file__).resolve().parents[1]


class NotebookSetupTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.project = Path(self.temporary.name)
        self.parameters = self.project / 'Experiment 1/simulation_parameters.json'
        self.parameters.parent.mkdir()
        self.config = {'radio_backend': 'ns3', 'ns3': {'command': []}, 'beta': 0.1}
        self.parameters.write_text(json.dumps(self.config), encoding='utf-8')

    def test_ready_runtime_reuses_build_without_installer(self):
        runtime = {'protocol': 1, 'version': '3.45'}
        with patch.object(notebook_setup, 'check_runtime', return_value=runtime) as check, \
                patch.object(notebook_setup, '_stream_setup') as install, \
                redirect_stdout(StringIO()) as output:
            result = notebook_setup.ensure_backend(self.project)
        self.assertEqual(result, {'status': 'ready', 'runtime': runtime})
        check.assert_called_once_with(self.config)
        install.assert_not_called()
        self.assertIn('Reusing the existing build', output.getvalue())
        self.assertFalse((self.project / 'tmp').exists())

    def test_python_backend_does_not_check_or_install_ns3(self):
        self.config['radio_backend'] = 'python'
        self.parameters.write_text(json.dumps(self.config), encoding='utf-8')
        with patch.object(notebook_setup, 'check_runtime') as check, \
                patch.object(notebook_setup, '_stream_setup') as install, \
                redirect_stdout(StringIO()):
            result = notebook_setup.ensure_backend(self.project)
        self.assertEqual(result, {'status': 'skipped', 'radio_backend': 'python'})
        check.assert_not_called()
        install.assert_not_called()

    def test_notebook_override_skips_ns3_without_changing_json(self):
        saved = self.parameters.read_bytes()
        with patch.object(notebook_setup, 'check_runtime') as check, \
                patch.object(notebook_setup, '_stream_setup') as install:
            result = notebook_setup.ensure_backend(self.project, radio_backend='python')
        self.assertEqual(result['status'], 'skipped')
        check.assert_not_called()
        install.assert_not_called()
        self.assertEqual(self.parameters.read_bytes(), saved)

    def test_evaluation_can_request_ns3_with_python_json_backend(self):
        self.config['radio_backend'] = 'python'
        self.parameters.write_text(json.dumps(self.config), encoding='utf-8')
        saved = self.parameters.read_bytes()
        with patch.object(notebook_setup, 'check_runtime', return_value={'protocol': 1}) as check, \
                patch.object(notebook_setup, '_stream_setup') as install:
            result = notebook_setup.ensure_backend(self.project, radio_backend='ns3')
        self.assertEqual(result['status'], 'ready')
        self.assertEqual(check.call_args.args[0]['radio_backend'], 'ns3')
        install.assert_not_called()
        self.assertEqual(self.parameters.read_bytes(), saved)

    def test_invalid_scientific_configuration_does_not_trigger_build(self):
        original = ValueError('Unsupported CCA or reward configuration')
        with patch.object(notebook_setup, 'check_runtime', side_effect=original), \
                patch.object(notebook_setup, '_stream_setup') as install:
            with self.assertRaises(ValueError) as caught:
                notebook_setup.ensure_backend(self.project)
        self.assertIs(caught.exception, original)
        install.assert_not_called()

    def test_success_reloads_installer_updated_json_before_verification(self):
        updated = json.loads(json.dumps(self.config))
        updated['ns3']['command'] = ['wsl', '--', '/home/user/ns-3/worker']
        runtime = {'protocol': 1, 'version': '3.45'}

        def install(command, project, log_path):
            self.assertEqual(project, self.project.resolve())
            self.assertEqual(command[:2], [sys.executable, '-u'])
            self.assertEqual(command[3:], ['--distribution', 'Ubuntu-test', '--jobs', '3'])
            self.assertEqual(log_path.parent, self.project / 'tmp/ns3-setup')
            self.parameters.write_text(json.dumps(updated), encoding='utf-8')

        with patch.object(notebook_setup.sys, 'platform', 'win32'), \
                patch.object(notebook_setup, 'check_runtime',
                             side_effect=[RuntimeError('Build missing'), runtime]) as check, \
                patch.object(notebook_setup, '_stream_setup', side_effect=install) as setup, \
                redirect_stdout(StringIO()):
            result = notebook_setup.ensure_backend(self.project, distribution='Ubuntu-test', jobs=3)
        self.assertEqual(result['status'], 'built')
        self.assertEqual(result['runtime'], runtime)
        self.assertEqual(check.call_args_list[0].args, (self.config,))
        self.assertEqual(check.call_args_list[1].args, (updated,))
        setup.assert_called_once()

    def test_forced_rebuild_even_when_runtime_is_valid(self):
        runtime = {'protocol': 1}
        with patch.object(notebook_setup.sys, 'platform', 'win32'), \
                patch.object(notebook_setup, 'check_runtime', return_value=runtime) as check, \
                patch.object(notebook_setup, '_stream_setup') as setup, \
                redirect_stdout(StringIO()):
            result = notebook_setup.ensure_backend(self.project, rebuild=True)
        self.assertEqual(result['status'], 'built')
        self.assertEqual(check.call_count, 2)
        setup.assert_called_once()

    def test_custom_experiment_json_is_forwarded_and_reloaded(self):
        original=self.parameters.read_bytes()
        experiment2=self.project/'Experiment 2/simulation_parameters.json'
        experiment2.parent.mkdir()
        experiment2.write_text(json.dumps(self.config),encoding='utf-8')
        updated={**self.config,'ns3':{'command':['worker-for-experiment-2']}}
        def install(command,project,log_path):
            self.assertEqual(command[-2:],['--parameters',str(experiment2.resolve())])
            experiment2.write_text(json.dumps(updated),encoding='utf-8')
        with patch.object(notebook_setup.sys,'platform','win32'), \
             patch.object(notebook_setup,'check_runtime',side_effect=[RuntimeError('missing'),{'protocol':1}]) as check, \
             patch.object(notebook_setup,'_stream_setup',side_effect=install), redirect_stdout(StringIO()):
            result=notebook_setup.ensure_backend(self.project,parameters_path=experiment2)
        self.assertEqual(result['status'],'built')
        self.assertEqual(check.call_args.args[0],updated)
        self.assertEqual(self.parameters.read_bytes(),original)

    def test_stream_combines_stdout_and_stderr_in_output_and_log(self):
        log = self.project / 'setup.log'
        command = [sys.executable, '-u', '-c',
                   "import sys; print('compiler stdout', flush=True); "
                   "print('compiler stderr', file=sys.stderr, flush=True)"]
        with redirect_stdout(StringIO()) as output:
            notebook_setup._stream_setup(command, self.project, log)
        saved = log.read_text(encoding='utf-8')
        for message in ('compiler stdout', 'compiler stderr'):
            self.assertIn(message, output.getvalue())
            self.assertIn(message, saved)
        self.assertTrue(saved.startswith('Command: '))

    def test_failed_setup_reports_actual_error_and_preserves_configuration(self):
        # This harmless helper replaces the installer, and exercises its real streaming path.
        if sys.platform != 'win32':
            self.skipTest('Windows notebook orchestration requires the Windows host')
        helper = self.project / 'ns3_backend/setup_windows.py'
        helper.parent.mkdir()
        helper.write_text("import sys\nprint('Compiler failed: missing header', file=sys.stderr, "
                          "flush=True)\nsys.exit(7)\n", encoding='utf-8')
        original_bytes = self.parameters.read_bytes()
        with patch.object(notebook_setup, 'check_runtime',
                          side_effect=RuntimeError('Worker unavailable')) as check, \
                redirect_stdout(StringIO()) as output:
            with self.assertRaises(RuntimeError) as caught:
                notebook_setup.ensure_backend(self.project)
        message = str(caught.exception)
        self.assertIn('exit 7', message)
        self.assertIn('Compiler failed: missing header', message)
        self.assertIn('Full log:', message)
        self.assertIn('Compiler failed: missing header', output.getvalue())
        self.assertEqual(self.parameters.read_bytes(), original_bytes)
        check.assert_called_once()
        logs = list((self.project / 'tmp/ns3-setup').glob('notebook-*.log'))
        self.assertEqual(len(logs), 1)
        self.assertIn('Compiler failed: missing header', logs[0].read_text(encoding='utf-8'))

    def test_invalid_setup_options_fail_before_runtime_check(self):
        for options in ({'jobs': 0}, {'jobs': True}, {'jobs': 1.5}, {'distribution': ''}):
            with self.subTest(options=options), \
                    patch.object(notebook_setup, 'check_runtime') as check:
                with self.assertRaises(ValueError):
                    notebook_setup.ensure_backend(self.project, **options)
                check.assert_not_called()

    def test_notebook_setup_precedes_parameter_loading_and_cells_compile(self):
        notebook_path = ROOT / 'Experiment 1/Experiment_1.ipynb'
        notebook = json.loads(notebook_path.read_text(encoding='utf-8'))
        code = [(index, ''.join(cell.get('source', [])))
                for index, cell in enumerate(notebook['cells']) if cell['cell_type'] == 'code']
        setup = [(i, source) for i, source in code if '_ns3_notebook.ensure_backend(' in source]
        parameters = [(i, source) for i, source in code if 'def load_experiment_parameters(' in source]
        self.assertEqual(len(setup), 1)
        self.assertEqual(len(parameters), 1)
        self.assertIn('TRAINING_BACKEND = "python"', code[0][1])
        self.assertIn('EVALUATION_BACKEND = "ns3"', code[0][1])
        self.assertLess(code[0][0], setup[0][0])
        self.assertLess(setup[0][0], parameters[0][0])
        self.assertTrue(any(i < setup[0][0] and 'PROJECT_ROOT =' in source for i, source in code))
        self.assertIn('importlib.reload(_ns3_client)', setup[0][1])
        self.assertIn('importlib.reload(_ns3_notebook)', setup[0][1])
        for index, source in code:
            with self.subTest(cell=index):
                compile(source, f'{notebook_path.name}:cell-{index}', 'exec')


if __name__ == '__main__':
    unittest.main()
