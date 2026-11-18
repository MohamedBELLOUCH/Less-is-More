"""Notebook imports, cache paths, and old pickle names survive the src layout."""
import ast
import builtins
import importlib
import json
from pathlib import Path
import pickle
import symtable
import unittest
from unittest.mock import patch

from project_paths import PROJECT_ROOT, source_files, source_name


class RepositoryLayoutTests(unittest.TestCase):
    def test_notebooks_compile_and_have_no_undefined_global_names(self):
        notebooks = sorted(PROJECT_ROOT.glob('Experiment */*.ipynb'))
        self.assertEqual(len(notebooks), 10)
        allowed = set(dir(builtins)) | {'display', 'get_ipython', '__name__', '__file__'}
        for path in notebooks:
            with self.subTest(notebook=path.name):
                notebook = json.loads(path.read_text(encoding='utf-8'))
                code = '\n\n'.join(''.join(c['source']) for c in notebook['cells']
                                    if c['cell_type'] == 'code')
                compile(code, str(path), 'exec')
                table = symtable.symtable(code, str(path), 'exec')
                bound = {s.get_name() for s in table.get_symbols()
                         if s.is_assigned() or s.is_imported() or s.is_namespace()}
                missing, todo = set(), [table]
                while todo:
                    scope = todo.pop()
                    todo.extend(scope.get_children())
                    missing.update(s.get_name() for s in scope.get_symbols()
                                   if s.is_referenced() and s.is_global()
                                   and s.get_name() not in bound | allowed)
                self.assertEqual(missing, set())

    def test_imports_and_root_discovery_from_each_notebook_directory(self):
        for path in sorted(PROJECT_ROOT.glob('Experiment */*.ipynb')):
            notebook = json.loads(path.read_text(encoding='utf-8'))
            selected = []
            for cell in notebook['cells']:
                if cell['cell_type'] != 'code':
                    continue
                for node in ast.parse(''.join(cell['source'])).body:
                    if isinstance(node, (ast.Import, ast.ImportFrom)):
                        selected.append(node)
                    elif (isinstance(node, ast.Assign)
                          and any(isinstance(t, ast.Name) and t.id in ('PROJECT_ROOT', 'ROOT')
                                  for t in node.targets)
                          and 'Path.cwd()' in ast.unparse(node)):
                        selected.append(node)
            code = compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec')
            for cwd in (PROJECT_ROOT, path.parent):
                with self.subTest(notebook=path.name, cwd=cwd), patch.object(Path, 'cwd', return_value=cwd):
                    scope = {'__name__': '__notebook_import_check__'}
                    exec(code, scope)
                    self.assertEqual(scope.get('PROJECT_ROOT', scope.get('ROOT')), PROJECT_ROOT)

    def test_source_inventory_includes_shared_code_and_native_adapter(self):
        paths = source_files(PROJECT_ROOT, ('experiment_analysis', 'model_calibration', 'ns3_backend'))
        names = {source_name(path, PROJECT_ROOT) for path in paths}
        self.assertTrue({'simulation.py', 'experiment_analysis/single_class.py',
                         'model_calibration/prediction.py', 'ns3_backend/client.py'} <= names)
        self.assertFalse(any('Results' in path.parts or 'Scenario' in path.parts for path in paths))

    def test_legacy_pickle_class_names_resolve_without_demo_code(self):
        from DQA_architecture import DQA_Subcontroller
        from spatial_reuse_dqn.slot_environment import SRTrace
        self.assertIs(pickle.loads(b'cDQLMultiMDP\nDQL_MultiMDP_Agent\n.'), DQA_Subcontroller)
        self.assertIs(pickle.loads(b'cspatial_reuse_dqn.toy_environment\nSRToyScenario\n.'), SRTrace)
        for module in ('nodes', 'DQA_architecture', 'DQN_architecture', 'AQL_architecture'):
            self.assertTrue(Path(importlib.import_module(module).__file__).is_relative_to(PROJECT_ROOT/'src'))


if __name__ == '__main__':
    unittest.main()
