"""Registry persistence and notebook exports; no calibration or experiments."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from model_calibration import results_registry as registry

ROOT = Path(__file__).resolve().parents[1]


def sweep():
    matrices = {(5, 1): np.full((4, 4), 1.), (5, 9): np.full((4, 4), 9.),
                (9, 13): np.full((4, 4), 13.)}
    records = {pair: {'Depth': pair[0], 'Breadth': pair[1], 'Status': 'evaluated',
                      'Combined RMSPE (%)': score}
               for pair, score in (((5, 1), 2.), ((5, 9), .672), ((9, 13), 1.))}
    return matrices, records


class ResultsRegistryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'calibration_results.json'

    def test_merge_preserves_other_classes_and_only_stores_numeric_matrices(self):
        matrices = {(np.int64(5), np.int64(3)): np.eye(4), (3, 3): np.full((4, 4), 3.),
                    (8, 3): np.full((4, 4), 8.), '38': np.full((4, 4), 38.)}
        for mdp_class, matrix in matrices.items():
            registry.save_matrix(mdp_class, matrix, self.path)
        values = json.loads(self.path.read_text(encoding='utf-8'))
        self.assertEqual(set(values), {'(5, 3)', '(3, 3)', '(8, 3)', '38'})
        self.assertEqual(values['(5, 3)'], np.eye(4).tolist())
        registry.save_matrix([5, 3], np.ones((4, 4)), self.path)
        values = registry.read_results(self.path)
        self.assertEqual(values['(5, 3)'], np.ones((4, 4)).tolist())
        self.assertEqual(values['38'], np.full((4, 4), 38.).tolist())
        self.assertEqual(len(values), 4)

    def test_selects_best_score_not_last_calibrated_matrix(self):
        matrices, records = sweep()
        result = registry.save_best_matrix((5, 3), matrices, records, self.path)
        self.assertEqual((result['Depth'], result['Breadth']), (5, 9))
        self.assertEqual(result['Combined RMSPE (%)'], .672)
        self.assertEqual(registry.read_results(self.path)['(5, 3)'], matrices[5, 9].tolist())
        records[5, 1]['Combined RMSPE (%)'] = .672
        result = registry.save_best_matrix((5, 3), matrices, records, self.path)
        self.assertEqual(result['Breadth'], 1)  # Deterministic tie: fewer visits.

    def test_resolves_by_action_cardinality_and_preserves_exact_matches(self):
        available = {'(3, 3)': np.full((4, 4), 3.), '(5, 3)': np.full((4, 4), 5.),
                     '(6, 2)': np.full((4, 4), 6.), '38': np.eye(4)}
        resolved, sources = registry.resolve_matrices(available, [(4, 3), (8, 3), (3, 3)])
        self.assertEqual(sources, {'(4, 3)': '(6, 2)', '(8, 3)': '(5, 3)', '(3, 3)': '(3, 3)'})
        for key, donor in sources.items():
            np.testing.assert_array_equal(resolved[key], available[donor])
        # Absolute cardinality distance, not log distance or coordinate distance.
        _, sources = registry.resolve_matrices(
            {key: available[key] for key in ('(3, 3)', '(5, 3)')}, [(3, 5)],
        )
        self.assertEqual(sources['(3, 5)'], '(3, 3)')  # |125-27| < |125-243|
        resolved['(3, 3)'][0, 0] = -1
        self.assertEqual(available['(3, 3)'][0, 0], 3.)

    def test_fallbacks_never_become_donors_and_ties_are_deterministic(self):
        available = {'(2, 2)': np.eye(4), '(5, 3)': 2*np.eye(4)}
        _, sources = registry.resolve_matrices(available, [(6, 2), (7, 2)])
        self.assertEqual(sources, {'(6, 2)': '(2, 2)', '(7, 2)': '(5, 3)'})
        _, sources = registry.resolve_matrices(
            {'(2, 14)': np.eye(4), '(2, 2)': np.eye(4)}, [(2, 10)],
        )
        self.assertEqual(sources['(2, 10)'], '(2, 2)')  # 100 is midway between 4 and 196.
        _, sources = registry.resolve_matrices(
            {'(4, 2)': np.eye(4), '(2, 4)': np.eye(4)}, [(3, 3)],
        )
        self.assertEqual(sources['(3, 3)'], '(2, 4)')  # Both donors have 16 actions.

    def test_sr_uses_38_only_and_missing_donors_raise_without_crossing_frameworks(self):
        available = {'38': np.eye(4), '46': 2*np.eye(4), '(5, 3)': 3*np.eye(4)}
        resolved, sources = registry.resolve_matrices(available, ['38', '46', '151', '159'])
        self.assertEqual(sources, {'38': '38', '46': '46', '151': '38', '159': '38'})
        resolved['151'][0, 0] = -1
        self.assertEqual(resolved['38'][0, 0], 1.)
        self.assertEqual(resolved['159'][0, 0], 1.)
        self.assertEqual(available['38'][0, 0], 1.)
        with self.assertRaisesRegex(ValueError, 'channel 38.*missing'):
            registry.resolve_matrices({'46': np.eye(4), '(5, 3)': np.eye(4)}, ['151'])
        with self.assertRaisesRegex(ValueError, 'no calibrated RAPSOVA matrix'):
            registry.resolve_matrices({'38': np.eye(4)}, [(5, 3)])

    def test_incomplete_failed_or_undefined_sweep_cannot_overwrite_saved_xi(self):
        registry.save_matrix((5, 3), np.eye(4), self.path)
        original = self.path.read_bytes()
        matrices, records = sweep()
        records[9, 13]['Status'] = 'pending calibration'
        with self.assertRaisesRegex(ValueError, 'Finish'):
            registry.save_best_matrix((5, 3), matrices, records, self.path)
        self.assertEqual(self.path.read_bytes(), original)
        for row in records.values():
            row.update(Status='prediction failed', **{'Combined RMSPE (%)': 0.})
        records[5, 1].update(Status='evaluated', **{'Combined RMSPE (%)': np.nan})
        self.assertIsNone(registry.save_best_matrix((5, 3), matrices, records, self.path))
        self.assertEqual(self.path.read_bytes(), original)

    def test_invalid_inputs_and_corrupt_file_are_not_overwritten(self):
        registry.save_matrix(38, np.eye(4), self.path)
        original = self.path.read_bytes()
        for matrix in (np.zeros((3, 4)), np.full((4, 4), np.nan), np.full((4, 4), np.inf),
                       np.ones((4, 4), dtype=bool)):
            with self.assertRaises(ValueError):
                registry.save_matrix((5, 3), matrix, self.path)
            self.assertEqual(self.path.read_bytes(), original)
        self.path.write_text('{interrupted', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'preserved'):
            registry.save_matrix((5, 3), np.eye(4), self.path)
        self.assertEqual(self.path.read_text(encoding='utf-8'), '{interrupted')

    def test_failed_atomic_replace_preserves_previous_file(self):
        registry.save_matrix(38, np.eye(4), self.path)
        original = self.path.read_bytes()
        with patch.object(registry.os, 'replace', side_effect=OSError('simulated write failure')):
            with self.assertRaises(OSError):
                registry.save_matrix((5, 3), np.eye(4), self.path)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(list(self.path.parent.glob('*.tmp')), [])

    def test_each_notebook_export_and_export_only_cell_use_existing_results(self):
        notebook = json.loads((ROOT/'Experiment 5/calibration_diagnostics.ipynb').read_text(encoding='utf-8'))
        cells = {c['id']: ''.join(c['source']) for c in notebook['cells']}
        matrices, records = sweep()
        scope = dict(CALIBRATION_DIR=self.path.parent, CALIBRATION_RESULTS_PATH=self.path,
                     pd=pd, display=lambda *args: None, investigation_class=(5, 3),
                     Xi_by_depth_breadth=matrices, investigation_records=records,
                     mdp_33_grid={'Xi': matrices, 'records': records},
                     mdp_83_grid={'Xi': matrices, 'records': records},
                     sr38_grid={'Xi': matrices, 'records': records},
                     mdp_33_controls={'MDP_class': (3, 3)}, mdp_83_controls={'MDP_class': (8, 3)},
                     sr38_controls={'channel': '38'})
        names = ('investigation-save-best', 'heatmap-33-save-best',
                 'heatmap-83-save-best', 'heatmap-sr38-save-best')
        for name in names:
            exec(compile(cells[name], name, 'exec'), scope)
        self.assertEqual(set(registry.read_results(self.path)), {'(5, 3)', '(3, 3)', '(8, 3)', '38'})
        # Export-only works on a fresh path without running any training cells.
        self.path.unlink()
        with redirect_stdout(io.StringIO()):
            exec(compile(cells['registry-export-existing'], 'export-only', 'exec'), scope)
        values = registry.read_results(self.path)
        self.assertEqual(len(values), 4)
        self.assertTrue(all(value == matrices[5, 9].tolist() for value in values.values()))
        self.assertEqual(len(scope['saved_entries']), 4)


if __name__ == '__main__':
    unittest.main()
