"""Synthetic schedule and notebook checks; no WLAN generation or training."""

from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
import io
import json
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiment_analysis import single_class
from experiment_analysis.horizon_selection import (
    count_triggering_events, load_horizon_settings, median_horizons,
)
from spatial_reuse_dqn.scheduling import SR_SCHEDULE_VERSION


ROOT = Path(__file__).resolve().parents[1]


def fixture(params):
    def agent(pair, upload):
        return SimpleNamespace(MDP_class=pair, upload_instant=upload)
    end = params['simulation_time_horizon']
    period = params['sr_time_step'] * params['sr_upload_frequency']
    rounds = [i * period for i in range(1, int(end / period) + 1)]
    decisions = {time: [] for time in [0., end, *rounds]}
    decisions.update({1.: ['a', 'b', 'c', 'missing'], 2.: ['a', 'd'], 3.: []})
    return {
        'simulation_params': deepcopy(params),
        'decision_times_dict': decisions,
        'subcontrollers_agents': {
            'a': agent((3, 3), 1.), 'b': agent((3, 3), 1.),
            'c': agent((5, 3), 1.), 'd': agent((3, 3), 2.),
            # Neither an unscheduled upload nor a single-STA fallback counts.
            'unscheduled': agent((8, 3), 3.), 'single': agent((1, 3), 0.),
        },
        'sr_schedule_version': SR_SCHEDULE_VERSION,
        'sr_aggregation_round_times': rounds,
        'sr_decision_times_dict': {0.: ()},
        'sr_ap_slot_observation_counts': dict.fromkeys(params['channel_freqs'], 9999),
        'mdp_observation_counts': {(8, 3): 9999},
        'stopping_reason': 'duration_reached', 'stopping_time': end,
        'generated_duration': end,
    }


class HorizonSelectionTests(unittest.TestCase):
    def setUp(self):
        self.params, self.seeds = load_horizon_settings(ROOT / 'Experiment 6/simulation_parameters.json')

    def test_counts_match_existing_class_upload_semantics(self):
        scenario = fixture(self.params)
        scenario['decision_times_dict'][0.].append('single')
        actual = count_triggering_events(scenario)
        self.assertEqual(len(actual), 18)
        self.assertEqual(actual[(3, 3)], 2)  # Two controllers at t=1 share one event.
        self.assertEqual(actual[(5, 3)], 1)
        self.assertEqual(actual[(8, 3)], 0)  # Not the visit/observation count.
        self.assertNotIn((1, 3), actual)
        for pair in (key for key in actual if isinstance(key, tuple)):
            self.assertEqual(actual[pair], len(single_class.class_upload_times(scenario, pair)))
        for channel in self.params['channel_freqs']:
            self.assertEqual(actual[channel], 10)  # Includes empty rounds and the endpoint.

    def test_sr_uses_rounds_present_in_schedule_and_requires_current_version(self):
        scenario = fixture(self.params)
        del scenario['decision_times_dict'][100.]
        self.assertEqual(count_triggering_events(scenario)['38'], 9)
        scenario['sr_aggregation_round_times'].append(10.)
        self.assertEqual(count_triggering_events(scenario)['38'], 9)
        scenario.pop('sr_schedule_version')
        with self.assertRaisesRegex(ValueError, 'Regenerate'):
            count_triggering_events(scenario)
        params = dict(self.params, simulation_time_horizon=9.)
        self.assertEqual(count_triggering_events(fixture(params))['38'], 0)

    def test_medians_include_zero_counts_and_preserve_fractional_values(self):
        counts = {
            42: {(5, 3): 0, (8, 3): 0, '38': 10},
            43: {(5, 3): 3, (8, 3): 0, '38': 10},
        }
        self.assertEqual(median_horizons(counts), {(5, 3): 1.5, (8, 3): 0., '38': 10.})
        counts[44] = {(5, 3): 10, (8, 3): 0, '38': 10}
        self.assertEqual(median_horizons(counts)[(5, 3)], 3)
        counts[44].pop((8, 3))
        with self.assertRaisesRegex(ValueError, 'same classes'):
            median_horizons(counts)
        with self.assertRaises(ValueError):
            median_horizons({})

    def test_seed_validation_and_live_json_edits(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'parameters.json'
            config = dict(self.params, experiment={'scenario_seeds': [1, 2]})
            path.write_text(json.dumps(config), encoding='utf-8')
            self.assertEqual(load_horizon_settings(path)[1], (1, 2))
            config['alpha_4'] = 3.
            path.write_text(json.dumps(config), encoding='utf-8')
            self.assertEqual(load_horizon_settings(path)[0]['alpha_4'], 3.)
            for seeds in ([], [1, 1], [True], [-1], [2**32], [1.5]):
                config['experiment']['scenario_seeds'] = seeds
                path.write_text(json.dumps(config), encoding='utf-8')
                with self.subTest(seeds=seeds), self.assertRaisesRegex(ValueError, 'distinct integers'):
                    load_horizon_settings(path)

    def test_notebook_records_complete_scenarios_reuses_cache_and_saves_summary(self):
        notebook = json.loads((ROOT / 'Experiment 6/Model_based_heuristic.ipynb').read_text(encoding='utf-8'))
        cells = {cell['id']: ''.join(cell['source']) for cell in notebook['cells']}
        self.assertIn('## scenario generation and horizon selection', cells['introduction'])
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), cell['id'], 'exec')
                self.assertIsNone(cell['execution_count'])
                self.assertEqual(cell['outputs'], [])
        scope = {}
        exec(compile(cells['setup'], 'setup', 'exec'), scope)
        scope['display'] = lambda *args: None

        def run(name):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                exec(compile(cells[name], name, 'exec'), scope)

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            parameters_path = folder / 'simulation_parameters.json'
            config = dict(self.params, experiment={'scenario_seeds': [42, 43]})
            parameters_path.write_text(json.dumps(config), encoding='utf-8')
            scope.update(EXPERIMENT_DIR=folder, PARAMETERS_PATH=parameters_path,
                         SCENARIO_DIR=folder / 'Scenario', SUMMARY_PATH=folder / 'horizon_results.json')

            # Exercise the real pickle cache with a mocked generator, never a WLAN run.
            def generate(params, *, save):
                self.assertFalse(save)
                return fixture(params)
            with patch.object(single_class, 'generate_and_save_scenario', side_effect=generate) as generator:
                run('settings')
                run('generate')
                self.assertEqual(generator.call_count, 2)
                original_paths = dict(scope['scenario_paths'])
                for seed, path in original_paths.items():
                    self.assertEqual(path.parent, folder / 'Scenario' / f'seed_{seed}')
                    self.assertRegex(path.name, r'^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_\d+\.pkl$')
                    with path.open('rb') as stream:
                        saved = pickle.load(stream)
                    self.assertIn('subcontrollers_agents', saved)
                    self.assertEqual(saved['experiment_seed'], seed)
                    self.assertEqual(saved['simulation_params'], self.params)
                run('medians')
                run('save-summary')
                summary = json.loads(scope['SUMMARY_PATH'].read_text(encoding='utf-8'))
                self.assertEqual(summary['horizon_medians']['(3, 3)'], 2)
                self.assertEqual(summary['horizon_medians']['38'], 10)
                self.assertEqual(len(summary['horizon_medians']), 18)
                for seed, path in original_paths.items():
                    self.assertEqual(folder / summary['scenario_paths'][str(seed)], path)
                run('generate')
                self.assertEqual(generator.call_count, 2)
                self.assertEqual(original_paths, scope['scenario_paths'])

                config['alpha_4'] = 3.
                parameters_path.write_text(json.dumps(config), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'JSON changed'):
                    run('medians')
                # No settings-cell rerun: generation must use the freshly edited JSON.
                run('generate')
                self.assertEqual(generator.call_count, 4)
                self.assertEqual(scope['simulation_params']['alpha_4'], 3.)
                self.assertTrue(all(scope['scenario_paths'][seed] != path
                                    for seed, path in original_paths.items()))
                run('medians')
                run('save-summary')
                self.assertEqual(len(list((folder / 'Scenario').glob('*/*.pkl'))), 4)


if __name__ == '__main__':
    unittest.main()
