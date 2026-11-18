"""Zero participation across sampling, real training, inference, and Xi figures."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from experiment_pipeline import Simulate, Evaluate, Predict
from experiment_analysis import coexistence, multiclass, sequence_experiment as seq
from experiment_analysis import calibration_error as paper
from experiment_analysis.multiclass_scenario import sample_sr_clients
from experiment_analysis.multiclass_evaluation import FrozenChannels
from model_calibration.objective import SurrogateObjective
from spatial_reuse_dqn.participation import validate_ap_prop, sr_overhead_scale
from test_coexistence_sampling import sampled_scenario, controller
from test_coexistence_tail import FakeSession
from test_objective_spaces_notebook import tiny_scenario
from test_sr_calibration_diagnostic import fixture as sr_fixture
from test_calibration_error_paper import figure_fixture

ROOT = Path(__file__).resolve().parents[1]
OPTIONS = {'history_length': 3, 'episode_length': 1, 'device': 'cuda',
           'agent_config': {'architecture': 'DQA', 'hidden_sizes': (4,),
                            'batch_size': 2, 'replay_capacity': 4}}


def zero_multiclass():
    source = tiny_scenario()
    source['simulation_params']['sr_ap_prop'] = 0.
    return sample_sr_clients(source, 0., 42, -81.)


class ZeroParticipationTests(unittest.TestCase):
    def test_loaders_accept_zero_and_preserve_positive_scaling(self):
        self.assertEqual(validate_ap_prop(0), 0.)
        self.assertEqual([sr_overhead_scale(p) for p in (0., .5, 1.)], [0., 2., 1.])
        for experiment, module in ((2, coexistence), (3, multiclass), (4, seq)):
            params = module.load_parameters(ROOT/f'Experiment {experiment}/simulation_parameters.json', ap_prop=0)[0]
            self.assertEqual(params['sr_ap_prop'], 0.)
        setup = paper.load_setup(ROOT/'Experiment 5/paper_parameters.json', ap_prop=0)
        self.assertEqual(setup['parameters']['sr_ap_prop'], 0.)

    def test_zero_sample_has_no_learners_and_fixed_training_cca(self):
        scenario = sampled_scenario(prop=0.)
        self.assertEqual(scenario['sr_agents'], {})
        self.assertEqual(scenario['sr_participation']['selected_ap_ids'], ())
        self.assertTrue(all(not ids for ids in scenario['sr_decision_times_dict'].values()))
        with patch('spatial_reuse_dqn.network_controller.InstantDQNAgent', side_effect=AssertionError('No SR model')):
            sr = controller(scenario)
        self.assertFalse(sr.enabled)
        self.assertEqual(sr.snapshot(), {})
        self.assertEqual(sr.agents, {})
        stas, aps = [], scenario['APs']
        sr.environment = SimpleNamespace(step=Mock(return_value={
            'time': 0., 'device_rates_mbps': {}, 'link_interference_mw': {}}))
        sr.configure_thresholds(stas, aps)
        sr.after_event(0., stas, aps)
        sr.before_event(.01, stas, aps)
        self.assertTrue(all(ap.CCA_threshold == -81. for ap in aps))
        self.assertEqual(sr.environment.step.call_args.kwargs['initial_cca_dbm'], -81.)
        self.assertEqual(sr.paper_metrics(.01)['total_overhead_bytes'], 0)
        self.assertEqual(sr.federation_events, [])

    def test_real_multiclass_and_sequence_training_keep_rapsova_and_zero_sr(self):
        scenario = zero_multiclass()
        design = seq.build_sequence_design(scenario, n_points=1)
        channels = scenario['simulation_params']['channel_freqs']
        self.assertTrue(all(design['event_counts'][ch] == 0 for ch in channels))
        batch = seq.prepare_sequence_training(scenario, scenario['simulation_params'], 42, design)
        values = seq.decode_sequence(design, 0)
        values = {f: {k: tuple(0. for _ in v) for k, v in mapping.items()} for f, mapping in values.items()}
        with TemporaryDirectory() as folder, patch(
                'spatial_reuse_dqn.network_controller.InstantDQNAgent', side_effect=AssertionError('No SR model')):
            actual = Simulate(batch, {f: {k: v[0] for k, v in m.items()} for f, m in values.items()},
                folder=folder, sr_options=OPTIONS, progress=False, protocol='multiclass')
            compact = Simulate(batch, values, folder=folder, sr_options=OPTIONS,
                               progress=False, protocol='multiclass_sequences')
        self.assertFalse(actual['sr_enabled'])
        self.assertIsNone(actual['training_devices']['sr'])
        self.assertEqual(actual['sr_global_models'], {})
        self.assertEqual(actual['sr_federation_events'], [])
        self.assertTrue(any(len(row['rewards']) for row in actual['history']))
        for result in (actual, compact):
            for metric in result['sr_class_metrics'].values():
                self.assertEqual(metric['total_overhead_bytes'], 0)
                self.assertEqual(metric['learning_performance'], 0)
                self.assertEqual(metric['events'], [])
            self.assertEqual(result['total_overhead_bytes'], result['rapsova_metrics']['total_overhead_bytes'])
        self.assertTrue(all(compact['applied_thresholds'][ch] == () for ch in channels))

    def test_frozen_tail_has_no_sr_inference_and_uses_minus_62(self):
        scenario = sampled_scenario(prop=0.)
        sr = controller(scenario)
        params = deepcopy(scenario['simulation_params'])
        params.update(radio_backend='ns3', fixed_cca_dbm=-62.)
        result = dict(training_end_time=.06, qdb=SimpleNamespace(approximate_rewards=False),
            simulation_parameters=scenario['simulation_params'], target_class=(2, 2),
            thresholds=(0., None), rapsova_enabled=False, sr_enabled=False,
            initial_cca_dbm=-81., sr_participation=scenario['sr_participation'],
            sr_global_models={}, sr_agent_config=sr.config, sr_cca_values=tuple(sr.actions.values))
        with patch('experiment_analysis.coexistence_evaluation.Session', FakeSession), patch(
                'experiment_analysis.multiclass_evaluation.FrozenPacketSR', side_effect=AssertionError('No SR policy')):
            measured = Evaluate(result, scenario, params, duration=.04, progress=False, protocol='coexistence_tail')
            frozen = FrozenChannels(result, params)
            session = SimpleNamespace(set_cca=Mock())
            frozen.step(0., [], scenario['APs'], None, session)
        self.assertEqual(measured['sr_inference_ap_ids'], ())
        self.assertEqual(measured['sr_inference_history'], [])
        self.assertEqual(measured['initial_cca_dbm'], -62.)
        self.assertEqual(frozen.history, [])
        self.assertEqual(set(session.set_cca.call_args.args[0].values()), {-62.})
        result.update(rapsova_metrics={'total_overhead_bytes': 123.},
                      sr_metrics={'total_overhead_bytes': 0.}, learning_performance=2.)
        self.assertEqual(coexistence.metric_row(result, measured)['Overhead (bytes)'], 123.)

    def test_direct_prediction_has_no_sr_callbacks_or_models(self):
        scenario = sr_fixture()
        scenario['simulation_params']['sr_ap_prop'] = 0.
        selected, uploaded = Mock(), Mock()
        with patch('model_calibration.sr_diagnostic.build_activity_trace', side_effect=AssertionError('No SR replay')):
            result = Predict(scenario, np.eye(4), [0., 0., 0.], protocol='sr', progress=False,
                return_details=True, threshold_callback=selected, upload_callback=uploaded)
        self.assertEqual(result['metrics'], (0., 0.))
        self.assertEqual(result['sr_federation_events'], [])
        selected.assert_not_called()
        uploaded.assert_not_called()
        scenario = zero_multiclass()
        params = paper.load_setup(ROOT/'Experiment 5/paper_parameters.json', ap_prop=0)
        predictor = SurrogateObjective(scenario, seq.build_sequence_design(scenario, n_points=1)['lengths'],
            paper.calibration_parameters(params, 'sr', 38, 10, 3))
        predictor._prepare()
        self.assertTrue(all(predictor.used_events[str(ch)] == 0 for ch in scenario['simulation_params']['channel_freqs']))
        self.assertEqual(predictor.traces, {})

    def test_zero_calibration_skips_sr_and_error_figures_show_undefined(self):
        args = list(figure_fixture())
        refs, predicted, fits, design, setup = args
        setup['parameters']['sr_ap_prop'] = 0.
        for result in refs.values():
            result['sr_class_metrics'][38].update(total_overhead_bytes=0., learning_performance=0.)
        for result in predicted.values():
            result[38]['metrics'] = (0., 0.)
        figure = paper.figure_data(*args)['figure_5_4']
        self.assertEqual(figure['overhead_scale'], 0.)
        self.assertTrue(np.isnan(figure['rmspe_percent']).all())
        setup['controls'].update(breadths=[10], depths=[3])
        with TemporaryDirectory() as folder, patch.object(paper.sr, 'run_calibration') as sr_run, patch.object(
                paper.rapsova, 'run_calibration', side_effect=RuntimeError('fixture skips RAPSOVA fitting')):
            calibrated = paper.calibrate_grid(setup, folder, progress=False)
        sr_run.assert_not_called()
        self.assertTrue(all(calibrated[10, 3][ch]['status'] == 'SR disabled'
                            for ch in setup['parameters']['channel_freqs']))


if __name__ == '__main__':
    unittest.main()
