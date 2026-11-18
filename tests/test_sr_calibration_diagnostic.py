"""SR replay/gate parity with fixed tiny geometry and scripted slot rewards."""
from copy import deepcopy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from tqdm import tqdm

from model_calibration import sr, sr_diagnostic as d
from spatial_reuse_dqn.network_environment import NetworkSREnvironment
from test_sr_model_calibration import tiny_params, fixed_pairs

ROOT = Path(__file__).resolve().parents[1]


def fixture(*, activity=False, warmup=2):
    params = tiny_params()
    params['calibration'].update(beta_2=3)
    params['calibration']['agent_config'].update(batch_size=warmup, replay_capacity=max(32, warmup))
    with patch.object(sr, 'generate_cluster_pairs', side_effect=fixed_pairs):
        branch = sr._make_branch(params, '38', 0)
    scenario = dict(branch['controller'].scenario)
    env = branch['association_environment']
    scenario.update(STAs=env.stas, APs=env.aps, subcontrollers_agents={})
    if activity:
        # AP1 disappears within round 1, reactivates in round 2, and is off
        # exactly at the round-3 boundary. Replay warm-up survives reactivation.
        env.aps[1].activation_durations = [[0., .03], [.10, .24]]
        scenario['sr_decision_times_dict'] = {
            t: tuple(ap.ap_id for ap in env.aps if ap.is_active(t))
            for t in scenario['sr_decision_times_dict']}
    scenario['decision_times_dict'] = {**{t: [] for t in scenario['sr_decision_times_dict']}, .24: []}
    return d.through_horizon(scenario, '38', 2)[0]


def constant_reward(t, stas, aps, thresholds, **kwargs):
    """Four cumulative-reward units every 2 slots, for either transmitter type."""
    values = {('ap', a.ap_id): 2. for a in aps}
    values.update({('sta', s.sta_id): 2. for s in stas})
    return dict(time=t, device_rates_mbps=values, link_interference_mw={})


def constant_ou(xi, features, count, **kwargs):
    return {'paths': np.full((1, count), 4.)}


class SRDiagnosticTests(unittest.TestCase):
    def test_settings_apply_one_fixed_pair_to_both_modes(self):
        params = d.parameters(ROOT/'Experiment 5/sr_simulation_parameters.json')
        self.assertEqual(set(params['channel_freqs']), {'38'})
        self.assertEqual(params['calibration']['channels'], ['38'])
        self.assertEqual([params['alpha_1'], params['alpha_7']], params['calibration']['parameter_pairs'][0])
        self.assertEqual(params['sr_upload_frequency'], params['calibration']['Q'])
        self.assertEqual(params['training_device'], 'cpu')

    def test_horizon_and_exact_sequence_validation(self):
        scenario = fixture()
        prefix, cutoff = d.through_horizon(scenario, '38', 0)
        self.assertEqual(cutoff['triggering_events'], 1)
        self.assertEqual(cutoff['training_steps'], 8)
        self.assertEqual(prefix['sr_diagnostic_end'], .08)
        self.assertEqual(len(prefix['sr_decision_times_dict']), 8)
        with self.assertRaises(ValueError):
            d.through_horizon(scenario, '38', 3)
        for sequence in ([0, 0], [0, 0, np.inf], [True]*3):
            with self.subTest(sequence=sequence), self.assertRaises(ValueError):
                d.run_prediction(scenario, np.eye(4), sequence, progress=False)

    def test_replay_matches_true_gate_score_windows_and_metrics(self):
        for activity, warmup in ((False, 2), (True, 2), (True, 12)):
            with self.subTest(activity=activity, warmup=warmup):
                scenario = fixture(activity=activity, warmup=warmup)
                original = pickle.dumps(scenario)
                trace = d.build_trace(scenario, progress=False)
                self.assertTrue(trace['traffic'][trace['active']].all())
                # Positive equality rejects, zero allows all eligible, then
                # equal scores reject even after a prior accepted broadcast.
                sequence = [2., 0., 2.]
                with patch.object(NetworkSREnvironment, 'step', side_effect=constant_reward):
                    real = d.run_real(scenario, sequence, progress=False, return_details=True)
                with patch.object(d, 'simulate_rewards_from_xi', side_effect=constant_ou), \
                     patch.object(d, 'run_real', side_effect=AssertionError('Prediction cannot train')):
                    pred = d.run_prediction(scenario, np.eye(4), sequence, trace=trace,
                                            progress=False, return_details=True)
                self.assertEqual(real['metrics'], pred['metrics'])
                for actual, predicted in zip(real['sr_federation_events'], pred['sr_federation_events']):
                    for key in ('candidates', 'accepted', 'local_scores', 'previous_global_score', 'global_score'):
                        self.assertEqual(actual[key], predicted[key], key)
                self.assertEqual(real['training_steps'], 24)
                self.assertEqual(real['paper_metrics']['triggering_events'], 3)
                self.assertEqual(pickle.dumps(scenario), original)

    def test_history_features_follow_local_and_global_models(self):
        scenario = fixture()
        trace = d.build_trace(scenario, progress=False)
        seen = []
        def predict(xi, features, count, **kwargs):
            seen.append(list(features))
            ap_index = kwargs['seed'].entropy[2]
            return {'paths': np.full((1, count), 4. + ap_index * 2.)}
        with patch.object(d, 'simulate_rewards_from_xi', side_effect=predict):
            result = d.run_prediction(scenario, np.eye(4), [0, 100, 0], trace=trace,
                                      progress=False, return_details=True)
        self.assertEqual([x[:2] for x in seen[:2]], [[0., 0.], [0., 0.]])
        # All clients download averaged history after the first accepted round.
        self.assertEqual([x[:2] for x in seen[2:4]], [[6., 5.], [6., 5.]])
        # Rejected round retains each independently trained client's own mean.
        self.assertEqual([x[:2] for x in seen[4:]], [[6., 4.], [6., 6.]])
        self.assertEqual([e['accepted'] for e in result['sr_federation_events']], [(0,1), (), (0,1)])

    def test_idle_bss_zero_rewards_and_no_reward_measurements_in_trace(self):
        scenario = fixture()
        scenario['STAs'] = []
        with patch.object(NetworkSREnvironment, 'step', side_effect=AssertionError('Trace cannot measure rewards')):
            trace = d.build_trace(scenario, progress=False)
        self.assertFalse(trace['traffic'].any())
        with patch.object(d, 'simulate_rewards_from_xi', side_effect=constant_ou):
            result = d.run_prediction(scenario, np.eye(4), [0,0,0], trace=trace,
                                      progress=False, return_details=True)
        self.assertEqual(result['metrics'][1], 0.)
        self.assertEqual(result['paper_metrics']['uploaded_updates'], 6)
        self.assertTrue(all(np.all(row['cumulative_rewards'] == 0) for row in result['history']))

    def test_cache_copies_models_and_bar_finishes_at_horizon(self):
        scenario = fixture()
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()), \
             patch.object(NetworkSREnvironment, 'step', side_effect=constant_reward) as radio:
            for i in range(2):
                with tqdm(total=24, file=io.StringIO()) as bar:
                    result = d.run_real(scenario, [0,0,0], cache_directory=folder,
                                        progress_bar=bar, return_details=True)
                    self.assertEqual(bar.n, 24)
                    self.assertEqual(result['training_cache_hit'], bool(i))
                    if i:
                        self.assertIn('cached', bar.postfix)
                self.assertTrue(result['qdb'].QDB[('38',)][0][0])
            self.assertEqual(radio.call_count, 24)

    def test_empty_round_consumes_threshold_and_does_not_invent_learning(self):
        scenario = fixture()
        for ap in scenario['APs']:
            ap.activation_durations = [[.08, np.inf]]
        scenario['sr_decision_times_dict'] = {
            t: tuple(a.ap_id for a in scenario['APs'] if a.is_active(t))
            for t in scenario['sr_decision_times_dict']}
        trace = d.build_trace(scenario, progress=False)
        with patch.object(NetworkSREnvironment, 'step', side_effect=constant_reward):
            real = d.run_real(scenario, [0.,100.,0.], progress=False, return_details=True)
        with patch.object(d, 'simulate_rewards_from_xi', side_effect=constant_ou):
            pred = d.run_prediction(scenario, np.eye(4), [0.,100.,0.], trace=trace,
                                    progress=False, return_details=True)
        self.assertEqual(real['metrics'], pred['metrics'])
        self.assertEqual([e['accepted'] for e in pred['sr_federation_events']], [(),(),(0,1)])
        self.assertEqual(pred['paper_metrics']['events'][1]['learning_performance'],0.)

    def test_notebook_sr_section_wires_all_stages_without_running_experiment(self):
        notebook=json.loads((ROOT/'Experiment 5/calibration_diagnostics.ipynb').read_text(encoding='utf-8'))
        cells={c['id']:''.join(c['source']) for c in notebook['cells']}
        scope={}
        exec(cells['setup'],scope)
        scope['display']=lambda *args:None
        exec(cells['heatmap-sr38-controls'],scope)
        scope['sr38_controls'].update(HORIZON=1)
        scenario=fixture()
        params=deepcopy(scenario['simulation_params'])
        def settings(path,channel,*,duration=1000.):
            result=deepcopy(params);result['simulation_time_horizon']=duration;return result
        def load(params,seed,target,folder):
            result=deepcopy(scenario);result['simulation_params']=deepcopy(params)
            return result,Path('not-created.pkl')
        stub = patch('experiment_analysis.single_class.load_or_generate_experiment_scenario', side_effect=load)
        stub.start()
        self.addCleanup(stub.stop)
        real_calls=[]
        def real(scenario,sequence,**kwargs):
            real_calls.append(sequence)
            kwargs['progress_bar'].update(len(scenario['sr_decision_times_dict']))
            return 100.,2.
        with redirect_stdout(io.StringIO()), patch.object(d,'parameters',side_effect=settings), \
                patch.object(d,'calibrate',return_value=np.eye(4)) as calibrate, \
                patch.object(d,'run_real',side_effect=real), \
                patch.object(d,'run_prediction',return_value=(100.,2.)) as predict:
            import contextlib
            with contextlib.redirect_stderr(io.StringIO()):
                for suffix in ('scenario','api','real','calibrate','predict'):
                    exec(cells[f'heatmap-sr38-{suffix}'],scope)
        self.assertEqual(len(real_calls),10)
        self.assertEqual(calibrate.call_count,20)
        self.assertEqual(predict.call_count,200)
        self.assertTrue(scope['sr38_results']['Status'].eq('evaluated').all())
        self.assertEqual(scope['sr38_grid']['sequences'].shape,(10,2))


if __name__ == '__main__':
    unittest.main()
