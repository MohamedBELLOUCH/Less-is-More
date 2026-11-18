"""Cross-notebook SR model reuse without training or native packet execution."""
from copy import deepcopy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from experiment_pipeline import Evaluate
from experiment_analysis.multiclass_evaluation import FrozenChannels
from spatial_reuse_dqn import model_cache as cache
from test_coexistence_sampling import sampled_scenario, controller
from test_coexistence_tail import FakeSession


def trained_result():
    scenario = sampled_scenario()
    sr = controller(scenario)
    return dict(simulation_parameters=scenario['simulation_params'], sr_enabled=True,
        sr_global_models=sr.snapshot(), sr_agent_config=sr.config, sr_cca_values=tuple(sr.actions.values),
        initial_cca_dbm=-82., sr_participation=scenario['sr_participation'], thresholds=(0., 0.),
        sr_federation_events=[dict(channel=38, accepted=(0,), time=.02)],
        training_end_time=.06, seed=42)


def zero_result():
    scenario = sampled_scenario(prop=0.)
    sr = controller(scenario)
    result = dict(simulation_parameters=scenario['simulation_params'], sr_enabled=False,
        sr_global_models={}, sr_agent_config=sr.config, sr_cca_values=tuple(sr.actions.values),
        initial_cca_dbm=-81., sr_participation=scenario['sr_participation'], thresholds=(None, 0.),
        sr_federation_events=[], training_end_time=.06, target_class=(2, 2), rapsova_enabled=False,
        qdb=SimpleNamespace(approximate_rewards=False), sr_metrics={'total_overhead_bytes': 0.})
    params = deepcopy(scenario['simulation_params'])
    params.update(radio_backend='ns3', fixed_cca_dbm=-62.)
    return scenario, result, params


def save_source(folder, result, name='trained.pt', stamp=100):
    path = Path(folder)/name
    torch.save({'result': result}, path)
    os.utime(path, (stamp, stamp))
    return path


class SharedSRCacheTests(unittest.TestCase):
    def test_newest_compatible_trained_model_and_stable_timestamp(self):
        trained = trained_result()
        with TemporaryDirectory() as folder:
            shared = Path(folder)/'shared'
            source = save_source(folder, trained)
            first = cache.save_trained_sr_model(trained, source, cache_dir=shared)
            initial_time = first.stat().st_mtime_ns
            self.assertEqual(cache.save_trained_sr_model(trained, source, cache_dir=shared), first)
            self.assertEqual(first.stat().st_mtime_ns, initial_time)
            newer = cache.save_trained_sr_model(trained, save_source(folder, trained, 'newer.pt', 200), cache_dir=shared)
            invalid = deepcopy(trained)
            invalid['sr_federation_events'] = []
            self.assertIsNone(cache.save_trained_sr_model(invalid, save_source(folder, invalid, 'untrained.pt', 300), cache_dir=shared))
            payload = torch.load(newer, weights_only=False)
            payload['cca_values'] = (-90.,)*5
            torch.save(payload, shared/'99999999999999999999_incompatible.pt')
            (shared/'99999999999999999999_corrupt.pt').write_bytes(b'invalid file')
            loaded = cache.load_latest_sr_model(trained['simulation_parameters'], trained['sr_agent_config'],
                                               trained['sr_cca_values'], cache_dir=shared)
            self.assertEqual(loaded['cache_path'], str(newer.resolve()))
            self.assertEqual(loaded['trained_at_ns'], 200_000_000_000)
            self.assertEqual(len(loaded['sha256']), 64)

    def test_imports_another_notebooks_training_cache(self):
        trained = trained_result()
        with TemporaryDirectory() as folder:
            root = Path(folder)
            foreign = root/'Experiment 7'/'results'/'training_cache'
            foreign.mkdir(parents=True)
            source = save_source(foreign, trained)
            paths, skipped = cache.import_existing_sr_models(project_root=root, cache_dir=root/'shared')
            self.assertEqual(len(paths), 1)
            self.assertEqual(skipped, [])
            loaded = torch.load(paths[0], weights_only=False)
            self.assertEqual(loaded['source_path'], str(source.resolve()))

    def test_zero_training_uses_frozen_cache_for_all_channel_38_aps(self):
        scenario, result, params = zero_result()
        trained = trained_result()
        with TemporaryDirectory() as folder:
            path = cache.save_trained_sr_model(trained, save_source(folder, trained), cache_dir=Path(folder)/'shared')
            before = path.read_bytes()
            with patch('experiment_analysis.coexistence_evaluation.Session', FakeSession), patch(
                    'spatial_reuse_dqn.agent.InstantDQNAgent.observe', side_effect=AssertionError('No training')):
                measured = Evaluate(result, scenario, params, duration=.04, progress=False,
                                    protocol='coexistence_tail', sr_cache_dir=path.parent)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(result['sr_global_models'], {})
            self.assertFalse(result['sr_enabled'])
            self.assertEqual(result['sr_metrics']['total_overhead_bytes'], 0.)
            self.assertEqual(measured['sr_inference_ap_ids'], (0, 1, 2, 3))
            self.assertEqual({key[1] for _, key, _ in measured['sr_inference_history'][0]['decisions']}, {0, 1, 2, 3})
            self.assertEqual(measured['sr_policy_source']['cache_path'], str(path.resolve()))
            self.assertTrue(all(update[('ap', 4)] == -62. for update in FakeSession.instances[-1].cca))

    def test_missing_model_message_precedes_native_session_and_baseline_needs_no_cache(self):
        scenario, result, params = zero_result()
        with TemporaryDirectory() as folder:
            with patch('experiment_analysis.coexistence_evaluation.Session') as session:
                with self.assertRaisesRegex(FileNotFoundError, 'Please run SR training.*any experiment notebook'):
                    Evaluate(result, scenario, params, duration=.04, progress=False,
                             protocol='coexistence_tail', sr_cache_dir=folder)
                session.assert_not_called()
            result['thresholds'] = (0., None)
            with patch('experiment_analysis.coexistence_evaluation.Session', FakeSession):
                baseline = Evaluate(result, scenario, params, duration=.04, progress=False,
                                    protocol='coexistence_tail', sr_cache_dir=folder)
            self.assertEqual(baseline['sr_inference_history'], [])
            self.assertIsNone(baseline['sr_policy_source'])

    def test_multiclass_evaluation_reuses_only_channel_38(self):
        scenario, result, params = zero_result()
        result['thresholds'] = {'rapsova': {(2,2): 0.}, 'sr': {38: 0., 46: 0.}}
        result['sr_participation'] = dict(result['sr_participation'], channels=(38,46))
        trained = trained_result()
        with TemporaryDirectory() as folder:
            cache.save_trained_sr_model(trained, save_source(folder, trained), cache_dir=Path(folder)/'shared')
            policy = FrozenChannels(result, params, cache_dir=Path(folder)/'shared')
            session = SimpleNamespace(set_cca=lambda values: None,
                snapshot={'device_interference_dbm': [-70.]*len(scenario['APs'])})
            policy.step(0., [], scenario['APs'], None, session)
            self.assertEqual(set(policy.policies), {38})
            self.assertEqual(policy.participants, {0,1,2,3})
            self.assertEqual(policy.thresholds[('ap',4)], -62.)


if __name__ == '__main__':
    unittest.main()
