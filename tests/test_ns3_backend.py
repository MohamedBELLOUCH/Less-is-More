"""Offline adapter contracts: no ns-3 execution, scenario generation or RL training."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import pickle
import random
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from ns3_backend.client import check_runtime, Session
from ns3_backend.environment import Ns3ClusterEnvironment, sync_node_graph, train_fixed_agent
from ns3_backend.experiment import evaluate_policy, simulate_single_mdp_class
from ns3_backend.scenario import demands_at, manifest_lines, ns_time, prepare_scenario, save_scenario

ROOT = Path(__file__).resolve().parents[1]


class RecordedSTA:
    def __init__(self, identifier):
        self.sta_id = identifier
        self.data_rates = [10, 30, 50]
        self.arrival_time, self.sojourn_period = 0., np.inf
        self.max_tx_power = 20.
        self._mobility = True
        self.trajectory = {0.: np.array([identifier, 1.]), .023: np.array([identifier, 2.])}
        self.association_history = []
        self.connected_ap = None

    def get_position(self, t):
        return self.trajectory[max(x for x in self.trajectory if x <= t)]

    def is_active(self, t):
        return self.arrival_time <= t < self.arrival_time + self.sojourn_period


def fixture():
    params = json.loads((ROOT/'Experiment 1/simulation_parameters.json').read_text())
    params['ns3']['command'] = []  # Offline tests never depend on this host's installed worker.
    params.update(time_step=.01, controller_capacity=[2, 2], architecture='DQA', beta=.1,
                  zeta_small=27, zeta_high=243)
    aps = [SimpleNamespace(ap_id=i+10, bandwidth=40, central_freq=5.19, tx_power=20,
             position=np.array([i*10., 0.]), activation_durations=[[0., np.inf]],
             cluster_membership_history={0: 0}, connected_stas=[], load=0,
             is_active=lambda t: True) for i in range(2)]
    params['channel_freqs'] = {38: 5.19}
    return prepare_scenario({'simulation_params': params, 'STAs': [RecordedSTA(i) for i in range(2)],
                             'APs': aps, 'generated_duration': .1, 'experiment_seed': 123}, 123)


class FakeSession:
    """Delayed association and deterministic packet counters; never a radio substitute."""
    instances = []

    def __init__(self, scenario, seed):
        self.scenario, self.time = scenario, 0.
        self.runtime = {'test_double': True}
        self.ap_ids = [a.ap_id for a in scenario['APs']]
        self.sta_ids = [s.sta_id for s in scenario['STAs']]
        self.ap_index = {a:i for i,a in enumerate(self.ap_ids)}
        self.sta_index = {s:i for i,s in enumerate(self.sta_ids)}
        self.actual = [-1]*len(self.sta_ids)
        self.pending, self.calls = {}, []
        self.advance(0.)
        self.instances.append(self)

    def associate(self, assignments):
        self.calls.append(('associate', self.time, dict(assignments)))
        self.pending.update(assignments)

    def advance(self, t):
        self.calls.append(('advance', t))
        if t > self.time:
            for s,a in self.pending.items():
                self.actual[self.sta_index[s]] = -1 if a is None else a
            self.pending.clear()
        self.time = t
        n = len(self.sta_ids)
        self.snapshot = {'time_ns': ns_time(t), 'actual_ap_ids': self.actual.copy(),
                        'delivered_bytes': [round(t*1e6)]*n,
                        'offered_bytes': [round(t*2e6)]*n, 'application_queue_bytes': [0]*n,
                        'links': [{'sinr_db': v, 'rx_dbm': p, 'measured': True}
                                  for v,p in zip([-10., 0., 10., 20.], [-70., -80., -90., -60.])]}
        return self.snapshot

    def __enter__(self): return self
    def __exit__(self, *args): pass


class StubAgent:
    architecture = 'DQA'

    def __init__(self, env, parameters, epsilon_start=1., **kwargs):
        self.env, self.parameters, self.epsilon = env, deepcopy(parameters), epsilon_start
        self.replay_buffer = SimpleNamespace(push=Mock())
        self.step_count = 0

    def select_action(self, state, exploration=True):
        return 2  # STA 0 -> AP 0, STA 1 -> AP 1 (little-endian encoding).

    def train_step(self): self.step_count += 1
    def get_parameters(self): return self.parameters


class StubController:
    agent_class = StubAgent
    architecture = 'DQA'
    controlled_stas, controlled_aps = [0, 1], [10, 11]
    MDP_class = (2, 2)
    first_decision_time, upload_instant, membership_end_time = 0., .022, .03
    episode_length, n_interactions = 1, 3

    def __init__(self):
        self.rewards_history, self.current_episode_rewards, self.cumulative_rewards_history = [], [], []

    def compute_associated_value_strategy_2(self, omega=0):
        return float(np.mean(self.cumulative_rewards_history)) if self.cumulative_rewards_history else 0.

    def upload_condition_strategy_2(self, previous, threshold, omega=0):
        return self.compute_associated_value_strategy_2() - previous > threshold

    def get_local_update(self, omega=0):
        return self.compute_associated_value_strategy_2()


class StubDB:
    def __init__(self, *args, **kwargs): self.quality = 0.
    def request_model(self, pair): return [[{'w': torch.ones(1)}, 1.], 0, self.quality, [0]*4]
    def request_value_strategy2(self, pair): return self.quality
    def upload_strategy_2(self, pair, update): self.quality = update


class Ns3AdapterTests(unittest.TestCase):
    def test_demands_are_saved_policy_independent_and_piecewise_constant(self):
        scenario = fixture()
        self.assertIs(prepare_scenario(scenario, 123), scenario)
        changed = prepare_scenario(scenario, 124)
        self.assertIs(changed['STAs'], scenario['STAs'])
        first = demands_at(scenario, [0, 1], .01)
        random.random(); np.random.rand(20); torch.rand(5)
        np.testing.assert_array_equal(demands_at(scenario, [0, 1], .019), first)
        np.testing.assert_array_equal(demands_at(scenario, [0, 1], .01), first)

    def test_manifest_preserves_jump_times_and_infinite_activity_at_endpoint(self):
        scenario = fixture()
        lines = list(manifest_lines(scenario, 123))
        self.assertIn('EVENT 23000000 MOVE 0 0.0 2.0', lines)
        self.assertIn('EVENT 0 ACTIVE STA 0 1', lines)
        self.assertFalse(any('ACTIVE STA 0 0' in line for line in lines))
        self.assertEqual(ns_time(.01+3**5/4000), 70750000)
        scenario['STAs'][0].sojourn_period = .035
        self.assertIn('EVENT 35000000 ACTIVE STA 0 0', list(manifest_lines(scenario, 123)))

    def test_atomic_save_preserves_previous_file_on_serialization_error(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/'scenario.pkl'
            save_scenario({'good': 1}, path)
            with patch('ns3_backend.scenario.pickle.dump', side_effect=RuntimeError('write failed')):
                with self.assertRaises(RuntimeError): save_scenario({'bad': 2}, path)
            self.assertEqual(pickle.loads(path.read_bytes()), {'good': 1})
            self.assertEqual(list(Path(folder).glob('*.tmp')), [])

    def test_missing_runtime_fails_before_a_subprocess_or_learner(self):
        with patch('ns3_backend.client.subprocess.run') as run:
            with self.assertRaisesRegex(RuntimeError, 'No analytical fallback'):
                check_runtime(fixture()['simulation_params'])
            run.assert_not_called()

    def test_sinr_indexing_shannon_reward_and_legacy_throughput_contract(self):
        scenario = fixture(); session = FakeSession(scenario, 1)
        session.actual = [10, 11]; session.advance(.01)
        env = Ns3ClusterEnvironment(scenario['STAs'], scenario['APs'], session, beta=.03)
        env.sync(.01)
        expected = 40*np.log2(1+10**(np.array([-10., 20.])/10))
        np.testing.assert_allclose(env.get_theoretical_throughputs(.01), expected)
        rates = demands_at(scenario, [0, 1], .01)
        smooth = rates.mean()+(rates-rates.mean())*np.exp(-.03*np.ptp(rates)*np.abs(rates-rates.mean()))
        self.assertAlmostEqual(env._get_reward(.01), (expected/(smooth*np.log(2))).sum())
        self.assertEqual(env.assignments(2), {0:10, 1:11})
        self.assertEqual(env._get_state(.01)[:4].tolist(), [-10., 0., 10., 20.])
        session.actual=[10,10]; session.advance(.02); env.sync(.02)
        np.testing.assert_allclose(env.get_theoretical_throughputs(.02),
                                  40*np.log2(1+10**(np.array([-10.,0.])/10))/2)
        with self.assertRaisesRegex(RuntimeError, 'elapsed'): env.step(2, .02)

    def test_node_graph_uses_actual_associations_without_python_radio(self):
        scenario=fixture(); session=FakeSession(scenario, 1)
        session.actual=[10,11]; session.advance(.01)
        sync_node_graph(scenario['STAs'], scenario['APs'], session)
        self.assertIs(scenario['STAs'][1].connected_ap, scenario['APs'][1])
        self.assertEqual(scenario['APs'][1].connected_stas, [scenario['STAs'][1]])
        self.assertEqual(scenario['STAs'][1].current_snr, 20.)
        sync_node_graph(scenario['STAs'], scenario['APs'], session)
        self.assertEqual(len(scenario['STAs'][1].association_history), 1)

    def test_training_is_causal_and_uses_saved_demands_with_another_training_seed(self):
        scenario = fixture(); key = (0,0,0)
        scenario.update(subcontrollers_agents={key:StubController()},
                        decision_times_dict={0.:[key], .011:[key], .022:[key]})
        progress = Mock(side_effect=iter)
        with patch('ns3_backend.experiment.check_runtime'), patch('ns3_backend.experiment.Session', FakeSession), \
             patch('ns3_backend.experiment.QDBMS', StubDB), \
             patch('ns3_backend.experiment.convert_subcontroller', side_effect=lambda c,a:c):
            result=simulate_single_mdp_class(scenario, (2,2), seed=456, progress=progress)
        progress.assert_called_once_with([0., .011, .022])
        row=result['history'][0]
        self.assertEqual(row['interactions'], 2)
        self.assertEqual(row['decision_times'].tolist(), [.011,.022])
        self.assertEqual(row['association_decision_times'].tolist(), [0.,.011,.022])
        self.assertTrue(row['upload_gate_passed'])
        self.assertEqual(result['qdb'].quality, row['Q_local'])
        self.assertTrue(row['final_action_unmeasured'])
        self.assertIsNone(result['subcontrollers'][key].local_environment.session)
        self.assertIs(FakeSession.instances[-1].scenario['ns3_demand_history'], scenario['ns3_demand_history'])
        self.assertIsNone(scenario['STAs'][0].connected_ap)
        self.assertEqual(result['STAs'][0].connected_ap.ap_id, 10)

    def test_frozen_measurements_use_shared_clocks_and_live_byte_counters(self):
        scenario=fixture()
        layout=SimpleNamespace(stas=scenario['STAs'], aps=scenario['APs'], num_stas=2,
                    num_aps=2, scenario_duration=.1, time_step=.01, response_time=.011)
        qdb=SimpleNamespace(radio_backend='ns3', approximate_rewards=False)
        parameters={'w':torch.ones(1)}
        agents=[]
        def factory(env,pair,qdb):
            torch.randn(4)  # Real constructors consume RNG even during frozen evaluation.
            agent=StubAgent(env,parameters); agents.append(agent)
            return agent
        with patch('ns3_backend.experiment.check_runtime'), patch('ns3_backend.experiment.Session', FakeSession), \
             patch('ns3_backend.experiment._frozen_agent', side_effect=factory):
            before=torch.random.get_rng_state().clone()
            measured=evaluate_policy(layout,scenario['simulation_params'],qdb=qdb,duration=.04,progress=False)
            policy_session=FakeSession.instances[-1]
            baseline=evaluate_policy(layout,scenario['simulation_params'],duration=.04,progress=False)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertEqual(agents[0].step_count, 0)
        agents[0].replay_buffer.push.assert_not_called()
        self.assertEqual([x[1] for x in policy_session.calls if x[0]=='associate'],[0.,.011,.022,.033])
        self.assertEqual([x[1] for x in FakeSession.instances[-1].calls if x[0]=='associate'],[0.,.01,.02,.03])
        np.testing.assert_array_equal(measured['evaluation_required_rates_mbps'],baseline['evaluation_required_rates_mbps'])
        self.assertEqual(measured['packet_delivery']['mean_delivered_throughput_per_sta_mbps'],8.)
        self.assertEqual(measured['packet_delivery']['total_delivered_bits'],.04*2*8e6)
        demands=measured['evaluation_ap_demand_loads_mbps']
        expected=[1. if not x.any() else x.sum()**2/(2*(x*x).sum()) for x in demands]
        np.testing.assert_allclose(measured['evaluation_jain_indices'],expected)

    def test_python_trained_qdb_runs_frozen_in_packet_evaluation_without_mutation(self):
        from DQA_architecture import DQA
        from network_evaluation import _frozen_agent

        scenario = fixture()
        layout = SimpleNamespace(stas=scenario['STAs'], aps=scenario['APs'], num_stas=2,
                    num_aps=2, scenario_duration=.1, time_step=.01, response_time=.011)
        # Use a real network with the analytical environment's dimensions and
        # exercise the normal committed-model loader, without any training.
        weights = deepcopy(DQA(8, 4).state_dict())
        original = deepcopy(weights)
        agents = []
        def frozen_factory(env, pair, qdb):
            agent = _frozen_agent(env, pair, qdb)
            agents.append(agent)
            return agent

        for source_tag in (None, 'python'):
            with self.subTest(source_tag=source_tag):
                qdb = SimpleNamespace(approximate_rewards=False, architectures={(2, 2): 'DQA'},
                                      request_model=Mock(return_value=[[weights, 1.], 0, 0., []]))
                if source_tag is not None:
                    qdb.radio_backend = source_tag
                previous_keys = set(vars(qdb))
                with patch('ns3_backend.experiment.check_runtime'), \
                     patch('ns3_backend.experiment.Session', FakeSession), \
                     patch('ns3_backend.experiment._frozen_agent', side_effect=frozen_factory), \
                     patch('DQA_architecture.DQA_Agent.train_step') as train, \
                     patch('rl_common.ReplayBuffer.push') as replay:
                    measured = evaluate_policy(layout, scenario['simulation_params'], qdb=qdb,
                                               duration=.04, progress=False)
                train.assert_not_called()
                replay.assert_not_called()
                qdb.request_model.assert_called_once_with((2, 2))
                self.assertEqual(set(vars(qdb)), previous_keys)
                self.assertEqual(measured['training_backend'], 'python')
                self.assertEqual(measured['evaluation_backend'], 'ns3')
                self.assertEqual(measured['packet_delivery']['training_backend'], 'python')
                self.assertEqual(measured['packet_delivery']['evaluation_backend'], 'ns3')
                self.assertEqual(measured['packet_delivery']['mean_delivered_throughput_per_sta_mbps'], 8.)
                for network in (agents[-1].policy_net, agents[-1].target_net):
                    self.assertFalse(network.training)
                    self.assertTrue(all(not p.requires_grad for p in network.parameters()))
                    for key, value in network.state_dict().items():
                        self.assertTrue(torch.equal(value, original[key]))
                        self.assertNotEqual(value.data_ptr(), weights[key].data_ptr())
                self.assertTrue(all(torch.equal(value, original[key]) for key, value in weights.items()))
                self.assertTrue(all(sta.connected_ap is None for sta in layout.stas))

    def test_approximate_reward_qdb_is_rejected_before_packet_runtime(self):
        qdb = SimpleNamespace(approximate_rewards=True, radio_backend='python')
        with patch('ns3_backend.experiment.check_runtime') as runtime, \
             patch('ns3_backend.experiment.Session') as session:
            with self.assertRaisesRegex(ValueError, 'QDB from true training'):
                evaluate_policy(None, {}, qdb=qdb, progress=False)
        runtime.assert_not_called()
        session.assert_not_called()

    def test_layout_training_copies_parameters_and_advances_before_rewards(self):
        scenario=fixture()
        layout=SimpleNamespace(stas=scenario['STAs'],aps=scenario['APs'],scenario_duration=.1)
        weights={'w':torch.tensor([4.])}
        with patch('ns3_backend.environment.Session',FakeSession):
            result=train_fixed_agent(StubAgent,layout,scenario['simulation_params'],weights,.2,
                                     1,2,[0.,.011,.022],progress=False)
        self.assertEqual(len(result['episode_rewards']),1)
        self.assertGreater(result['episode_rewards'][0],0)
        self.assertTrue(torch.equal(result['initial_parameters']['w'],weights['w']))
        self.assertNotEqual(result['initial_parameters']['w'].data_ptr(),weights['w'].data_ptr())
        self.assertIn('demand_history',result)

    def test_subprocess_protocol_and_cleanup_with_a_non_simulating_worker(self):
        # This small program only echoes protocol messages; it runs no radio or learner.
        worker='''import sys,json
if '--self-check' in sys.argv:
 print(json.dumps(dict(protocol=1,ns3_version='3.45',worker_sha256=sys.argv[1])));sys.exit()
aps=[];stas=[]
def snapshot(t):
 print(json.dumps(dict(protocol=1,time_ns=t,ap_ids=aps,sta_ids=stas)),flush=True)
for line in sys.stdin:
 p=line.split()
 if p[0]=='AP':aps.append(int(p[1]))
 elif p[0]=='STA':stas.append(int(p[1]))
 elif p[0]=='END':snapshot(0);break
for line in sys.stdin:
 p=line.split()
 if p[0]=='ADVANCE':snapshot(int(p[1]))
 elif p[0]=='SET':print('{"ok":true}',flush=True)
 elif p[0]=='CLOSE':break
'''
        scenario=fixture()
        digest=hashlib.sha256((ROOT/'ns3_backend/cpp/lim-wifi7.cc').read_bytes()).hexdigest()
        scenario['simulation_params']['ns3']['command']=[sys.executable,'-u','-c',worker,digest]
        with Session(scenario,123) as session:
            session.associate({0:10,1:11})
            self.assertEqual(session.advance(.07075)['time_ns'],70750000)
            with self.assertRaises(ValueError): session.advance(.01)
        self.assertIsNotNone(session.process.poll())
        self.assertFalse(any(thread.is_alive() for thread in session.readers))

    def test_stale_binary_is_rejected(self):
        params=fixture()['simulation_params']; params['ns3']['command']=['test-worker']
        response=SimpleNamespace(returncode=0,stdout=json.dumps(
            dict(protocol=1,ns3_version='3.45',worker_sha256='old')))
        with patch('ns3_backend.client.subprocess.run',return_value=response):
            with self.assertRaisesRegex(RuntimeError,'rebuild'): check_runtime(params)


if __name__=='__main__': unittest.main()
