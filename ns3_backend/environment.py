"""Cluster views of one ns-3 network; agreed throughput methods are inherited."""
from copy import deepcopy
import numpy as np
from tqdm.auto import tqdm

from cluster_environment import Cluster_Environment
from utils import matrix_representation
from .scenario import demands_at, environment_scenario, ns_time
from .client import Session


def sync_node_graph(stas, aps, session):
    """Mirror observed associations without invoking the Python radio model.

    Histories contain observations at control boundaries, not invented exact
    handshake timestamps. The packet worker remains the source of truth.
    """
    by_ap = {ap.ap_id: ap for ap in aps}
    for ap in aps:
        ap.connected_stas = []
    for sta in stas:
        i = session.sta_index[sta.sta_id]
        ap = by_ap.get(session.snapshot['actual_ap_ids'][i])
        if not sta.association_history or sta.connected_ap is not ap:
            sta.association_history.append([session.time, ap])
        sta.connected_ap = ap
        if ap is not None:
            ap.connected_stas.append(sta)
            link = session.snapshot['links'][session.ap_index[ap.ap_id]*len(session.sta_ids)+i]
            sta.current_rssi, sta.current_snr = link['rx_dbm'], link['sinr_db']
        else:
            sta.current_rssi = sta.current_snr = 0.
    for ap in aps:
        ap.load = len(ap.connected_stas)


class Ns3ClusterEnvironment(Cluster_Environment):
    def __init__(self, stas, aps, session, *, beta=.1):
        super().__init__(stas, aps, beta=beta)
        self.session = session
        self.si = [session.sta_index[s.sta_id] for s in stas]
        self.ai = [session.ap_index[a.ap_id] for a in aps]

    def _check_time(self, t):
        if ns_time(t) != ns_time(self.session.time):
            raise ValueError('Observations must use the current ns-3 control boundary')

    def sync(self, t):
        self._check_time(t)
        actual = self.session.snapshot['actual_ap_ids']
        self.connection_matrix = np.array([[actual[i] == ap.ap_id for ap in self.aps]
                                           for i in self.si], dtype=int)
        for ap in self.aps:
            ap.load = sum(aid == ap.ap_id for aid in actual)

    def _get_link_sinrs_db(self, t):
        self._check_time(t)
        matrix = np.array([link['sinr_db'] for link in self.session.snapshot['links']], float)
        matrix = matrix.reshape(len(self.session.ap_ids), len(self.session.sta_ids))
        if not np.isfinite(matrix).all():
            raise RuntimeError('Nonfinite SINR in ns-3 snapshot')
        return matrix[np.ix_(self.ai, self.si)]

    def _get_state(self, t, *, required_rates=None):
        self.sync(t)
        rates = demands_at(self.session.scenario, [s.sta_id for s in self.stas], t)
        if required_rates is not None and not np.array_equal(rates, required_rates):
            raise ValueError('Observation demands must match the replayed traffic trace')
        return super()._get_state(t, required_rates=rates)

    def reset(self, t=0.):
        # Each policy starts in a fresh Session; never reset the shared network
        # when a new cluster/controller is created.
        return self._get_state(t)

    def assignments(self, action):
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)) or not 0 <= action < self.num_aps**self.num_stas:
            raise ValueError('Invalid association action')
        matrix = matrix_representation(action, self.num_stas, self.num_aps)
        return {sta.sta_id: self.aps[int(np.argmax(matrix[i]))].ap_id for i, sta in enumerate(self.stas)}

    def set_action(self, action_ind, decision_time=0.):
        self._check_time(decision_time)
        self.session.associate(self.assignments(action_ind))

    def step(self, *args, **kwargs):
        raise RuntimeError('Packet rewards require elapsed simulation time; use the ns-3 event driver')

    def _get_reward(self, decision_time, beta=None):
        """Explicit shannon_demand_load_v1 reward, approved for the ns-3 backend.

        Use Shannon link capacity / (smoothed required rate * ln(AP load + 1)).
        Smoothing and the logarithmic load penalty retain their legacy form.
        The old Cluster_Environment reward is intentionally left unchanged.
        """
        if beta is not None and beta != self.beta:
            raise ValueError('Set beta on the environment before starting a run')
        self.sync(decision_time)
        rates = demands_at(self.session.scenario, [s.sta_id for s in self.stas], decision_time)
        mean = rates.mean()
        spread = float(np.ptp(rates))
        smooth = mean + (rates - mean) * np.exp(-self.beta * spread * np.abs(rates - mean))
        loads = self.connection_matrix @ np.array([ap.load for ap in self.aps], float)
        capacities = self.get_theoretical_link_capacities(decision_time)
        denominator = smooth * np.log1p(loads)
        return float(np.divide(capacities, denominator, out=np.zeros_like(capacities),
                               where=denominator > 0).sum())

    def get_max_rssi_association_matrix(self, t=0.):
        self._check_time(t)
        powers = np.array([link['rx_dbm'] for link in self.session.snapshot['links']])
        powers = powers.reshape(len(self.session.ap_ids), len(self.session.sta_ids))
        choices = powers[np.ix_(self.ai, self.si)].argmax(axis=0)
        matrix = np.zeros((self.num_stas, self.num_aps), int)
        matrix[np.arange(self.num_stas), choices] = 1
        return matrix

    def __getstate__(self):
        state = self.__dict__.copy()
        state['session'] = None  # Live process is never serialized with QDB/history.
        return state


def train_fixed_agent(agent_class, layout, params, initial_parameters, epsilon,
                      episodes, steps_per_episode, times, *, seed=42, options=None, progress=True,
                      simulation_duration=None):
    """Train a fixed-membership toy agent with causal packet transitions."""
    times = np.asarray(times, float)
    if len(times) != episodes * steps_per_episode + 1 or np.any(np.diff(times) <= 0):
        raise ValueError('Exactly N+1 increasing decision times are required')
    from scenario_duration import limit_decision_times
    times = limit_decision_times(times, simulation_duration)
    scenario = environment_scenario(layout, params, seed)
    with Session(scenario, seed) as session:
        session.advance(times[0])
        env = Ns3ClusterEnvironment(deepcopy(layout.stas), deepcopy(layout.aps), session, beta=params['beta'])
        agent = agent_class(env, deepcopy(initial_parameters), epsilon_start=epsilon, **(options or {}))
        loaded = deepcopy(agent.get_parameters())
        state = env.reset(times[0])
        rewards = []
        total = 0.
        for i in tqdm(range(len(times)-1), desc=f'{agent.architecture} ns-3 training',
                      disable=not progress, unit='step'):
            action = agent.select_action(state)
            env.set_action(action, times[i])
            session.advance(times[i+1])
            reward = env._get_reward(times[i+1])
            next_state = env._get_state(times[i+1])
            agent.replay_buffer.push(state, action, reward, next_state, False)
            agent.train_step()
            state = next_state
            total += reward
            if (i+1) % steps_per_episode == 0:
                rewards.append(total)
                total = 0.
        return {'episode_rewards': np.asarray(rewards), 'initial_parameters': loaded,
                'final_parameters': deepcopy(agent.get_parameters()),
                'initial_epsilon': epsilon, 'final_epsilon': float(agent.epsilon),
                'training_end_time': float(times[-1]), 'partial_episode_reward': float(total),
                'radio_backend': 'ns3', 'ns3_runtime': session.runtime,
                'demand_history': deepcopy(scenario['ns3_demand_history']),
                'reward_mode': params['ns3']['reward_mode']}
