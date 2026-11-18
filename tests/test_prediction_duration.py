"""Short Xi replays: physical cutoffs, common random streams and cache separation."""
from copy import deepcopy
from importlib import import_module
import inspect
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from experiment_pipeline import Predict
from experiment_pipeline.predict import _PROTOCOLS
from model_calibration import diagnostic, sr_diagnostic
from model_calibration.objective import SurrogateObjective
from model_free.bandits import FixedSequences
from model_free.evaluation import XiOracle
from model_free.xi_environment import XiEnvironment
from test_rapsova_calibration_diagnostic import fixture as rap_fixture
from test_sr_calibration_diagnostic import fixture as sr_fixture
from test_surrogate_objective import rap_inputs, multi_sr_inputs
from test_model_free import SETTINGS, PARAMS, OPTIONS


class PredictionDurationTests(unittest.TestCase):
    def test_validation_precedes_dispatch_and_every_protocol_supports_duration(self):
        with patch('experiment_pipeline._dispatch.import_module') as load:
            for value in (True,False,0.,-1.,np.nan,np.inf,'500'):
                with self.subTest(value=value), self.assertRaisesRegex(ValueError,'simulation_duration'):
                    Predict({},simulation_duration=value)
            load.assert_not_called()
        for name,(module,function) in _PROTOCOLS.items():
            parameters=inspect.signature(getattr(import_module(module),function)).parameters
            with self.subTest(protocol=name):
                self.assertTrue('simulation_duration' in parameters or any(
                    p.kind==inspect.Parameter.VAR_KEYWORD for p in parameters.values()))

    def test_rapsova_keeps_seeded_prefix_and_never_flushes_incomplete_visits(self):
        calibration,scenario=rap_fixture()
        sequence=[20.,0.,100.,0.,0.]
        original=pickle.dumps((scenario,calibration,sequence))
        with patch.object(diagnostic,'simulate_single_mdp_class',side_effect=AssertionError('No training')):
            full=Predict(scenario,(5,3),calibration['Xi'],sequence,progress=False,return_details=True)
            selected=Mock(return_value=0.)
            uploaded=Mock()
            limited=Predict(scenario,(5,3),calibration['Xi'],sequence,simulation_duration=3.5,
                            progress=False,return_details=True,upload_callback=uploaded)
            callbacks=Predict(scenario,calibration,threshold_sequence=sequence,simulation_duration=3.5,
                              progress=False,return_details=True,threshold_callback=selected,
                              upload_callback=uploaded,protocol='rapsova')
        self.assertEqual(limited['simulation_duration'],3.5)
        self.assertEqual(limited['training_end_time'],3.5)
        self.assertEqual(limited['threshold_sequence'],(20.,0.))
        self.assertEqual(limited['paper_metrics']['truncated_visits_excluded'],2)
        self.assertEqual(limited['qdb_quality_history'],[r for r in full['qdb_quality_history'] if r['time']<=3.5])
        for earlier,later in zip(limited['history'],full['history']):
            np.testing.assert_array_equal(earlier['cumulative_rewards'],later['cumulative_rewards'][:len(earlier['cumulative_rewards'])])
            self.assertTrue(np.all(earlier['decision_times']<=3.5))
            if earlier['scheduled_upload_time']>3.5:
                self.assertIsNone(earlier['upload_gate_passed'])
        self.assertEqual([call.args[1] for call in selected.call_args_list],[2.,3.])
        self.assertTrue(all(call.args[1]<=3.5 for call in uploaded.call_args_list))
        self.assertEqual(callbacks['training_end_time'],3.5)
        self.assertEqual(pickle.dumps((scenario,calibration,sequence)),original)

    def test_rapsova_accepts_prefix_sequence_and_default_or_long_limit_is_unchanged(self):
        calibration,scenario=rap_fixture()
        args=(scenario,(5,3),calibration['Xi'])
        full=Predict(*args,[0.]*5,progress=False)
        self.assertEqual(Predict(*args,[0.]*5,simulation_duration=None,progress=False),full)
        self.assertEqual(Predict(*args,[0.]*5,simulation_duration=500.,progress=False),full)
        partial=Predict(*args,[0.]*5,simulation_duration=3.5,progress=False)
        self.assertEqual(Predict(*args,[0.]*2,simulation_duration=3.5,progress=False),partial)
        self.assertEqual(Predict(*args,[0.]*5,simulation_duration=.1,progress=False),(0,0.))

    def test_sr_cuts_trace_and_rounds_without_changing_seeded_prefix(self):
        scenario=sr_fixture(activity=True)
        original=pickle.dumps(scenario)
        xi=np.zeros((4,4)); xi[2,3]=20.
        sequence=[0.,2.,0.]
        trace=sr_diagnostic.build_trace(scenario,progress=False)
        trace_copy=pickle.dumps(trace)
        full=Predict(scenario,xi,sequence,trace=trace,progress=False,return_details=True,protocol='sr')
        uploaded=Mock()
        with patch.object(sr_diagnostic,'build_activity_trace',wraps=sr_diagnostic.build_activity_trace) as build:
            limited=Predict(scenario,xi,sequence,simulation_duration=.115,progress=False,
                            return_details=True,upload_callback=uploaded,protocol='sr')
        self.assertEqual(len(build.call_args.args[1]),11)
        self.assertEqual(limited['training_end_time'],.11)
        self.assertEqual(limited['training_steps'],11)
        self.assertEqual(limited['sr_federation_events'],full['sr_federation_events'][:1])
        self.assertEqual([call.args[1] for call in uploaded.call_args_list],[.08])
        short_trace=sr_diagnostic.build_trace(scenario,progress=False,simulation_duration=.115)
        for reused in (trace,short_trace):
            result=Predict(scenario,xi,sequence,trace=reused,simulation_duration=.115,
                           progress=False,return_details=True,protocol='sr')
            self.assertEqual(result['metrics'],limited['metrics'])
            self.assertEqual(result['sr_federation_events'],limited['sr_federation_events'])
        class_result=Predict(scenario,'38',xi,sequence,sr_trace=trace,simulation_duration=.115,progress=False)
        self.assertEqual(class_result,limited['metrics'])
        self.assertEqual(Predict(scenario,xi,sequence,simulation_duration=.03,progress=False,protocol='sr'),(0,0.))
        self.assertEqual(Predict(scenario,xi,sequence,simulation_duration=500.,progress=False,protocol='sr'),full['metrics'])
        with self.assertRaisesRegex(ValueError,'different scenario'):
            Predict(deepcopy(scenario),xi,sequence,trace=trace,simulation_duration=.115,progress=False,protocol='sr')
        self.assertEqual(pickle.dumps(scenario),original)
        self.assertEqual(pickle.dumps(trace),trace_copy)

    def test_rewards_use_physical_episode_times_and_preserve_path_prefixes(self):
        xi=np.zeros((4,4)); xi[0]=[np.log(.4),np.log(100.),np.log(2.),60.]
        args=(xi,[1.,0.,0.,0.],4)
        full=Predict(*args,n_paths=3,seed=91,protocol='rewards')
        limited=Predict(*args,n_paths=3,seed=91,episode_end_times=[2.,4.,6.,8.],
                        simulation_duration=5.,protocol='rewards')
        np.testing.assert_array_equal(limited['paths'],full['paths'][:,:2])
        np.testing.assert_array_equal(limited['episode_end_times'],[2.,4.])
        self.assertEqual(limited['prediction_end_time'],4.)
        empty=Predict(*args,n_paths=3,episode_end_times=[2.,4.,6.,8.],simulation_duration=1.,protocol='rewards')
        self.assertEqual(empty['paths'].shape,(3,0))
        self.assertEqual(empty['mean'].size,0)
        with self.assertRaisesRegex(ValueError,'episode_end_times'):
            Predict(*args,simulation_duration=5.,protocol='rewards')
        for times in ([2.,1.,6.,8.],[2.,4.],[2.,4.,6.,np.inf],[True]*4):
            with self.subTest(times=times), self.assertRaisesRegex(ValueError,'episode_end_times'):
                Predict(*args,episode_end_times=times,simulation_duration=5.,protocol='rewards')

    def test_prepared_objective_caches_cutoffs_without_shortening_default(self):
        scenario,horizons,sequences,matrices=rap_inputs()
        original=pickle.dumps(scenario)
        engine=SurrogateObjective(scenario,horizons,{},seed=31)
        limited=Predict(engine,sequences,matrices,simulation_duration=2.5,protocol='objective')
        view=engine.for_duration(2.5)
        self.assertIs(view,engine.for_duration(2.5))
        self.assertEqual(view.used_events['(5, 3)'],1)
        self.assertEqual(engine.used_events['(5, 3)'],2)
        self.assertFalse(engine._prepared)
        with patch.object(view,'_prepare',side_effect=AssertionError('Use cached preparation')):
            self.assertEqual(engine(sequences,matrices,simulation_duration=2.5),limited)
        self.assertEqual(limited,SurrogateObjective(scenario,horizons,{},seed=31,
                                                  simulation_duration=2.5)(sequences,matrices))
        self.assertEqual(engine(sequences,matrices),SurrogateObjective(scenario,horizons,{},seed=31)(sequences,matrices))
        self.assertIs(engine.for_duration(500.),engine)
        self.assertEqual(engine(sequences,{},simulation_duration=.1),(0,0.))
        self.assertEqual(pickle.dumps(scenario),original)

    def test_multichannel_preparation_builds_only_completed_rounds_and_reuses_them(self):
        scenario,horizons,sequences,matrices,params=multi_sr_inputs()
        engine=SurrogateObjective(scenario,horizons,params,seed=22)
        with patch.object(sr_diagnostic,'build_activity_trace',wraps=sr_diagnostic.build_activity_trace) as build:
            limited=engine(sequences,matrices,simulation_duration=.115)
            self.assertEqual(build.call_count,1)
            self.assertEqual(len(build.call_args.args[1]),8)
            self.assertEqual(engine(sequences,matrices,simulation_duration=.115),limited)
            self.assertEqual(build.call_count,1)
        view=engine.for_duration(.115)
        self.assertEqual(view.used_events['38'],1)
        self.assertEqual(view.used_events['46'],1)
        self.assertTrue(all(len(trace['times'])==8 for trace in view.traces.values()))

    def test_online_cutoff_counts_only_completed_events_and_seed_views_stay_independent(self):
        scenario,horizons,sequences,matrices=rap_inputs()
        engine=XiEnvironment(scenario,horizons,{},SETTINGS['threshold_scaling'],seed=23)
        policy=FixedSequences(sequences,SETTINGS['threshold_scaling'])
        progress=Mock()
        online=Predict(engine,policy,matrices,simulation_duration=2.5,progress_bar=progress,protocol='online_policy')
        offline=engine.objective(sequences,matrices,simulation_duration=2.5)
        np.testing.assert_allclose(offline,[sum(m['total_overhead_bytes'] for m in online['metrics'].values()),
                                          -sum(m['learning_performance'] for m in online['metrics'].values())])
        self.assertEqual(online['triggering_events'],2)
        self.assertEqual(progress.update.call_count,2)
        self.assertEqual(online['simulation_duration'],2.5)
        fresh=XiEnvironment(scenario,horizons,{},SETTINGS['threshold_scaling'],seed=99)
        self.assertEqual(engine.for_seed(99)(sequences,matrices,simulation_duration=2.5),
                         fresh(sequences,matrices,simulation_duration=2.5))
        self.assertEqual(engine.for_duration(2.5).seed,23)

    def test_persistent_prediction_cache_separates_time_limits(self):
        scenario,horizons,sequences,matrices=rap_inputs()
        with TemporaryDirectory() as folder:
            prepared={'parameters':PARAMS,'options':OPTIONS,'horizon_medians':horizons,
                      'scenarios':{'evaluation':{42:scenario}},'directory':Path(folder),'identity':{'fixture':1}}
            limited=XiOracle(prepared,matrices,reward_seeds=[23],simulation_duration=2.5)
            full=XiOracle(prepared,matrices,reward_seeds=[23])
            vector=limited.space.flatten(sequences)
            self.assertFalse(limited.evaluate(vector)['cache_hit'])
            self.assertTrue(limited.evaluate(vector)['cache_hit'])
            self.assertFalse(full.evaluate(vector)['cache_hit'])
            self.assertTrue(full.evaluate(vector)['cache_hit'])
            self.assertEqual(limited._engine(42).used_events['(5, 3)'],1)
            self.assertEqual(full._engine(42).used_events['(5, 3)'],2)

    def test_experiment7_workflows_propagate_cutoff_and_keep_separate_results(self):
        from model_free import experiment
        from model_calibration.threshold_space import ThresholdSpace
        scenario,horizons,sequences,matrices=rap_inputs()
        options=deepcopy(OPTIONS)
        options['checkpoint_count']=2
        with TemporaryDirectory() as folder:
            prepared={'parameters':deepcopy(PARAMS),'options':options,'horizon_medians':horizons,
                      'training_horizons':dict(horizons),'bounds':dict.fromkeys(horizons,np.array([100000.,2.])),
                      'directory':Path(folder),'parameters_path':Path(folder)/'settings.json',
                      'identity':{'fixture':'duration'},
                      'scenarios':{'training':{42:scenario},'evaluation':{1042:deepcopy(scenario)}}}
            def one_point(objective,horizons,**kwargs):
                space=ThresholdSpace(horizons)
                vector=np.zeros(space.dimension)
                return {'X':vector[None], 'Y':np.asarray([objective(space.unflatten(vector))]),
                        'history':[{'step':0,'n_evaluations':1}]}
            with patch.object(experiment,'check_settings'), \
                 patch('model_calibration.morbo_runner.run_morbo',side_effect=one_point):
                limited=experiment.train_bandits(prepared,'UCB',matrices,simulation_duration=2.5,progress=False)
                self.assertEqual(limited['event_counts'][(5,3)],1)
                self.assertTrue(all(row['time']<=2.5 for row in limited['selection_history']))
                self.assertTrue(experiment.train_bandits(prepared,'UCB',matrices,simulation_duration=2.5,progress=False)['cache_hit'])
                full=experiment.train_bandits(prepared,'UCB',matrices,progress=False)
                self.assertFalse(full['cache_hit'])
                self.assertEqual(full['event_counts'][(5,3)],2)
                bo=experiment.run_model_based(prepared,'MORBO',matrices,simulation_duration=2.5,progress=False)
                self.assertEqual(bo['simulation_duration'],2.5)
                experiment.compare_rts(prepared,matrices,{}, {},simulation_duration=2.5,progress=False)
                experiment.compare_rts(prepared,matrices,{}, {},progress=False)
                self.assertEqual(len(list((Path(folder)/'Results/Comparisons').glob('*.pkl'))),2)


if __name__=='__main__':
    unittest.main()
