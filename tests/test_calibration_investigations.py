"""Independent heatmap pipelines with fake evaluators; no WLAN experiments."""
from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from tqdm import tqdm

from architectures import class_architectures
from experiment_analysis.experiment1_settings import load_experiment1_settings
from model_calibration import investigations as g

ROOT = Path(__file__).resolve().parents[1]


class InvestigationTests(unittest.TestCase):
    def test_capacity_only_expands_for_requested_class_and_architecture(self):
        params, _ = load_experiment1_settings(ROOT)
        original = json.dumps(params, sort_keys=True)
        for pair, expected in (((3,3), 'DQN'), ((5,3), 'DQA'), ((8,3), 'AQL')):
            result = g.class_parameters(params, pair)
            self.assertEqual(class_architectures(result)[pair], expected)
            self.assertGreaterEqual(result['controller_capacity'][0], pair[0])
            self.assertEqual({k:v for k,v in result.items() if k!='controller_capacity'},
                             {k:v for k,v in params.items() if k!='controller_capacity'})
        self.assertEqual(json.dumps(params, sort_keys=True), original)
        for pair in ((True,3), (3.5,3), (1,3)):
            with self.assertRaises(ValueError):
                g.class_parameters(params, pair)

    def test_independent_grids_twenty_matrices_and_two_hundred_predictions(self):
        sequences = g.sobol_sequences(10, 11)
        np.testing.assert_array_equal(sequences, g.sobol_sequences(10,11))
        self.assertTrue(((sequences>=0)&(sequences<=1)).all())
        reference = np.column_stack([np.arange(1,11)*100., np.arange(1,11)*2.])
        original = reference.copy()
        grids=[]
        for label in ('MDP (3, 3)', 'MDP (8, 3)', 'SR channel 38'):
            grid=g.new_grid(np.arange(5,10), np.arange(1,15,4), sequences, reference, label=label)
            calibrations=[]; predictions=[]
            def calibrate(breadth,depth):
                calibrations.append((depth,breadth))
                self.assertIs(type(breadth),int)
                matrix=np.zeros((4,4));matrix[0,:2]=[depth,breadth]
                return matrix
            def predict(matrix,sequence):
                predictions.append(sequence)
                index=np.flatnonzero(np.all(sequences==sequence,axis=1))[0]
                return reference[index]*(1+matrix[0,:2]/100)
            with patch.object(g,'trange',side_effect=lambda n,**kwargs: range(n)):
                g.calibrate_grid(grid,calibrate)
                result=g.predict_grid(grid,predict)
            self.assertEqual(len(calibrations),20)
            self.assertEqual(len(predictions),200)
            self.assertTrue(result.Status.eq('evaluated').all())
            self.assertAlmostEqual(grid['errors'][5,9]['Overhead']['rmspe_percent'],5.)
            self.assertAlmostEqual(grid['errors'][5,9]['Learning performance']['rmspe_percent'],9.)
            self.assertAlmostEqual(grid['errors'][5,9]['Combined']['rmspe_percent'],np.sqrt(53))
            grids.append(grid)
        grids[0]['real'][0,0]=-1
        np.testing.assert_array_equal(grids[1]['real'],original)
        np.testing.assert_array_equal(reference,original)
        import matplotlib
        matplotlib.use('Agg',force=True)
        import matplotlib.pyplot as plt
        fig=g.plot_heatmaps(grids[1]);self.addCleanup(plt.close,fig)
        fig.canvas.draw()
        self.assertEqual(len(fig.axes),4)
        self.assertEqual(fig.axes[0].images[0].get_array().shape,(5,4))

    def test_no_false_scores_after_failure_and_zero_references_reported(self):
        grid=g.new_grid([5],[1,5], [[0],[1]], [[0,2],[0,3]], label='test')
        def calibrate(b,d):
            if b==1:raise ValueError('test geometry failure')
            return np.eye(4)
        with patch.object(g,'trange',side_effect=lambda n,**kwargs:range(n)):
            g.calibrate_grid(grid,calibrate)
            g.predict_grid(grid,lambda xi,s:(0,2 if s[0]==0 else 3))
        self.assertEqual(grid['records'][5,1]['Status'],'calibration failed')
        self.assertEqual(grid['errors'][5,5]['Overhead']['zero_reference_pairs'],2)
        self.assertTrue(np.isnan(grid['records'][5,5]['Overhead RMSPE (%)']))
        self.assertEqual(grid['records'][5,5]['Learning performance RMSPE (%)'],0.)
        with patch.object(g,'trange',side_effect=lambda n,**kwargs:range(n)):
            g.predict_grid(grid,lambda *args:(np.nan,0))
        self.assertNotIn((5,5),grid['errors'])
        self.assertTrue(np.isnan(grid['records'][5,5]['Combined RMSPE (%)']))

    def test_separate_tqdm_for_each_real_sequence(self):
        bars=[]
        def make_bar(**kwargs):
            bar=tqdm(file=io.StringIO(),**kwargs);bars.append(bar);return bar
        def evaluate(sequence,bar):
            self.assertEqual(bar.n,0)
            bar.update(13)
            return 100,2
        with patch.object(g,'tqdm',side_effect=make_bar):
            result=g.real_batch(g.sobol_sequences(10,11),evaluate,13,label='test')
        self.assertEqual(result.shape,(10,2))
        self.assertEqual(len(bars),10)
        self.assertTrue(all(bar.n==13 for bar in bars))

    def test_new_notebook_sections_and_calibration_dispatch_without_training(self):
        nb=json.loads((ROOT/'Experiment 5/calibration_diagnostics.ipynb').read_text(encoding='utf-8'))
        cells={c['id']:''.join(c['source']) for c in nb['cells']}
        headings=[s for s in cells.values() if s.startswith('## RMSPE heatmap')]
        for title in ('MDP (3, 3)','MDP (8, 3)','SR (channel 38)'):
            self.assertTrue(any(title in h for h in headings))
        scope={}
        for name in ('setup','calibration-definition','real-definition','predicted-definition'):
            exec(compile(cells[name],name,'exec'),scope)
        for tag,pair,arch in (('33',(3,3),'DQN'),('83',(8,3),'AQL')):
            exec(cells[f'heatmap-{tag}-controls'],scope)
            self.assertEqual(scope[f'mdp_{tag}_controls']['MDP_class'],pair)
            def mock_calibrate(path,**kwargs):
                config=json.loads(path.read_text(encoding='utf-8'))
                self.assertEqual(class_architectures(config)[pair],arch)
                return {pair:{'Xi':np.eye(4)}}
            import tempfile
            with tempfile.TemporaryDirectory() as folder, patch.object(
                    scope['rapsova'],'run_calibration',side_effect=mock_calibrate):
                scope['RESULTS_DIR']=Path(folder)
                scope['calibration'](1,5,pair)
        for cell in nb['cells']:
            if cell['cell_type']=='code' and cell['id'].startswith('heatmap-'):
                compile(''.join(cell['source']),cell['id'],'exec')
                self.assertIsNone(cell['execution_count'])
                self.assertEqual(cell['outputs'],[])

    def test_rapsova_notebook_sections_execute_with_stubbed_expensive_calls(self):
        nb=json.loads((ROOT/'Experiment 5/calibration_diagnostics.ipynb').read_text(encoding='utf-8'))
        cells={c['id']:''.join(c['source']) for c in nb['cells']}
        scope={}
        for name in ('setup','calibration-definition','real-definition','predicted-definition'):
            exec(cells[name],scope)
        scope['display']=lambda *args:None
        preserved=np.arange(16).reshape(4,4)
        scope['Xi']=preserved.copy()
        for tag,pair in (('33',(3,3)),('83',(8,3))):
            exec(cells[f'heatmap-{tag}-controls'],scope)
            def load(params,seed,target,folder):
                self.assertEqual(target,pair)
                return {'simulation_params':params,'decision_times_dict':{0:[],1:[]}},Path('unused.pkl')
            def cutoff(scenario,target,horizon):
                return scenario,{'target_class':target,'triggering_events':11,'triggering_horizon':10,
                                  'training_steps':2,'training_end_time':1.}
            real_calls=[];calibration_calls=[];prediction_calls=[]
            def real(scenario,target,sequence,*,progress_bar):
                self.assertEqual(target,pair);real_calls.append(sequence);progress_bar.update(2)
                return 100.,2.
            def calibrate(b,d,target):
                self.assertEqual(target,pair);calibration_calls.append((d,b));return np.eye(4)
            def predict(scenario,calibration,**kwargs):
                self.assertEqual(calibration['target_class'],pair)
                prediction_calls.append(kwargs['threshold_sequence']);return 100.,2.
            stub = patch('experiment_analysis.single_class.load_or_generate_experiment_scenario', side_effect=load)
            stub.start()
            self.addCleanup(stub.stop)
            scope.update(scenario_through_class_horizon=cutoff,
                         F=real,calibration=calibrate)
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
                 patch.object(scope['diagnostic'],'run_xi_prediction',side_effect=predict):
                for suffix in ('scenario','real','calibrate','predict'):
                    exec(cells[f'heatmap-{tag}-{suffix}'],scope)
            self.assertEqual(len(real_calls),10)
            self.assertEqual(len(calibration_calls),20)
            self.assertEqual(len(prediction_calls),200)
            self.assertTrue(scope[f'mdp_{tag}_results']['Status'].eq('evaluated').all())
        np.testing.assert_array_equal(scope['Xi'],preserved)
        self.assertIsNot(scope['mdp_33_grid'],scope['mdp_83_grid'])


if __name__=='__main__':
    unittest.main()
