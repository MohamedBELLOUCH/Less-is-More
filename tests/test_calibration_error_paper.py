"""Small paper-design checks; never run the calibration grid or full experiments."""
import ast
from copy import deepcopy
import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np

from experiment_analysis import calibration_error as paper
from experiment_pipeline import Predict
from test_objective_spaces_notebook import tiny_scenario

ROOT=Path(__file__).resolve().parents[1]


def setup_fixture():
    return paper.load_setup(ROOT/'Experiment 5/paper_parameters.json')


def figure_fixture():
    setup=setup_fixture()
    c=setup['controls']
    keys=[(s,t,r) for s in range(5) for t in range(5) for r in range(5)]
    pairs=[(b,d) for b in c['breadths'] for d in c['depths']]
    metrics={'total_overhead_bytes':100.,'learning_performance':2.}
    refs={key:{'training_end_time':200.,'rapsova_class_metrics':{p:dict(metrics) for f,p in paper.FIGURE_TARGETS if f=='rapsova'},
               'sr_class_metrics':{38:dict(metrics)}} for key in keys}
    pred={(pair,key):{target:{'metrics':(110.,2.2),'status':'complete','error':''} for _,target in paper.FIGURE_TARGETS}
          for pair in pairs for key in keys}
    calibrations={pair:{target:{'Xi':np.zeros((4,4)),'Sigma':np.eye(4),'status':'complete','error':'','output_directory':'fixture'}
                        for _,target in paper.FIGURE_TARGETS} for pair in pairs}
    return refs,pred,calibrations,{'fixture':True},setup


class PaperCalibrationTests(unittest.TestCase):
    def test_setup_matches_paper_grid_and_requested_short_comparisons(self):
        setup=setup_fixture()
        p,c=setup['parameters'],setup['controls']
        self.assertEqual((c['simulation_duration'],c['evaluation_duration']),(200.,200.))
        self.assertEqual((c['scenario_count'],c['tuple_count'],c['repetitions']),(5,5,5))
        self.assertEqual(c['breadths'],[10,20,30,40])
        self.assertEqual(c['depths'],[3,5,7,9])
        self.assertEqual([p[f'alpha_{i}'] for i in range(1,8)],[10.,2000.,1000.,10.,20.,.1,10.])
        self.assertEqual((p['zeta_small'],p['beta'],p['controller_capacity']),(32,10,(8,3)))
        self.assertEqual((p['sr_ap_prop'],p['fixed_cca_dbm'],p['python_radio_model']),(.5,-81.,'ns3_matched'))
        for framework,target in (('rapsova',(8,3)),('sr',38)):
            params=paper.calibration_parameters(setup,framework,target,20,7)
            self.assertEqual((params['calibration']['beta_1'],params['calibration']['beta_2']),(20,7))
            self.assertEqual(params['calibration']['parameter_pairs'],[[10.,10.]])
            if framework=='rapsova':
                self.assertEqual((params['calibration']['beta_3'],params['calibration']['beta_4']),(20,40))
            else:
                self.assertEqual(params['calibration']['Q'],p['sr_upload_frequency'])

    def test_sobol_horizons_use_ceiling_mean_and_exhaustion_uses_maximum(self):
        setup=setup_fixture()
        scenario=tiny_scenario()
        short=deepcopy(scenario)
        short['decision_times_dict']={t:ids for t,ids in short['decision_times_dict'].items() if t<=.02}
        records=[{'scenario':scenario}]+[{'scenario':short} for _ in range(4)]
        design=paper.build_design(records,setup)
        self.assertEqual(design['lengths'][2,2],2)  # ceil((2+1+1+1+1)/5)
        self.assertEqual(design['lengths'][38],2)   # ceil((3+1+1+1+1)/5)
        local=paper.scenario_design(scenario,design,200.)
        start,stop=local['slices'][38]
        np.testing.assert_array_equal(local['normalized'][:,stop-1],np.ones(5))
        np.testing.assert_array_equal(local['normalized'][:,start:stop-1],
                                      design['normalized'][:,slice(*design['slices'][38])])
        self.assertEqual(len({paper.seed_for(setup,stage,s,t,r) for stage in (2,3)
                               for s in range(5) for t in range(5) for r in range(5)}),250)

    def test_tiny_real_and_prediction_workflow_reuses_completed_caches(self):
        setup=setup_fixture()
        scenario=tiny_scenario()
        scenario['simulation_params']['sr_upload_frequency']=4
        scenario['sr_aggregation_round_times']=[.04]
        scenario['stopping_time']=.06
        setup['parameters']=deepcopy(scenario['simulation_params'])
        c=setup['controls']
        c.update(simulation_duration=.06,evaluation_duration=.06,scenario_count=1,tuple_count=1,repetitions=1,
                 breadths=[1],depths=[5])
        c['sr_options'].update(history_length=3,episode_length=1,
            agent_config={'architecture':'DQA','hidden_sizes':(4,),'batch_size':2,'replay_capacity':4})
        records=[dict(index=0,seed=42,scenario=scenario,path='fixture.pkl')]
        design=paper.build_design(records,setup)
        original=pickle.dumps(scenario)
        fits={(1,5):{key:dict(Xi=np.zeros((4,4)),Sigma=np.zeros((4,4)),status='complete',error='') for key in design['classes']}}
        with TemporaryDirectory() as folder:
            real=paper.simulate_references(records,design,setup,Path(folder)/'real',progress=False)
            self.assertEqual(real[0,0,0]['training_end_time'],.06)
            with patch('experiment_analysis.sequence_experiment._train',side_effect=AssertionError('Use cache')):
                again=paper.simulate_references(records,design,setup,Path(folder)/'real',progress=False)
            self.assertEqual(real[0,0,0]['seed'],again[0,0,0]['seed'])
            predicted=paper.predict_comparisons(records,design,fits,setup,Path(folder)/'pred',progress=False)
            self.assertTrue(all(row['status']=='complete' for row in predicted[(1,5),(0,0,0)].values()),predicted)
            with patch.object(paper,'Predict',side_effect=AssertionError('Use prediction cache')):
                repeated=paper.predict_comparisons(records,design,fits,setup,Path(folder)/'pred',progress=False)
            self.assertEqual(predicted,repeated)
        self.assertEqual(pickle.dumps(scenario),original)

    def test_grid_keeps_sigma_all_classes_and_explicit_failures(self):
        setup=setup_fixture()
        setup['controls'].update(breadths=[10],depths=[3])
        def fit(path,**options):
            params=json.loads(Path(path).read_text(encoding='utf-8'))
            calibration=params['calibration']
            self.assertEqual((calibration['beta_1'],calibration['beta_2']),(10,3))
            key=tuple(calibration['classes'][0]) if 'classes' in calibration else calibration['channels'][0]
            if key==(8,3):
                raise ValueError('Synthetic identifiable-fit failure')
            return {key:dict(Xi=np.eye(4),Sigma=2*np.eye(4),output_directory='fixture')}
        with (TemporaryDirectory() as folder,
              patch.object(paper.rapsova,'run_calibration',side_effect=fit) as rap,
              patch.object(paper.sr,'run_calibration',side_effect=fit) as spatial):
            calibrated=paper.calibrate_grid(setup,folder,progress=False)
        self.assertEqual(rap.call_count,14)
        self.assertEqual(spatial.call_count,4)
        self.assertEqual(calibrated[10,3][8,3]['status'],'calibration failed')
        np.testing.assert_array_equal(calibrated[10,3][38]['Sigma'],2*np.eye(4))

    def test_component_error_uses_all_repetitions_and_reports_zero_or_failed_values(self):
        args=figure_fixture()
        figures=paper.figure_data(*args)
        self.assertEqual(list(figures),[f'figure_5_{i}' for i in range(1,5)])
        for data in figures.values():
            self.assertEqual(data['comparison_count'],125)
            self.assertEqual(data['rmspe_percent'].shape,(2,4,4))
            np.testing.assert_allclose(data['rmspe_percent'],10.)
            np.testing.assert_array_equal(data['valid_pair_counts'],125*np.ones((2,4,4)))
        self.assertEqual(figures['figure_5_4']['reference_values'][0,0],200.)
        self.assertEqual(figures['figure_5_4']['observed_reference_values'][0,0],100.)
        refs,pred,_,_,_=args
        refs[0,0,0]['rapsova_class_metrics'][4,2]['total_overhead_bytes']=0.
        pred[(10,3),(0,0,1)][4,2]['metrics']=(np.nan,2.2)
        data=paper.figure_data(*args)['figure_5_1']
        self.assertEqual(data['zero_reference_counts'][0],1)
        self.assertEqual(data['valid_pair_counts'][0,0,0],124)
        self.assertTrue(np.isnan(data['rmspe_percent'][0,0,0]))
        self.assertAlmostEqual(data['rmspe_percent'][1,0,0],10.)

    def test_best_model_export_covers_all_available_classes_and_preserves_undefined_entries(self):
        args=figure_fixture()
        summaries=paper.error_data(*args)
        for row in summaries[8,3]['records'].values():
            row['Combined RMSPE (%)']=np.nan
        with TemporaryDirectory() as folder:
            path=Path(folder)/'registry.json'
            old=np.eye(4).tolist()
            path.write_text(json.dumps({'(8, 3)':old}),encoding='utf-8')
            selected=paper.export_best(summaries,path)
            saved=json.loads(path.read_text(encoding='utf-8'))
            metadata_path=path.with_name('registry_metadata.json')
            metadata=json.loads(metadata_path.read_text(encoding='utf-8'))
        self.assertEqual(len(selected),3)
        self.assertEqual(saved['(8, 3)'],old)
        self.assertTrue({'(4, 2)','(5, 3)','38'}.issubset(saved))
        self.assertEqual(set(metadata), {'(4, 2)','(5, 3)','38'})
        for key, row in metadata.items():
            self.assertEqual((row['breadth'],row['depth']), (10,3))
            self.assertAlmostEqual(row['combined_rmspe_percent'],10.)
            self.assertEqual(row['Xi'],saved[key])
            np.testing.assert_array_equal(row['Sigma'],np.eye(4))
            self.assertEqual(row['comparison_count'],125)

    def test_notebook_is_unexecuted_and_plots_use_local_style_dictionaries_and_tight_exports(self):
        notebook=json.loads((ROOT/'Experiment 5/Experiment_5.ipynb').read_text(encoding='utf-8'))
        codes={c['id']:''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code'}
        for cell in notebook['cells']:
            if cell['cell_type']=='code':
                ast.parse(''.join(cell['source']))
                self.assertIsNone(cell['execution_count'])
                self.assertEqual(cell['outputs'],[])
        scope={}
        exec(codes['exp5-controls'],scope)
        self.assertEqual([scope[k] for k in ('SIMULATION_DURATION','EVALUATION_DURATION')],[200.,200.])
        self.assertEqual([scope[k] for k in ('N_SCENARIOS','N_SOBOL_TUPLES','N_REPETITIONS')],[5,5,5])
        figures=paper.figure_data(*figure_fixture())
        scope.update(np=np,plt=plt,EXPERIMENT_DIR=ROOT/'tmp',**figures)
        with patch.object(plt,'show'),patch.object(Figure,'savefig') as save:
            for index in range(1,5):
                source=codes[f'exp5-figure-{index}-plot']
                self.assertIn('STYLE =',source)
                exec(compile(source,'paper_heatmap','exec'),scope)
                figure=scope['figure']
                self.assertEqual(len(figure.axes),4)  # Two panels plus their color legends.
                self.assertTrue(all(ax.get_ylabel()=='RMSPE (%)' for ax in figure.axes[2:]))
                self.assertEqual(save.call_args.args[0].name,f'figure_5_{index}.pdf')
                self.assertEqual(save.call_args.kwargs,{'bbox_inches':'tight','pad_inches':0})
                plt.close(figure)

    def test_residual_covariance_is_seeded_and_optional(self):
        args=(np.zeros((4,4)),[1.,0.,0.,0.],5)
        base=Predict(*args,seed=42,protocol='rewards')
        covariance=np.diag([.01,.01,.01,4.])
        first=Predict(*args,seed=42,residual_covariance=covariance,protocol='rewards')
        again=Predict(*args,seed=42,residual_covariance=covariance,protocol='rewards')
        np.testing.assert_array_equal(first['paths'],again['paths'])
        self.assertNotEqual(first['paths'][0,0],base['paths'][0,0])
        np.testing.assert_array_equal(Predict(*args,seed=42,residual_covariance=np.zeros((4,4)),protocol='rewards')['paths'],base['paths'])
        for invalid in (np.eye(3),np.diag([1.,1.,1.,-1.]),np.ones((4,4))*np.nan):
            with self.assertRaisesRegex(ValueError,'covariance'):
                Predict(*args,residual_covariance=invalid,protocol='rewards')


if __name__=='__main__':
    unittest.main()
