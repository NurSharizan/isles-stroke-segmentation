"""Synthetic25/50 table/report integration; no new MRI outcome claims."""
import tempfile,unittest,csv
from pathlib import Path
from unittest.mock import patch
import numpy as np
from common import ROOT,read_json,write_json,write_csv,aggregate,artifact_hashes,sha
from metrics import compute_metrics
from analysis import analyze
from validation_history import validation_history_row
import experiment,evaluation

class AnalysisTests(unittest.TestCase):
    def fixture(self,root):
        split=read_json(ROOT/'reference_split.json');p=dict(split=split,test_history='Synthetic QA; no new patient inference.',signature='synthetic',smoke=False)
        write_json(root/'profiles/L_DWI_ADC.json',dict(parameters=2193675,arithmetic_gflops_fma2=113.523480624))
        run=root/'runs/L_DWI_ADC'
        write_csv(run/'training_loss.csv',[dict(step=i,loss=1/i)for i in range(1,11)])
        write_csv(run/'validation_history.csv',[validation_history_row(i,dict(prepared=dict(dice=.5,lesion_f1=.4),native=dict(dice=.6,lesion_f1=.5)))for i in [500,1000]])
        write_json(run/'best_selection.json',dict(step=1000))
        for partition in ['val','test']:
            for method in ['C03_noaug','C04_aug']:
                folder=root/'evaluations'/partition/method;summary={}
                for grid in ['prepared','native']:
                    rows=[];lesions=[]
                    for i,cid in enumerate(split[partition]):
                        t=np.zeros((30,30,30),np.uint8)
                        if i!=0:t[3:5,3:5,3:5]=1
                        if i==2:t[20,20,20]=1
                        if i==3:t[2:27,2:27,2:27]=1
                        row,ls=compute_metrics(t,t,np.eye(4));row.update(case_id=cid,step=500,grid=grid,
                            inference_seconds=.01,network_inference_seconds=.009,native_postprocess_seconds=.001,
                            gpu_peak_allocated_gib=0.,gpu_peak_reserved_gib=0.,inference_fp32_retry_windows=0,network_windows=1)
                        rows.append(row);lesions.extend(dict(case_id=cid,step=500,grid=grid,**r)for r in ls)
                    write_csv(folder/f'{grid}_per_case.csv',rows);write_csv(folder/f'{grid}_per_lesion.csv',lesions);summary[grid]=aggregate(rows)
                write_json(folder/'summary.json',summary)
                write_json(folder/'COMPLETE.json',dict(study_signature='synthetic',ids=split[partition],summary=summary,selected_training_step=500,files=artifact_hashes(folder)))
            write_json(root/'evaluations'/partition/'COMPLETE.json',dict(study_signature='synthetic'))
        return p
    def test_all_metrics_paired_reports_cohorts_and_empty_sensitivity(self):
        import pandas as pd
        with tempfile.TemporaryDirectory()as t:
            root=Path(t);p=self.fixture(root)
            with patch('analysis.load',return_value=p):analyze(root)
            for part,n in [('val',25),('test',50)]:
                df=pd.read_csv(root/'analysis'/part/'native_comparison.csv');self.assertEqual(df.n_cases.tolist(),[n,n]);self.assertTrue((df.dice==1).all())
                paired=pd.read_csv(root/'analysis'/part/'paired_comparisons.csv');self.assertEqual(len(paired),10);self.assertTrue((paired.mean_delta==0).all())
                self.assertTrue((paired.loc[paired.grid=='native','p_holm_native_family5']==1).all())
                examples=read_json(root/'analysis'/part/'reference_cohorts.json')['examples'];self.assertTrue({'small_total_le1ml','multifocal','large_total_gt10ml'}<=set(examples))
                empty=pd.read_csv(root/'analysis'/part/'empty_reference_sensitivity.csv');self.assertEqual(len(empty),4);self.assertTrue((empty.false_positive_volume_ml==0).all())
            self.assertTrue((root/'analysis/REPORT.html').is_file());self.assertTrue((root/'analysis/efficiency_profile.json').is_file())
    def test_test_gate_precedes_opening_test_arrays(self):
        with patch('evaluation.load',return_value={'environment':{}}),patch('evaluation.configure'),patch('evaluation.environment',return_value={}),patch('evaluation.numerical_contract',return_value={}),patch('evaluation.freeze',side_effect=ValueError('not frozen')),patch('evaluation.verify_data')as opening:
            with self.assertRaises(ValueError):evaluation.evaluate_partition('synthetic_data','synthetic_out','test')
            opening.assert_not_called()
    def test_validation_freeze_tie_and_artifact_tamper(self):
        with tempfile.TemporaryDirectory()as t:
            root=Path(t);p=self.fixture(root);run=root/'runs/L_DWI_ADC';run.mkdir(parents=True,exist_ok=True);(run/'best.pt').write_bytes(b'synthetic checkpoint placeholder')
            write_json(run/'completed.json',dict(smoke=False,successful_optimizer_steps=45000,skipped_updates=0,fp32_retry_microbatches=0,best_checkpoint_sha256=sha(run/'best.pt'),best_step=500))
            write_json(root/'evaluations/val/control_reproduction.json',dict(review_required=False))
            with patch('experiment.load',return_value=p),patch('audit.training_audit',return_value={'status':'mocked training fixture'}),patch('experiment.torch_load',return_value=dict(step=500,config=dict(validation_ids=p['split']['val']))):
                frozen=experiment.freeze(root);self.assertEqual(frozen['selected_method'],'C03_noaug');self.assertEqual(len(frozen['ids']),50)
                self.assertEqual(experiment.freeze(root),frozen)
                with(root/'evaluations/val/C04_aug/native_per_case.csv').open('a')as f:f.write('tampered\n')
                with self.assertRaises(ValueError):experiment.freeze(root)
    def test_original_control_reproduction_and_drift_stop(self):
        import shutil,pandas as pd
        with tempfile.TemporaryDirectory()as t:
            root=Path(t);folder=root/'evaluations/val/C03_noaug';folder.mkdir(parents=True)
            for grid in ['native','prepared']:shutil.copyfile(ROOT/'baseline_reference/val'/f'{grid}_per_case.csv',folder/f'{grid}_per_case.csv')
            evaluation.control_reproduction(root,'val');self.assertFalse(read_json(root/'evaluations/val/control_reproduction.json')['review_required'])
            file=folder/'native_per_case.csv';df=pd.read_csv(file);df.loc[0,'dice']+=.1;df.to_csv(file,index=False)
            with self.assertRaises(ValueError):evaluation.control_reproduction(root,'val')

if __name__=='__main__':unittest.main()
