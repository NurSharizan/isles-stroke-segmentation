import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from common import write_json,read_json,write_csv,sha
from finetune_utils import METHODS,ARMS,receipt
from finetune_eval import evaluate_method
from finetune_analysis import analyze
from finetune_protocol import freeze


class FakeModel:
    def __init__(self):self.input_channels=2


class EvaluationTests(unittest.TestCase):
    def test_metrics_reports_all_five_methods_native_geometry_and_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);data=root/'data';out=root/'out';(data/'cases').mkdir(parents=True)
            ids=['v1','v2'];config=dict(optimizer_steps=4,precision='bf16')
            protocol=dict(signature='study',val_ids=ids,test_ids=['t1'],config=config,smoke=False)
            record=dict(metadata_hashes={'split':'fixed'},cache_hashes={'v1':'one','v2':'two'})
            for i,cid in enumerate(ids):
                truth=np.zeros((8,8,8),np.uint8);truth[2:4,2:4,2:4]=1
                image=np.stack([truth.astype(np.float32),truth.astype(np.float32)])
                affine=np.diag([2.,2.,2.,1.]);np.savez(data/'cases'/(cid+'.npz'),image=image,mask=truth,affine=affine,
                    original_mask=truth,original_mask_affine=affine)
            baseline=out/'inputs/runs/L_DWI_ADC/best.pt';baseline.parent.mkdir(parents=True);baseline.write_bytes(b'source')
            efficient=dict(parameters=2193675,arithmetic_gflops_fma2=113.523480624)
            calls=[]
            def infer(model,image,precision):
                calls.append(1)
                return image[0]*2-1,dict(inference_seconds=.1,gpu_peak_allocated_gib=1.,gpu_peak_reserved_gib=1.2)
            def interrupt(model,image,precision):
                if len(calls)==1:raise RuntimeError('simulated interruption')
                return infer(model,image,precision)
            patches=[patch('finetune_eval.load_inference',return_value=FakeModel()),
                     patch('finetune_eval.warmup',return_value=None),patch('finetune_eval.profile',return_value=efficient),
                     patch('torch.cuda.synchronize',return_value=None),patch('finetune_eval.check_completed',return_value=None)]
            with patches[0],patches[1],patches[2],patches[3],patches[4]:
                with patch('finetune_eval.infer_margin',side_effect=interrupt):
                    with self.assertRaises(RuntimeError):evaluate_method(data,out,protocol,'baseline','val',record)
                self.assertEqual(len(calls),1)
                with patch('finetune_eval.infer_margin',side_effect=infer):
                    evaluate_method(data,out,protocol,'baseline','val',record)
                    self.assertEqual(len(calls),2)
                    # Changing record coverage from train+val to val-only preserves the patient fingerprint.
                    record['cache_hashes']['trainingcase']='extra'
                    evaluate_method(data,out,protocol,'baseline','val',record)
                    self.assertEqual(len(calls),2)
                    for arm in ARMS:
                        f=out/'runs'/arm;f.mkdir(parents=True);(f/'best.pt').write_bytes(arm.encode());(f/'last.pt').write_bytes(b'last')
                        (f/'sample_log.csv').write_text('identical')
                        done=dict(study_signature='study',steps=4,best_additional_step=0,best_sha256=sha(f/'best.pt'),
                            last_sha256=sha(f/'last.pt'),active_wall_seconds=1.,successful_update_seconds=.5,
                            training_peak_allocated_gib=2.,training_peak_reserved_gib=3.,skipped_updates=0,sample_log_sha256=sha(f/'sample_log.csv'))
                        write_json(f/'completed.json',done)
                        evaluate_method(data,out,protocol,arm,'val',record)
                        rows=pd.read_csv(out/'evaluations/val'/arm/'native_per_case.csv')
                        history=[]
                        for grid in ['native','prepared']:
                            target=f/'validation/step_4';target.mkdir(parents=True,exist_ok=True)
                            shutil.copy(out/'evaluations/val'/arm/(grid+'_per_case.csv'),target/(grid+'_per_case.csv'))
                        from common import METRICS
                        h=dict(step=4)
                        for grid in ['native','prepared']:
                            df=pd.read_csv(f/'validation/step_4'/(grid+'_per_case.csv'))
                            h.update({grid+'_'+k:df[k].mean() for k in METRICS})
                        write_csv(f/'validation_history.csv',[dict(h,step=0),h])
            # Create a local historical reference for independent baseline-reproduction checks.
            ref=root/'code';write_json(ref/'reference_split.json',{'val':ids})
            for grid in ['native','prepared']:
                dst=ref/'baseline_reference/val'/('L_DWI_ADC_'+grid+'.csv');dst.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy(out/'evaluations/val/baseline'/(grid+'_per_case.csv'),dst)
            with patch('finetune_analysis.ROOT',ref):analyze(out,protocol,'val')
            comparison=out/'evaluations/val/comparison';table=pd.read_csv(comparison/'method_summary.csv')
            self.assertEqual(len(table),10);self.assertTrue((table.dice==1.).all());self.assertTrue((table.hd95_mm==0.).all())
            self.assertTrue((table.hd95_mm_n_defined==2).all())
            native=pd.read_csv(out/'evaluations/val/baseline/native_per_case.csv')
            self.assertAlmostEqual(native.predicted_volume_ml.iloc[0],.064)
            self.assertEqual(set(pd.read_csv(comparison/'controlled_fixed_budget_effects.csv').factor),{'Learning rate','Dropout','Weight decay'})
            self.assertTrue((comparison/'REPORT.html').is_file());self.assertTrue((comparison/'validation_curves.png').is_file())
            self.assertEqual(read_json(comparison/'baseline_reproduction.json')['review_numerical_drift'],False)

    def test_freeze_requires_full_validation_and_freezes_checkpoint_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp);ids=['v'+str(i) for i in range(25)]
            protocol=dict(signature='sig',smoke=False,config={'optimizer_steps':4},test_ids=['t'+str(i) for i in range(50)],
                          condition_selection='validation native Dice')
            p=out/'inputs/runs/L_DWI_ADC/best.pt';p.parent.mkdir(parents=True);p.write_bytes(b'original')
            for arm in ARMS:
                d=out/'runs'/arm;d.mkdir(parents=True);(d/'best.pt').write_bytes(arm.encode());(d/'last.pt').write_bytes(b'last')
                (d/'sample_log.csv').write_text('identical')
                write_json(d/'completed.json',dict(study_signature='sig',steps=4,best_sha256=sha(d/'best.pt'),last_sha256=sha(d/'last.pt'),sample_log_sha256=sha(d/'sample_log.csv')))
            for method in METHODS:
                folder=out/'evaluations/val'/method
                identity=dict(study_signature='sig',ids=ids)
                receipt(folder,folder/'COMPLETE.json',identity,[])
            target=out/'evaluations/val/comparison/method_summary.csv'
            write_csv(target,[dict(method=m,grid='native',dice=.7+i*.01) for i,m in enumerate(METHODS)])
            with patch('finetune_protocol.verify_inputs',return_value={}):
                frozen=freeze(out,protocol);self.assertEqual(frozen['selected_method'],'D_lower_wd')
                self.assertEqual(frozen,freeze(out,protocol))
                (out/'runs/D_lower_wd/best.pt').write_bytes(b'tampered')
                with self.assertRaises(ValueError):freeze(out,protocol)
            protocol['smoke']=True
            with self.assertRaises(ValueError):freeze(out,protocol)


if __name__=='__main__':unittest.main()
