"""Synthetic 50-patient FOUR-model analysis, including native NIfTI, plots, tables."""
import unittest,tempfile,sys
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from result_io import read,write
from analyze_project import analyze_models,MODELS
from lesion_analysis import compute_metrics

class EndToEndAnalysisTests(unittest.TestCase):
    def test_all_four_analysis_artifacts_from_saved_predictions(self):
        split=read(ROOT/'reference_split.json')
        with tempfile.TemporaryDirectory()as temp:
            t=Path(temp);data=t/'data';(data/'cases').mkdir(parents=True);write(data/'split.json',split);results=t/'results'
            rows={m:[]for m in MODELS}
            for i,cid in enumerate(split['test']):
                truth=np.zeros((12,12,12),np.uint8);truth[2,2,2]=1;truth[7:9,7:9,7:9]=1;image=np.ones((2,12,12,12),np.float32)
                np.savez(data/'cases'/f'{cid}.npz',image=image,mask=truth,affine=np.eye(4),original_mask=truth,original_mask_affine=np.eye(4))
                for j,m in enumerate(MODELS):
                    pred=truth.copy()
                    if (i+j)%4==0:pred[2,2,2]=0
                    if (i+j)%7==0:pred[10,2,2]=1
                    path=results/'evaluations/test'/m/'predictions'/f'{cid}_native_prediction.nii.gz';path.parent.mkdir(parents=True,exist_ok=True)
                    nib.save(nib.Nifti1Image(pred,np.eye(4)),path);r,_=compute_metrics(pred,truth,np.eye(4))
                    rows[m].append(dict(case_id=cid,**r,inference_seconds=0.,gpu_peak_allocated_gib=0.,gpu_peak_reserved_gib=0.))
            for m in MODELS:
                folder=results/'evaluations/test'/m;pd.DataFrame(rows[m]).to_csv(folder/'native_per_case.csv',index=False)
                write(folder/'efficiency_profile.json',dict(parameters=2193675,arithmetic_gflops_fma2=113.5))
                run=results/'runs'/m;write(run/'config.json',dict(settings=dict(precision='bf16')))
                write(run/'completed.json',dict(best_step=33500,training_peak_allocated_gib=0.,training_peak_reserved_gib=0.))
                val=results/'evaluations/val'/m/'native_per_case.csv';val.parent.mkdir(parents=True,exist_ok=True)
                pd.DataFrame(dict(case_id=split['val'],dice=[.7]*25)).to_csv(val,index=False)
            out=t/'analysis';analyze_models(data,results,out)
            self.assertEqual(read(out/'STATUS.json')['prediction_pairs_recomputed'],200)
            for name in ['main_comparison.csv','paired_statistics.csv','decoder_size_F1_paired_intervals.csv','case_cohort_metrics.csv','failure_details.csv','REPORT.html','quality_and_size.png']:
                self.assertTrue((out/name).is_file(),name)
            table=pd.read_csv(out/'main_comparison.csv');self.assertEqual(set(table.model),set(MODELS));self.assertTrue(table.parameters.notna().all())
            self.assertTrue(bool(list(out.glob('overlay_small*'))))

if __name__=='__main__':unittest.main()
