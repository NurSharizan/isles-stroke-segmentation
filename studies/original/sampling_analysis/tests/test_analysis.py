import unittest,tempfile,zipfile,json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from lesion_analysis import component_analysis,pool_counts,size_bin,compute_metrics
from statistics_tools import paired,holm
from result_io import materialize,write,read,frame

class LesionTests(unittest.TestCase):
    def test_size_boundaries(self):
        self.assertIn('very_small',size_bin(.099));self.assertIn('0.1_to_1',size_bin(.1));self.assertIn('0.1_to_1',size_bin(1.))
        self.assertIn('gt1_to_5',size_bin(5.));self.assertIn('gt5',size_bin(5.001))

    def test_false_positive_size_attribution(self):
        t=np.zeros((20,20,20),np.uint8);t[1,1,1]=1;t[8:13,8:13,8:13]=1;p=t.copy();p[18,18,18]=1
        rows,c=component_analysis(p,t,np.eye(4));small=next(r for r in c if r['size_bin']=='small_le1ml')
        self.assertEqual((small['tp'],small['fn'],small['fp']),(2,0,1));self.assertAlmostEqual(pool_counts([small])['size_attributed_f1'],.8)
        self.assertEqual(sum(r['kind']=='unmatched_prediction'for r in rows),1)

    def test_do_not_create_false_positive_by_filtering_large_truth(self):
        t=np.zeros((16,16,16),np.uint8);t[1,1,1]=1;t[5:11,5:11,5:11]=1
        p=t.copy();a=np.diag([2.,2.,2.,1.])
        _,c=component_analysis(p,t,a)
        small=next(r for r in c if r['size_bin']=='small_le1ml');self.assertEqual(small['tp'],1);self.assertEqual(small['fp'],0)

    def test_merge_uses_any_overlap_not_one_to_one(self):
        t=np.zeros((10,10,10),np.uint8);t[2,2,2]=1;t[2,2,6]=1;p=t.copy();p[2,2,2:7]=1
        rows,c=component_analysis(p,t,np.eye(4));refs=[r for r in rows if r['kind']=='reference']
        self.assertEqual(sum(r['detected']for r in refs),2);self.assertTrue(all(r['merged_prediction']for r in refs))
        self.assertEqual(pool_counts([next(r for r in c if r['size_bin']=='small_le1ml')])['fp'],0)

    def test_missing_small_lesion(self):
        t=np.zeros((10,10,10),np.uint8);t[2,2,2]=1
        rows,c=component_analysis(np.zeros_like(t),t,np.eye(4));small=next(r for r in c if r['size_bin']=='small_le1ml')
        self.assertEqual(small['fn'],1);self.assertEqual(pool_counts([small])['size_attributed_f1'],0)
        self.assertTrue(np.isnan(rows[0]['matched_union_dice']))

    def test_physical_hd95_and_empties(self):
        t=np.zeros((8,8,8),np.uint8);p=t.copy();t[2,2,2]=1;p[3,2,2]=1
        r,_=compute_metrics(p,t,np.diag([2.,3.,4.,1.]));self.assertAlmostEqual(r['hd95_mm'],2.)
        r,_=compute_metrics(np.zeros_like(t),t,np.eye(4));self.assertTrue(np.isnan(r['hd95_mm']));self.assertEqual(r['hd95_status'],'one_empty')
        r,_=compute_metrics(np.zeros_like(t),np.zeros_like(t),np.eye(4));self.assertEqual(r['dice'],1);self.assertEqual(r['hd95_mm'],0)

    def test_invalid_mask_rejected(self):
        with self.assertRaises(ValueError):component_analysis(np.ones((2,2,2))*.5,np.zeros((2,2,2)),np.eye(4))

class StatisticsTests(unittest.TestCase):
    def test_identical(self):
        r=paired([.1,.3,.8],[.1,.3,.8],n_boot=100);self.assertEqual(r['p_wilcoxon'],1);self.assertEqual(r['ties'],3);self.assertEqual(r['ci_low'],0)
    def test_pairing_and_nan(self):
        r=paired([.3,.4,np.nan],[.1,.2,.8],n_boot=100);self.assertEqual(r['n_pairs'],2);self.assertAlmostEqual(r['mean_delta'],.2);self.assertAlmostEqual(r['ci_high'],.2)
    def test_holm(self):np.testing.assert_allclose(holm([.01,.04,.03]),[.03,.06,.06])
    def test_seed_reproducibility(self):self.assertEqual(paired([1,2,3],[1,1,1],n_boot=100),paired([1,2,3],[1,1,1],n_boot=100))

class InputTests(unittest.TestCase):
    def test_duplicate_patient_rejected(self):
        with tempfile.TemporaryDirectory()as t:
            p=Path(t)/'x.csv';pd.DataFrame(dict(case_id=['x','x'],dice=[1,0])).to_csv(p,index=False)
            with self.assertRaises(ValueError):frame(p,['x'])
    def test_zip_traversal_and_conflicts(self):
        with tempfile.TemporaryDirectory()as t:
            t=Path(t);z=t/'a.zip'
            with zipfile.ZipFile(z,'w')as f:f.writestr('../outside.json','bad');f.writestr('folder/evaluations/val/a/native_per_case.csv','case_id,dice\nx,1\n')
            dest=materialize(z,t/'cache');self.assertFalse((t/'outside.json').exists());self.assertTrue((dest/'evaluations/val/a/native_per_case.csv').exists())
            with zipfile.ZipFile(t/'b.zip','w')as f:f.writestr('folder/evaluations/val/a/native_per_case.csv','changed')
            with self.assertRaises(ValueError):materialize(t,t/'cache2')

    def test_empty_sensitivity_preserves_recorded_selection(self):
        from analyze_project import analyze_empty
        ids=read(ROOT/'reference_split.json')['val'];empty='sub-strokecase0151'
        with tempfile.TemporaryDirectory()as t:
            t=Path(t);source=t/'study';arm=source/'runs'/'B_lower_lr';arm.mkdir(parents=True)
            pd.DataFrame(dict(step=[0,1000])).to_csv(arm/'validation_history.csv',index=False);write(arm/'completed.json',dict(best_additional_step=0))
            for grid in ['native','prepared']:
                for step in [0,1000]:
                    path=(source/'evaluations/val/baseline'if step==0 else arm/'validation/step_1000')/(grid+'_per_case.csv');path.parent.mkdir(parents=True,exist_ok=True)
                    values=[dict(case_id=cid,dice=(1. if step==0 else 0.)if cid==empty else(.8 if step==0 else .81),target_voxels=0 if cid==empty else 10,
                        predicted_voxels=0 if step==0 and cid==empty else 2,predicted_volume_ml=0 if step==0 and cid==empty else .016,lesion_fp=0 if step==0 else 1)for cid in ids]
                    pd.DataFrame(values).to_csv(path,index=False)
            analyze_empty(source,t/'analysis','synthetic')
            r=pd.read_csv(t/'analysis/selection_sensitivity.csv');self.assertTrue(r.selection_changes_if_empty_excluded.all())
            self.assertEqual(read(arm/'completed.json')['best_additional_step'],0)

if __name__=='__main__':unittest.main()
