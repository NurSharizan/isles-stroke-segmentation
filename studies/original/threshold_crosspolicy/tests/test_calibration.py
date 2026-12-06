import sys,tempfile,csv,unittest,json
from pathlib import Path
import numpy as np
from scipy.special import expit
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from calibration_math import probability_mean,two_recipes,threshold
from probability_ops import flip_image,unflip_margin,combine_on_grids
from selection import eligibility,pareto_indices
from study_utils import METHODS,BASELINE,receipt,existing,atomic_array
from common import read_json,write_json
from metrics import compute_metrics

class ProbabilityTests(unittest.TestCase):
    def test_ten_fixed_settings(self):
        self.assertEqual(len(METHODS),10);self.assertEqual(METHODS[BASELINE]['threshold'],.5)
        for recipe in ['N_TTA','CrossPolicy_TTA']:self.assertEqual([x['threshold']for x in METHODS.values()if x['recipe']==recipe],[.4,.45,.5,.55,.6])
    def test_flip_restoration_both_channels(self):
        x=np.arange(2*4*5*6).reshape(2,4,5,6)
        np.testing.assert_array_equal(flip_image(flip_image(x)),x);np.testing.assert_array_equal(unflip_margin(x[0]),np.flip(x[0],0))
    def test_cross_policy_averages_probabilities_not_weights_or_logits(self):
        margins={k:np.full((3,3,3),v,np.float32)for k,v in zip(['N_original','N_flip','C_original','C_flip'],[-4,0,1,6])}
        r=two_recipes(margins,np.eye(4),(3,3,3),np.eye(4));expected=np.mean(expit(np.array([-4.,0.,1.,6.])))
        self.assertAlmostEqual(float(r['native']['CrossPolicy_TTA'][1,1,1]),expected,places=14)
        self.assertNotAlmostEqual(expected,float(expit(np.mean([-4.,0.,1.,6.]))),places=3)
    def test_native_remap_before_sigmoid(self):
        m=np.array([10.,-2.],np.float32).reshape(2,1,1);a=np.eye(4);a[0,3]=.5
        result=two_recipes({k:m for k in ['N_original','N_flip','C_original','C_flip']},np.eye(4),(1,1,1),a)
        self.assertAlmostEqual(float(result['native']['N_TTA'][0,0,0]),float(expit(4)),places=14)
        self.assertGreater(abs(float(expit(4))-(float(expit(10))+float(expit(-2)))/2),.3)
    def test_threshold_ties_and_float64_preservation(self):
        m=np.full((1,1,1),1e-8,np.float32);p=probability_mean([m,m])
        self.assertEqual(p.dtype,np.float64);self.assertEqual(int(threshold(p,.5).sum()),1)
        self.assertEqual(int(threshold(np.full((1,1,1),.5),.5).sum()),0)
        with tempfile.TemporaryDirectory()as t:
            f=Path(t)/'p.npy';atomic_array(f,p);q=np.load(f,allow_pickle=False);np.testing.assert_array_equal(p,q)
    def test_control_decisions_match_previous_TTA_evaluator(self):
        rng=np.random.default_rng(2026);a=rng.normal(size=(8,7,6)).astype(np.float32);b=rng.normal(size=(8,7,6)).astype(np.float32)
        margins=dict(N_original=a,N_flip=b,C_original=-a,C_flip=-b)
        old=combine_on_grids([a,b],np.eye(4),a.shape,np.eye(4));new=two_recipes(margins,np.eye(4),a.shape,np.eye(4))
        for grid in ['native','prepared']:np.testing.assert_array_equal(old[grid][1],threshold(new[grid]['N_TTA'],.5))
    def test_monotonic_masks(self):
        p=np.random.default_rng(1).random((8,8,8));masks=[threshold(p,t)for t in [.4,.45,.5,.55,.6]]
        self.assertTrue(all(np.all(b<=a)for a,b in zip(masks,masks[1:])))
    def test_invalid_probability_rejected(self):
        for value in [np.nan,np.inf,-.01,1.01]:
            with self.assertRaises(ValueError):threshold(np.full((2,2,2),value),.5)

class SelectionTests(unittest.TestCase):
    def base(self):return dict(dice=.78,lesion_f1=.69,avd_ml=5.,ald=5.,hd95_mm=12.,hd95_n_defined=25,small_micro_recall=.5,positive_patient_dice=.77,empty_FP_volume_ml=0.)
    def test_dice_improvement_cannot_override_worse_F1(self):
        b=self.base();c=dict(b,dice=.82,lesion_f1=.68);ok,reasons=eligibility(c,b);self.assertFalse(ok);self.assertIn('lesion_f1 decreased',reasons)
    def test_hd95_missingness_not_rewarded(self):
        b=self.base();c=dict(b,dice=.82,hd95_mm=8.,hd95_n_defined=24);self.assertFalse(eligibility(c,b)[0])
    def test_empty_case_and_positive_patients_protected(self):
        b=self.base()
        for c in [dict(b,empty_FP_volume_ml=.008),dict(b,positive_patient_dice=.76),dict(b,small_micro_recall=.49)]:self.assertFalse(eligibility(c,b)[0])
    def test_true_no_worse_improvement_eligible(self):
        b=self.base();self.assertTrue(eligibility(dict(b,dice=.80,lesion_f1=.70,hd95_mm=11.),b)[0])
    def test_Pareto_does_not_hide_tradeoff(self):
        b=self.base();c=dict(b,dice=.80,lesion_f1=.65);d=dict(b,dice=.77)
        self.assertEqual(pareto_indices([b,c,d]),[True,True,False])

class IntegrityTests(unittest.TestCase):
    def test_cache_tampering_detected(self):
        with tempfile.TemporaryDirectory()as t:
            root=Path(t);f=root/'p.npy';atomic_array(f,np.ones((2,2,2)));identity=dict(case_id='x',precision='bf16')
            receipt(root,root/'COMPLETE.json',identity,[f]);self.assertIsNotNone(existing(root,root/'COMPLETE.json',identity));f.write_bytes(b'changed')
            with self.assertRaises(ValueError):existing(root,root/'COMPLETE.json',identity)
    def test_incompatible_cache_identity_rejected(self):
        with tempfile.TemporaryDirectory()as t:
            root=Path(t);receipt(root,root/'COMPLETE.json',dict(threshold=.5),[])
            with self.assertRaises(ValueError):existing(root,root/'COMPLETE.json',dict(threshold=.4))
    def test_smoke_cannot_freeze_test(self):
        from study_protocol import freeze
        with tempfile.TemporaryDirectory()as t:
            with self.assertRaises(ValueError):freeze(t,dict(smoke=True))
    def test_fixed_precision_guard(self):
        from numerics import context,safe_predict
        with self.assertRaises(ValueError):context('fp16','cpu')
        import torch
        class Bad(torch.nn.Module):
            def forward(self,x):return torch.full((1,2,2,2,2),float('nan'))
        with self.assertRaises(RuntimeError):safe_predict(Bad(),torch.zeros((1,2,2,2,2)),'bf16','cpu')
    def test_empty_and_physical_HD95(self):
        t=np.zeros((5,5,5),np.uint8);p=t.copy();t[1,1,1]=1;p[2,1,1]=1
        m,_=compute_metrics(p,t,np.diag([2.,3.,4.,1.]));self.assertEqual(m['hd95_mm'],2.)
        m,_=compute_metrics(np.zeros_like(t),t,np.eye(4));self.assertTrue(np.isnan(m['hd95_mm']))

if __name__=='__main__':unittest.main()
