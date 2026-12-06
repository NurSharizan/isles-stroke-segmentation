import importlib.util
import unittest
import warnings
import numpy as np
from common import ROOT,aggregate
from metrics import compute_metrics
from portable import to_native

class MetricTests(unittest.TestCase):
    def setUp(self):
        self.zero=np.zeros((9,9,9),np.uint8);self.affine=np.eye(4)

    def test_identical_and_empty(self):
        a=self.zero.copy();a[2:4,2:4,2:4]=1
        for mask in [a,self.zero]:
            m,_=compute_metrics(mask,mask,self.affine)
            self.assertEqual(m['dice'],1);self.assertEqual(m['lesion_f1'],1)
            self.assertEqual(m['hd95_mm'],0);self.assertEqual(m['avd_ml'],0)

    def test_one_empty_is_explicit(self):
        a=self.zero.copy();a[2,2,2]=1
        for p,t in [(a,self.zero),(self.zero,a)]:
            m,_=compute_metrics(p,t,self.affine)
            self.assertEqual(m['dice'],0);self.assertEqual(m['lesion_f1'],0)
            self.assertTrue(np.isnan(m['hd95_mm']));self.assertEqual(m['hd95_status'],'one_empty')
            self.assertGreater(m['hd95_penalized_mm'],0)
        m,_=compute_metrics(self.zero,a,self.affine);s=aggregate([m])
        self.assertEqual(s['hd95_mm_n_defined'],0);self.assertEqual(s['one_empty_cases'],1)

    def test_component_matching(self):
        t=self.zero.copy();t[1,1,1]=1;t[5,5,5]=1
        p=self.zero.copy();p[1,1,1]=1;p[8,8,8]=1
        m,lesions=compute_metrics(p,t,self.affine)
        self.assertEqual((m['lesion_tp'],m['lesion_fp'],m['lesion_fn']),(1,1,1))
        self.assertEqual(m['lesion_f1'],.5);self.assertEqual(m['small_lesion_recall'],.5)
        self.assertEqual(len(lesions),2)

    def test_merged_prediction_matches_official_rule(self):
        t=self.zero.copy();t[1,4,4]=1;t[5,4,4]=1
        p=self.zero.copy();p[1:6,4,4]=1
        m,_=compute_metrics(p,t,self.affine)
        self.assertEqual(m['lesion_f1'],1);self.assertEqual(m['ald'],1)

    def test_26_connectivity_and_anisotropic_volume(self):
        t=self.zero.copy();t[1,1,1]=1;t[2,2,2]=1
        a=np.diag([2,3,4,1]);m,_=compute_metrics(self.zero,t,a)
        self.assertEqual(m['reference_lesions'],1);self.assertAlmostEqual(m['avd_ml'],.048)

    def test_hd95_physical_units_and_shear(self):
        t=self.zero.copy();t[3,3,3]=1;p=self.zero.copy();p[4,3,3]=1
        a=np.diag([2,3,4,1]);m,_=compute_metrics(p,t,a);self.assertAlmostEqual(m['hd95_mm'],2)
        p=self.zero.copy();p[3,4,3]=1;a=np.eye(4);a[:3,1]=[1,2,0]
        m,_=compute_metrics(p,t,a);self.assertAlmostEqual(m['hd95_mm'],np.sqrt(5))

    def test_grid_resampling_identity_and_outside(self):
        margin=np.full((5,5,5),-1.,np.float32);margin[2,2,2]=1
        np.testing.assert_array_equal(to_native(margin,np.eye(4),margin.shape,np.eye(4)),margin>0)
        a=np.eye(4);a[0,3]=100
        self.assertFalse(to_native(margin,np.eye(4),margin.shape,a).any())

    def test_invalid_labels(self):
        bad=self.zero.copy();bad[1,1,1]=2
        with self.assertRaises(ValueError):compute_metrics(bad,self.zero,self.affine)

    def test_official_isles_parity(self):
        try:import cc3d
        except ImportError:self.skipTest('Install connected-components-3d for official-reference parity test.')
        path=ROOT/'third_party/isles22/eval_utils_compat.py'
        spec=importlib.util.spec_from_file_location('official_isles_compat',path)
        official=importlib.util.module_from_spec(spec);spec.loader.exec_module(official)
        rng=np.random.default_rng(4)
        for index in range(15):
            t=(rng.random((8,8,8))<.015) if index>1 else np.zeros((8,8,8),bool)
            p=(rng.random((8,8,8))<.02) if index>0 else np.zeros((8,8,8),bool)
            a=np.diag([1.2,1.5,2,1]);m,_=compute_metrics(p,t,a)
            self.assertAlmostEqual(m['dice'],official.compute_dice(t,p))
            self.assertAlmostEqual(m['lesion_f1'],official.compute_lesion_f1_score(t,p))
            self.assertEqual(m['ald'],official.compute_absolute_lesion_difference(t,p))
            self.assertAlmostEqual(m['avd_ml'],official.compute_absolute_volume_difference(t,p,np.float64(.0036)))

if __name__=='__main__':unittest.main()

