"""CPU regression checks using synthetic data, not patient data."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from augment import DEFAULT_CONFIG, PatchSampler, identity_parameters, resample_patch

class SamplerChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        (cls.root / 'cases').mkdir()
        cls.config = copy.deepcopy(DEFAULT_CONFIG)
        shape = (100, 100, 100)
        image = np.zeros((2,) + shape, dtype=np.float32)
        image[:, 10:90, 10:90, 10:90] = np.random.default_rng(0).normal(size=(2,80,80,80))
        mask = np.zeros(shape, dtype=np.uint8); mask[49:52,49:52,49:52] = 1
        cls.image, cls.mask = image, mask
        for cid, target in [('positive',mask), ('empty',np.zeros_like(mask))]:
            np.savez(cls.root/'cases'/f'{cid}.npz',image=image,mask=target,affine=np.eye(4))
        (cls.root/'split.json').write_text(json.dumps(dict(train=['positive','empty'],val=['heldout'],test=['test'])))
        (cls.root/'training_sampling_weights.json').write_text(json.dumps(dict(positive=1,empty=1)))

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_replay_exclusions_and_empty(self):
        s = PatchSampler(self.root,self.config,augment=True)
        s.counter = 4
        a = s.sample()
        resumed = PatchSampler(self.root,self.config,augment=True); resumed.counter=4
        b = resumed.sample()
        np.testing.assert_array_equal(a[0],b[0]); np.testing.assert_array_equal(a[1],b[1]); self.assertEqual(a[2],b[2])
        s = PatchSampler(self.root,self.config,exclude=['positive'])
        x,y,m=s.sample(); self.assertFalse(y.any()); self.assertEqual(m['sampling_mode'],'empty_target_foreground')
        with self.assertRaises(ValueError): s.load('heldout')
        with self.assertRaises(ValueError): PatchSampler(self.root,self.config,exclude=['heldout'])

    def test_controls_and_geometry(self):
        off = PatchSampler(self.root,self.config,augment=False)
        on = PatchSampler(self.root,self.config,augment=True)
        for _ in range(3):
            a,b=off.sample(),on.sample()
            self.assertEqual(a[2]['case_id'],b[2]['case_id'])
            self.assertEqual(a[2]['parameters'],identity_parameters())
            self.assertTrue(np.isin(b[1],[0,1]).all())
            self.assertGreaterEqual(b[2]['foreground_fraction'],.01)
        c=copy.deepcopy(self.config); c['sampling_probabilities']={'lesion':1.,'nonlesion_foreground':0.,'background':0.}
        s=PatchSampler(self.root,c,exclude=['empty'])
        self.assertTrue(s.sample()[1].any())
        p=identity_parameters()
        x,y,_=resample_patch(self.image,self.mask,[50.5]*3,p,np.random.default_rng(1),c)
        p['flip']=True
        xf,yf,_=resample_patch(self.image,self.mask,[50.5]*3,p,np.random.default_rng(1),c)
        np.testing.assert_array_equal(xf,x[:,::-1]); np.testing.assert_array_equal(yf,y[::-1])
        p=identity_parameters(); p.update(gain=[1.1,.9],shift=[.1,-.1],noise_std=.03)
        xi,yi,_=resample_patch(self.image,self.mask,[50.5]*3,p,np.random.default_rng(1),c)
        np.testing.assert_array_equal(yi,y); self.assertTrue((xi[x==0]==0).all())

if __name__=='__main__': unittest.main()
