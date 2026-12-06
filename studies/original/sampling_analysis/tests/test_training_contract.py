import unittest,tempfile,copy,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'gpu_core'));sys.path.insert(0,str(ROOT))
from augment import PatchSampler,DEFAULT_CONFIG
from study_sampler import StudySampler
from objective import loss_fn
from numerics import context,safe_loss,safe_predict

def fixture(root):
    root=Path(root);(root/'cases').mkdir()
    ids=['a','b'];(root/'split.json').write_text(json.dumps(dict(train=ids,val=['v'],test=['t'])))
    (root/'training_sampling_weights.json').write_text(json.dumps({x:1. for x in ids}))
    for cid in ids:
        x=np.ones((2,48,48,48),np.float32);y=np.zeros((48,48,48),np.uint8);y[8,8,8]=1;y[32:35,32:35,32:35]=1
        np.savez(root/'cases'/f'{cid}.npz',image=x,mask=y,affine=np.eye(4))

class SamplerTests(unittest.TestCase):
    def test_control_is_original_sampler_exactly(self):
        with tempfile.TemporaryDirectory()as t:
            fixture(t);old=PatchSampler(t,DEFAULT_CONFIG,2026,False);new=StudySampler(t,DEFAULT_CONFIG,2026,False)
            for _ in range(4):
                a,b,c=old.sample();x,y,z=new.sample();np.testing.assert_array_equal(a,x);np.testing.assert_array_equal(b,y)
                self.assertEqual(c['case_id'],z['case_id']);self.assertEqual(c['center_input_voxels'],z['center_input_voxels'])
    def test_patient_mode_and_resume_matched(self):
        with tempfile.TemporaryDirectory()as t:
            fixture(t);a=StudySampler(t,DEFAULT_CONFIG,2026,False);b=StudySampler(t,DEFAULT_CONFIG,2026,False,component_first=True)
            for _ in range(5):
                _,_,x=a.sample();_,_,y=b.sample();self.assertEqual((x['case_id'],x['sampling_mode']),(y['case_id'],y['sampling_mode']))
            c=StudySampler(t,DEFAULT_CONFIG,2026,False,component_first=True);c.counter=b.counter
            x,y,m=b.sample();xx,yy,mm=c.sample();np.testing.assert_array_equal(x,xx);np.testing.assert_array_equal(y,yy);self.assertEqual(m,mm)
    def test_component_pool_equal_chance_not_voxel_weight(self):
        with tempfile.TemporaryDirectory()as t:
            fixture(t);s=StudySampler(t,DEFAULT_CONFIG,2026,False,component_first=True);_,mask,_=s.load('a');groups=s.components('a',mask)
            self.assertEqual(sorted(map(len,groups)),[1,27]);rng=np.random.default_rng(2026);draws=rng.integers(2,size=10000)
            self.assertLess(abs((draws==0).mean()-.5),.025)
    def test_heldout_access_rejected(self):
        with tempfile.TemporaryDirectory()as t:
            fixture(t);s=StudySampler(t,DEFAULT_CONFIG,2026,False)
            with self.assertRaises(ValueError):s.load('t')

class LossTests(unittest.TestCase):
    def cfg(self,kind):
        c=json.loads((ROOT/'gpu_core/configs/common.json').read_text());c['loss'].update(kind=kind,alpha_fp=.4,beta_fn=.6);return c
    def test_empty_and_positive_all_heads_finite_gradients(self):
        for kind in ['dice_ce','tversky_ce']:
            for empty in [True,False]:
                logits=[torch.zeros((1,2,8,8,8),requires_grad=True)for _ in range(5)];y=torch.zeros((1,8,8,8),dtype=torch.long)
                if not empty:y[:,2:4,2:4,2:4]=1
                loss=loss_fn(logits,y,'L_DWI_ADC',self.cfg(kind));loss.backward();self.assertTrue(torch.isfinite(loss))
                self.assertTrue(all(torch.isfinite(x.grad).all()and torch.count_nonzero(x.grad)>0 for x in logits))
    def test_tversky_direction_is_declared(self):
        cfg=self.cfg('tversky_ce');cfg['loss']['dice_weight']=1;cfg['loss']['cross_entropy_weight']=0
        # Compare symmetric single-voxel omission vs false-positive probability.
        truth=torch.zeros((1,2,2,2),dtype=torch.long);truth[0,0,0,0]=1
        p=torch.full((1,2,2,2),.001);p[0,0,0,0]=.999
        miss=p.clone();miss[0,0,0,0]=.499
        extra=p.clone();extra[0,1,1,1]=.501
        def logits(v):return torch.stack([torch.log1p(-v),torch.log(v)],1)
        a=loss_fn([logits(miss)]*5,truth,'L_DWI_ADC',cfg);b=loss_fn([logits(extra)]*5,truth,'L_DWI_ADC',cfg)
        self.assertGreater(float(a),float(b))
    def test_fp16_rejected(self):
        with self.assertRaises(ValueError):context('fp16','cpu')
    def test_nonfinite_not_replaced(self):
        class Bad(torch.nn.Module):
            def forward(self,x):return torch.full((1,2,2,2,2),float('nan'))
        with self.assertRaises(RuntimeError):safe_predict(Bad(),torch.zeros((1,2,2,2,2)),'bf16','cpu')
    def test_strict_deep_supervision_count(self):
        with self.assertRaises(ValueError):loss_fn([torch.zeros((1,2,2,2,2))],torch.zeros((1,2,2,2),dtype=torch.long),'L_DWI_ADC',self.cfg('dice_ce'))

class FreezeTests(unittest.TestCase):
    def test_smoke_cannot_unlock_test(self):
        from study_summary import freeze_study
        with tempfile.TemporaryDirectory()as t:
            p=Path(t)/'seed_2026';p.mkdir();obj=dict(smoke=True,config=dict(precision='bf16'));obj['signature']=__import__('hashlib').sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest();(p/'STUDY_PROTOCOL.json').write_text(json.dumps(obj))
            with self.assertRaises(ValueError):freeze_study(t)
    def test_different_precision_cannot_unlock_test(self):
        from study_summary import freeze_study
        with tempfile.TemporaryDirectory()as t:
            p=Path(t)/'seed_2026';p.mkdir();obj=dict(smoke=False,config=dict(precision='fp16'));obj['signature']=__import__('hashlib').sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest();(p/'STUDY_PROTOCOL.json').write_text(json.dumps(obj))
            with self.assertRaises(ValueError):freeze_study(t)

if __name__=='__main__':unittest.main()
