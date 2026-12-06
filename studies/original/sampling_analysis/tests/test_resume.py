"""Actual optimizer/RNG checkpoint replay with stochastic tiny network, CPU only."""
import unittest,tempfile,sys,copy
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'gpu_core'))
import finetune_train as train
from common import read_json,torch_load

class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__();self.conv=torch.nn.Conv3d(2,2,1);self.drop=torch.nn.Dropout3d(.2);self.outside_block_checkpointing=True
    def forward(self,x):
        v=self.conv(self.drop(x));return[v]*5

class Sampler:
    def __init__(self,*args,**kwargs):self.ids=['a'];self.counter=0
    def sample(self):
        rng=np.random.default_rng(2026+self.counter);x=rng.normal(size=(2,4,4,4)).astype(np.float32);y=(rng.random((4,4,4))>.9).astype(np.uint8)
        meta=dict(draw_index=self.counter,case_id='a',sampling_mode='lesion',lesion_voxels=int(y.sum()),fallback=False,center_input_voxels=[1,1,1],parameters={})
        self.counter+=1;return x,y,meta

class ResumeTests(unittest.TestCase):
    def test_interruption_resume_matches_uninterrupted_weights_and_optimizer(self):
        cfg=read_json(ROOT/'gpu_core/configs/common.json');cfg.update(optimizer_steps=3,validation_interval=3,checkpoint_interval=1,precision='bf16');cfg['loss']['kind']='dice_ce';cfg['augmentation']={}
        arm='S0_control';condition=dict(learning_rate=1e-5,weight_decay=.08,dropout=0.,loss='dice_ce',augmentation=False,component_first=False)
        protocol=dict(config=cfg,arms={arm:condition},signature='test-signature',baseline=dict(checkpoint_sha256='fixed',selected_step=33500),seed=2026,
            sampler_start_counter=0,excluded_train_ids=[],train_ids=['a'],val_ids=['v'],smoke=True)
        initial=dict(prepared=dict(dice=.9),native=dict(dice=.9))
        def load(*args,**kwargs):return Tiny()
        def val(*args,**kwargs):return initial
        with tempfile.TemporaryDirectory()as t,patch.object(train,'load_base',load),patch.object(train,'StudySampler',Sampler),patch.object(train,'validation',val):
            a=Path(t)/'continuous';b=Path(t)/'resumed'
            train.run_arm('unused',a,protocol,arm,initial,device='cpu')
            train.run_arm('unused',b,protocol,arm,initial,device='cpu',step_limit=1)
            train.run_arm('unused',b,protocol,arm,initial,device='cpu')
            x=torch_load(a/'runs'/arm/'last.pt');y=torch_load(b/'runs'/arm/'last.pt')
            self.assertEqual(x['sampler_counter'],6);self.assertEqual(y['sampler_counter'],6)
            for name in x['model']:self.assertTrue(torch.equal(x['model'][name],y['model'][name]),name)
            for key in x['optimizer']['state']:
                for field in x['optimizer']['state'][key]:
                    self.assertTrue(torch.equal(x['optimizer']['state'][key][field],y['optimizer']['state'][key][field]))
            self.assertEqual((a/'runs'/arm/'sample_log.csv').read_bytes(),(b/'runs'/arm/'sample_log.csv').read_bytes())
            self.assertEqual(read_json(b/'runs'/arm/'completed.json')['best_additional_step'],0)

if __name__=='__main__':unittest.main()
