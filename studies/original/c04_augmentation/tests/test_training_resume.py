"""Actual trainer interruption/resume test using a labelled toy CPU smoke, never patient results."""
import argparse
import copy
import tempfile
from pathlib import Path
from unittest.mock import patch
import unittest
import numpy as np
import torch
from common import ROOT,settings,read_json,write_json,torch_load
import train

class ToySampler:
    interrupt_at=None
    def __init__(self,*args,**kwargs):self.counter=0;self.ids=[c for c in read_json(ROOT/'reference_split.json')['train'] if c not in ['sub-strokecase0090','sub-strokecase0169']]
    def sample(self):
        if self.interrupt_at is not None and self.counter==self.interrupt_at:raise KeyboardInterrupt('Synthetic interruption')
        index=self.counter;self.counter+=1;rng=np.random.default_rng(index)
        image=rng.normal(size=(2,8,8,8)).astype(np.float32);mask=np.zeros((8,8,8),np.uint8);mask[2:5,2:5,2:5]=1
        return image,mask,dict(case_id=self.ids[index%len(self.ids)],draw_index=index,sampling_mode='synthetic',lesion_voxels=27,fallback=False,parameters={'synthetic':True})

class ToyFiveHeads(torch.nn.Module):
    def __init__(self):super().__init__();self.conv=torch.nn.Conv3d(2,2,1)
    def forward(self,x):
        y=self.conv(x);return [y]*5

class ResumeTests(unittest.TestCase):
    def test_resume_replays_unsaved_updates_and_matches_uninterrupted_weights(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);data=root/'data';data.mkdir();write_json(data/'split.json',read_json(ROOT/'reference_split.json'))
            config=copy.deepcopy(settings());config['checkpoint_interval']=2
            record=dict(partitions=['train','val'],test_arrays_opened=False,fingerprint='synthetic trainer fixture',metadata_hashes={})
            def args(out,resume=False):return argparse.Namespace(data=data,out=out,manifest=root/'manifest.json',variant='L_DWI_ADC',precision=None,smoke=True,device='cpu',resume=resume)
            with patch.object(train,'settings',return_value=config),patch.object(train,'check_record',return_value=record),patch.object(train,'PatchSampler',ToySampler),\
                 patch.object(train,'build_base',side_effect=lambda *a,**k:ToyFiveHeads()),\
                 patch.object(train,'validation',return_value={'prepared':{'dice':.5},'native':{'dice':.5}}):
                ToySampler.interrupt_at=None;train.run(args(root/'continuous'))
                ToySampler.interrupt_at=10
                with self.assertRaises(KeyboardInterrupt):train.run(args(root/'resumed'))
                saved=torch_load(root/'resumed/last.pt');self.assertEqual(saved['state']['step'],4)
                ToySampler.interrupt_at=None;train.run(args(root/'resumed',True))
            a=torch_load(root/'continuous/last.pt');b=torch_load(root/'resumed/last.pt')
            self.assertEqual(a['state']['step'],10);self.assertEqual(b['state']['step'],10);self.assertEqual(a['sampler_counter'],b['sampler_counter'])
            for name in a['model']:torch.testing.assert_close(a['model'][name],b['model'][name],atol=0,rtol=0)
            import pandas as pd
            rows=pd.read_csv(root/'resumed/training_loss.csv');self.assertEqual(rows.step.tolist(),list(range(1,11)))
            self.assertFalse((root/'resumed/RUNNING.lock').exists())

if __name__=='__main__':unittest.main()
