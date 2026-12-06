"""Regression checks specific to the no-augmentation/no-duplicates follow-up."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from common import ROOT,read_json,write_json,settings
from augment import PatchSampler,identity_parameters
from finetune_protocol import create
from finetune_utils import rng_state,ARMS
from finetune_train import update,optimizer_for
from test_finetune import TinyModel,TinySampler,config

class NoAugTests(unittest.TestCase):
    def test_policy_matches_original_run_and_excludes_both_duplicates(self):
        ref=read_json(ROOT/'checkpoint_reference.json')['L_DWI_ADC'];c=settings()
        self.assertEqual(c,ref['settings']);self.assertEqual(ref['selected_step'],33500)
        self.assertEqual(ref['sampler_start_counter'],90000)
        self.assertEqual(len(ref['training_ids']),173)
        self.assertTrue(all(x==1 for x in ref['resolved_sampling_weights'].values()))
        self.assertFalse(c['sampling']['augmentation_enabled'])
        self.assertFalse(c['data_policy']['keep_duplicates']);self.assertTrue(c['data_policy']['keep_empty_masks'])
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);write_json(root/'split.json',read_json(ROOT/'reference_split.json'))
            write_json(root/'training_sampling_weights.json',read_json(ROOT/'reference_weights.json'))
            sampler=PatchSampler(root,c['augmentation'],2026,False,exclude=ref['excluded_train_ids'])
            self.assertEqual(sampler.ids,ref['training_ids'])
            np.testing.assert_allclose(sampler.weights,np.full(173,1/173))
            image=np.ones((2,32,32,32),np.float32);mask=np.zeros((32,32,32),np.uint8);mask[12:20,12:20,12:20]=1
            pools=dict(lesion=np.flatnonzero(mask),foreground=np.arange(mask.size),nonlesion_foreground=np.flatnonzero(mask==0),background=np.array([],dtype=np.int64))
            sampler.load=lambda cid:(image,mask,pools);sampler.counter=90000
            for _ in range(8):
                x,y,meta=sampler.sample()
                self.assertNotIn(meta['case_id'],ref['excluded_train_ids'])
                self.assertEqual(meta['parameters'],identity_parameters())
                self.assertEqual(x.shape,(2,96,96,96));self.assertTrue(set(np.unique(y))<={0,1})

    def test_create_freezes_active_ids_and_preserves_original_split(self):
        ref=read_json(ROOT/'checkpoint_reference.json')['L_DWI_ADC'];split=read_json(ROOT/'reference_split.json')
        inputs=dict(models={'L_DWI_ADC':{k:ref[k] for k in ['checkpoint_sha256','selected_step','parameters','training_signature']}},
                    training_settings=ref['settings'],metadata_hashes=ref['metadata_hashes'])
        with tempfile.TemporaryDirectory() as temp,patch('finetune_protocol.provision',return_value=inputs),\
             patch('finetune_protocol.metadata',return_value=(ref['metadata_hashes'],split,{})),\
             patch('finetune_protocol.configure'),patch('finetune_protocol.environment',return_value={'device':'cpu-test'}):
            out=Path(temp)/'out';p=create('data','trained',out)
            self.assertEqual(len(p['train_ids']),173);self.assertEqual(len(p['original_train_ids']),175)
            self.assertEqual(p['excluded_train_ids'],ref['excluded_train_ids'])
            self.assertEqual(p['config']['precision'],'bf16');self.assertEqual(p['config']['optimizer_steps'],5000)
            self.assertEqual(read_json(out/'effective_split.json')['train'],ref['training_ids'])
            self.assertEqual(read_json(out/'effective_split.json')['val'],split['val'])
            self.assertEqual(read_json(out/'effective_split.json')['test'],split['test'])
            self.assertEqual(create('data','trained',out),p)
            with self.assertRaises(ValueError):create('data','trained',out,precision='fp16')

    def test_overflow_replays_dropout_rng_as_well_as_patches(self):
        class Skip:
            value=1024.
            def scale(self,x):return x
            def unscale_(self,o):pass
            def step(self,o):pass
            def update(self):self.value/=2
            def get_scale(self):return self.value
        sampler=TinySampler();model=TinyModel(.1);opt=optimizer_for(model,ARMS['C_dropout'],config())
        torch.manual_seed(17);before=torch.get_rng_state().clone()
        first,_=update(model,opt,Skip(),sampler,config(),'cpu')
        self.assertFalse(first['success']);self.assertTrue(torch.equal(before,torch.get_rng_state()))
        second,_=update(model,opt,Skip(),sampler,config(),'cpu')
        self.assertFalse(second['success']);self.assertTrue(torch.equal(before,torch.get_rng_state()))
        self.assertEqual(sampler.counter,0)

    def test_extracted_input_discovery_one_level_and_ambiguous_roots(self):
        from inputs import _extracted_root
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);f=root/'export/runs/L_DWI_ADC/best.pt';f.parent.mkdir(parents=True);f.write_bytes(b'x')
            self.assertEqual(_extracted_root(root),root/'export')
            other=root/'other/runs/L_DWI_ADC/best.pt';other.parent.mkdir(parents=True);other.write_bytes(b'y')
            with self.assertRaises(ValueError):_extracted_root(root)

if __name__=='__main__':unittest.main()
