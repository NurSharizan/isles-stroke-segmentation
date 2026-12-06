import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
import portable as p
import study_options as s
import study


class StudyTests(unittest.TestCase):
    def test_comparison_pairing_micro_recall_and_tampering(self):
        import argparse
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folders=[root/'baseline',root/'candidate']
            common=dict(status='complete',data_fingerprint='fixture',split='val',precision='fp32',
                        device='cpu',patch=32,sources={'metrics':'same'},torch='test',os='test')
            rows=[dict(case_id='a',dice=.5,lesion_f1=.5,hd95_mm=2,avd_ml=1,ald=1,
                small_lesions=1,small_lesions_detected=1,small_lesion_recall=1,reference_volume_ml=1,predicted_volume_ml=1),
                  dict(case_id='b',dice=.7,lesion_f1=.7,hd95_mm=1,avd_ml=0,ald=0,
                small_lesions=9,small_lesions_detected=0,small_lesion_recall=0,reference_volume_ml=9,predicted_volume_ml=9)]
            for index,folder in enumerate(folders):
                p.write_csv(folder/'native_per_case.csv',rows if not index else list(reversed(rows)))
                p.write_json(folder/'run_status.json',dict(status='complete'))
                p.write_json(folder/'evaluation.json',dict(common,artifacts={'native_per_case.csv':p.sha(folder/'native_per_case.csv')}))
            args=argparse.Namespace(evaluations=folders,out=root/'comparison')
            study.compare(args)
            report=p.read_json(args.out/'comparison.json')
            self.assertEqual(report['methods'][0]['small_component_micro_recall'],.1)
            self.assertEqual(report['methods'][0]['small_component_macro_recall'],.5)
            with (args.out/'paired_comparisons.csv').open() as f:
                import csv
                for row in csv.DictReader(f):self.assertEqual(float(row['mean_delta']),0)
            (folders[1]/'native_per_case.csv').write_text('tampered')
            with self.assertRaisesRegex(ValueError,'changed'):study.read_evaluation(folders[1])

    def test_presets_use_supported_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cp=root/'weights.pt';cp.write_bytes(b'fixture')
            for kind in ('finetune','sampling','factorial','pilots','augmentation'):
                for name,settings in study.presets(kind,cp).items():
                    path=root/(name+'.json');p.write_json(path,settings)
                    options=s.training_options(path,'L_DWI_ADC')
                    self.assertEqual(s.augmentation_config(options,32)['patch_size'],[32]*3)
            for kind in ('tta','threshold'):
                for name,settings in study.presets(kind).items():
                    path=root/(name+'.json');p.write_json(path,settings)
                    s.recipe(path,cp)

    def test_archived_source_hashes_and_no_binary_artifacts(self):
        root=p.ROOT/'studies/original'
        catalog=p.read_json(root/'CATALOG.json')
        self.assertEqual(len(catalog),12)
        for package,record in catalog.items():
            for name,digest in record['files'].items():
                self.assertEqual(p.sha(root/package/name),digest,package+'/'+name)
        self.assertFalse(list(root.rglob('*.pt')))
        self.assertFalse(list(root.rglob('*.npz')))

    def test_recipe_restores_flip_and_maps_logits_before_averaging(self):
        shape=(4,5,6);image=np.arange(2*np.prod(shape),dtype=np.float32).reshape(2,*shape)/50-1
        value={'members':[dict(checkpoint='a',flip=False,weight=.25,variant=None),
                          dict(checkpoint='b',flip=True,weight=.75,variant=None)],'threshold':.6}
        calls=[]
        def infer(model,x,*args,**kwargs):calls.append(x.copy());return x[0]
        affine=np.eye(4);native=np.eye(4);native[0,3]=.5
        with patch.object(p,'load_model',return_value=(torch.nn.Identity(),'L_DWI_ADC')),patch.object(p,'margin',side_effect=infer):
            actual=s.recipe_masks(value,image,affine,'cpu',32,None,shape,native)
        expected=s.expit(image[0].astype(np.float64))>.6
        mapped=s.affine_transform(image[0],np.eye(3),[.5,0,0],output_shape=shape,output=np.float32,
                                  order=1,mode='constant',cval=-20,prefilter=False)
        np.testing.assert_array_equal(actual['prepared'],expected)
        np.testing.assert_array_equal(actual['native'],s.expit(mapped.astype(np.float64))>.6)
        np.testing.assert_array_equal(calls[1],np.flip(image,axis=1))

    def test_ensemble_averages_probabilities_not_logits_or_votes(self):
        members=[dict(checkpoint=str(n),flip=False,weight=1/3,variant=None) for n in range(3)]
        margins=[np.full((2,2,2),v,np.float32) for v in [-1,-1,10]]
        # Mean logit >0, but mean probability <.6.
        with patch.object(p,'load_model',return_value=(torch.nn.Identity(),'L_DWI_ADC')),patch.object(p,'margin',side_effect=margins):
            masks=s.recipe_masks(dict(members=members,threshold=.6),np.ones((2,2,2,2),np.float32),np.eye(4),'cpu',32,None)
        self.assertFalse(masks['prepared'].any())

    def test_recipe_checkpoint_and_threshold_are_frozen(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cp=root/'a.pt';cp.write_bytes(b'a')
            rp=root/'recipe.json';p.write_json(rp,dict(members=[dict(checkpoint='a.pt',flip=True)],threshold=.45))
            a=p.parser().parse_args(['freeze','--data',str(root/'data'),'--out',str(root/'freeze'),
                '--checkpoint',str(cp),'--recipe',str(rp),'--device','cpu'])
            before=p.inference_identity(a,'cpu')
            cp.write_bytes(b'b')
            self.assertNotEqual(before,p.inference_identity(a,'cpu'))
            p.write_json(rp,dict(members=[dict(checkpoint='a.pt',flip=True)],threshold=.55))
            self.assertNotEqual(before['recipe'],p.inference_identity(a,'cpu')['recipe'])

    def test_bad_study_settings_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'options.json'
            for obj in [dict(learning_rate=-1),dict(loss='unknown'),dict(augmentation='false'),
                        dict(dropout=.2),dict(sampler_start_counter=-2),dict(alpha_fp=.9),dict(typo=True)]:
                p.write_json(path,obj)
                with self.assertRaises(ValueError):s.training_options(path,'L_DWI_ADC')

    def test_tversky_penalizes_missed_foreground_and_backpropagates(self):
        cfg=p.read_json(p.ROOT/'reference_core/configs/common.json')
        cfg['loss'].update(kind='tversky_ce',alpha_fp=.4,beta_fn=.6)
        target=torch.ones((1,4,4,4),dtype=torch.long)
        logits=torch.zeros((1,2,4,4,4),requires_grad=True)
        loss=s.loss_fn([logits],target,'SegResNet_DWI_ADC',cfg)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertLess(float(logits.grad[:,1].mean()),0)

    def test_component_sampling_resume_and_small_component_balance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'cases').mkdir()
            p.write_json(root/'split.json',dict(train=['case'],val=[],test=[]))
            p.write_json(root/'training_sampling_weights.json',dict(case=1))
            image=np.ones((2,48,48,48),np.float32)
            mask=np.zeros((48,48,48),np.uint8);mask[5,5,5]=1;mask[25:35,25:35,25:35]=1
            np.savez(root/'cases/case.npz',image=image,mask=mask,affine=np.eye(4))
            cfg=p.read_json(p.ROOT/'reference_core/augmentation_config.json');cfg['patch_size']=[32]*3
            klass=s.component_sampler(p.PortableSampler)
            a=klass(root,cfg,2026,False,[],component_first=True)
            counts={1:0,2:0}
            for _ in range(80):
                _,_,meta=a.sample()
                if meta['component_id']:counts[meta['component_id']]+=1
            self.assertGreater(counts[1],8);self.assertGreater(counts[2],8)
            b=klass(root,cfg,2026,False,[],component_first=True);b.counter=a.counter
            xa,ya,ma=a.sample();xb,yb,mb=b.sample()
            np.testing.assert_array_equal(xa,xb);np.testing.assert_array_equal(ya,yb);self.assertEqual(ma,mb)

    def test_real_finetune_dropout_fresh_optimizer_and_baseline_validation(self):
        from models import build_base
        device=os.environ.get('ISLES_TEST_DEVICE','cpu')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'data';(data/'cases').mkdir(parents=True)
            p.write_json(data/'split.json',dict(train=['case',*p.DUPLICATES],val=['val_case'],test=['never_open']))
            p.write_json(data/'training_sampling_weights.json',{cid:1 for cid in ['case',*p.DUPLICATES]})
            image=np.random.default_rng(1).normal(size=(2,32,32,32)).astype(np.float32)
            mask=np.zeros((32,32,32),np.uint8);mask[8:24,8:24,8:24]=1
            np.savez(data/'cases/case.npz',image=image,mask=mask,affine=np.eye(4),original_mask=mask,original_mask_affine=np.eye(4))
            np.savez(data/'cases/val_case.npz',image=image,mask=mask,affine=np.eye(4),original_mask=mask,original_mask_affine=np.eye(4))
            cp=root/'initial.pt';base=build_base('L_DWI_ADC',checkpointing=False)
            p.save_checkpoint(cp,dict(model=base.state_dict(),variant='L_DWI_ADC'));del base
            options=root/'study.json';p.write_json(options,dict(initial_checkpoint='initial.pt',dropout=.1,
                learning_rate=.0001,component_first=True,loss='tversky_ce',sampler_start_counter=12))
            out=root/'result'
            a=p.parser().parse_args(['train','--data',str(data),'--out',str(out),'--device',device,
                '--study-config',str(options),'--steps','1','--smoke'])
            with patch.object(p,'verify_data',return_value=dict(fingerprint='artificial')):p.train(a)
            payload=p.torch_load(out/'last.pt')
            self.assertEqual(payload['sampler_counter'],14)
            self.assertEqual([r['step'] for r in payload['state']['validation']],[0,1])
            self.assertEqual(payload['config']['study']['initial_checkpoint'],p.sha(cp))
            for state in payload['optimizer']['state'].values():self.assertEqual(float(state['step']),1.)
            p.load_model(out/'best.pt',device)  # Parameter-free dropout is inference compatible.

if __name__=='__main__':unittest.main()
