import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from common import ROOT,read_json,write_json,torch_load,save_checkpoint,sha,write_csv
from finetune_model import CheckpointDropout3d,build_finetune
from finetune_utils import ARMS,seed_all,rng_state,set_rng,receipt,existing_receipt
from finetune_train import run_arm,optimizer_for,update
from objective import loss_fn

torch.set_num_threads(2)


class TinyModel(torch.nn.Module):
    def __init__(self,p=0.):
        super().__init__();self.layer=torch.nn.Conv3d(2,2,1);self.dropout=CheckpointDropout3d(p)
        self.outside_block_checkpointing=True
    def forward(self,x):
        y=self.layer(self.dropout(x));return [y]*5


class TinySampler:
    def __init__(self,*args,**kwargs):self.ids=["t"+str(i) for i in range(173)];self.counter=0
    def sample(self):
        i=self.counter;self.counter+=1;rng=np.random.default_rng(i)
        image=rng.normal(size=(2,8,8,8)).astype(np.float32);target=(image[0]>.5).astype(np.uint8)
        meta=dict(draw_index=i,case_id='case'+str(i%3),sampling_mode='lesion',lesion_voxels=int(target.sum()),
                  fallback=False,center_input_voxels=[4,4,4],parameters=dict(gain=float(rng.random())))
        return image,target,meta


def config():
    c=read_json(ROOT/'configs/common.json');c['augmentation']=read_json(ROOT/'augmentation_config.json')
    c.update(optimizer_steps=4,validation_interval=2,checkpoint_interval=1)
    return c


def fake_validation(model,data,ids,out,c,step,device):
    # Real logits and real metric implementation, on tiny synthetic data.
    from metrics import compute_metrics
    out=Path(out);sampler=TinySampler();image,target,_=sampler.sample()
    model.eval()
    with torch.no_grad():pred=model(torch.from_numpy(image)[None])[0].argmax(1)[0].numpy()
    score,_=compute_metrics(pred,target,np.eye(4));score.update(case_id=ids[0])
    result={}
    for grid in ['native','prepared']:
        write_csv(out/(grid+'_per_case.csv'),[dict(score,grid=grid)])
        result[grid]={k:score[k] for k in ['dice','lesion_f1','avd_ml','ald','hd95_mm','hd95_penalized_mm','small_lesion_recall','voxel_precision','voxel_recall','iou']}
    return result


class FinetuneTests(unittest.TestCase):
    def test_exact_factorial_definitions(self):
        self.assertEqual(ARMS['A_control']['learning_rate'],1e-3)
        for a,b,key in [('A_control','B_lower_lr','learning_rate'),('B_lower_lr','C_dropout','dropout'),('B_lower_lr','D_lower_wd','weight_decay')]:
            self.assertEqual({k for k in ARMS[a] if ARMS[a][k]!=ARMS[b][k]},{key})

    def test_dropout_whole_channels_and_eval_identity(self):
        d=CheckpointDropout3d(.1);x=torch.ones(4,64,3,3,3)
        seed_all(2026);y=d(x,torch.ones(1))
        self.assertTrue(bool((y==0).any()));self.assertTrue(bool((y!=0).any()))
        for volume in y.flatten(0,1):self.assertEqual(torch.unique(volume).numel(),1)
        d.eval();self.assertTrue(torch.equal(x,d(x)))

    def test_dropout_checkpoint_rng_and_gradient(self):
        from torch.utils.checkpoint import checkpoint
        x=torch.randn(2,32,4,4,4,requires_grad=True);d=CheckpointDropout3d(.1)
        seed_all(5);a=d(x);a.sum().backward();gradient=x.grad.clone();x.grad=None
        seed_all(5);b=checkpoint(d,x,torch.ones(1,requires_grad=True),use_reentrant=True)
        b.sum().backward()
        self.assertTrue(torch.equal(a,b));self.assertTrue(torch.equal(gradient,x.grad))

    def test_real_architecture_parameter_and_eval_compatibility(self):
        seed_all(6);a=build_finetune(0.,False);seed_all(6);b=build_finetune(.1,False)
        b.load_state_dict(a.state_dict(),strict=True)
        self.assertEqual(set(a.state_dict()),set(b.state_dict()))
        self.assertEqual(sum(p.numel() for p in b.parameters()),2193675)
        a.eval();b.eval();x=torch.randn(1,2,32,32,32)
        with torch.no_grad():ya=a(x);yb=b(x)
        self.assertEqual(len(yb),5)
        for u,v in zip(ya,yb):self.assertTrue(torch.equal(u,v))

    def test_real_architecture_checkpointed_dropout_backward(self):
        model=build_finetune(.1,True).train();x=torch.randn(1,2,32,32,32);target=torch.zeros(1,32,32,32,dtype=torch.long)
        loss=loss_fn(model(x),target,'L_DWI_ADC',config());loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))
        gradients=[p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(all(bool(torch.isfinite(g).all()) for g in gradients))
        self.assertTrue(any(bool(torch.count_nonzero(g)) for g in gradients))

    def test_optimizer_fresh_and_values(self):
        model=TinyModel();o=optimizer_for(model,ARMS['D_lower_wd'],config())
        self.assertFalse(o.state);self.assertEqual(o.param_groups[0]['lr'],1e-4);self.assertEqual(o.param_groups[0]['weight_decay'],.01)

    def test_rng_roundtrip(self):
        seed_all(4);state=rng_state();a=torch.rand(3);b=np.random.rand(3);set_rng(state)
        self.assertTrue(torch.equal(a,torch.rand(3)));np.testing.assert_array_equal(b,np.random.rand(3))

    def test_skipped_update_reuses_identical_patch_draws(self):
        class SkippingScaler:
            value=1024.
            def scale(self,x):return x
            def unscale_(self,o):return None
            def step(self,o):return None
            def update(self):self.value/=2
            def get_scale(self):return self.value
        sampler=TinySampler();model=TinyModel(.1);opt=optimizer_for(model,ARMS['C_dropout'],config())
        original={k:v.clone() for k,v in model.state_dict().items()}
        first,meta1=update(model,opt,SkippingScaler(),sampler,config(),'cpu')
        second,meta2=update(model,opt,SkippingScaler(),sampler,config(),'cpu')
        self.assertFalse(first['success']);self.assertFalse(second['success']);self.assertEqual(sampler.counter,0)
        self.assertEqual(meta1,meta2)
        for k,v in original.items():self.assertTrue(torch.equal(v,model.state_dict()[k]))

    def test_original_sampler_is_independent_of_dropout_rng(self):
        from augment import PatchSampler
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);split={'train':['t'+str(i) for i in range(175)],'val':['v'], 'test':['x']}
            write_json(root/'split.json',split);write_json(root/'training_sampling_weights.json',{i:1 for i in split['train']})
            c=read_json(ROOT/'augmentation_config.json');a=PatchSampler(root,c,2026,True);b=PatchSampler(root,c,2026,True)
            image=np.ones((2,32,32,32),np.float32);mask=np.zeros((32,32,32),np.uint8);mask[12:20,12:20,12:20]=1
            pools=dict(lesion=np.flatnonzero(mask),foreground=np.arange(mask.size),nonlesion_foreground=np.flatnonzero(mask==0),background=np.array([],dtype=np.int64))
            a.load=lambda cid:(image,mask,pools);b.load=a.load;a.counter=b.counter=90000
            for i in range(3):
                xa,ya,ma=a.sample();torch.rand(5000);xb,yb,mb=b.sample()
                self.assertEqual(ma,mb);np.testing.assert_array_equal(xa,xb);np.testing.assert_array_equal(ya,yb)

    def test_receipts_detect_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);f=root/'x';f.write_text('good');receipt(root,root/'receipt.json',{'id':1},[f])
            self.assertIsNotNone(existing_receipt(root,root/'receipt.json',{'id':1}))
            f.write_text('bad')
            with self.assertRaises(ValueError):existing_receipt(root,root/'receipt.json',{'id':1})

    def test_training_resume_identical_with_dropout_and_best_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            temp=Path(temp);protocol=dict(signature='unit',config=config(),seed=2026,sampler_start_counter=90000,
                baseline=dict(checkpoint_sha256='original',selected_step=23000),val_ids=['v'],smoke=True,
                train_ids=['t'+str(i) for i in range(173)],excluded_train_ids=['sub-strokecase0090','sub-strokecase0169'])
            seed_all(99);source=TinyModel().state_dict()
            def load(*args,**kwargs):
                model=TinyModel(.1);model.load_state_dict(source);return model
            initial={g:{'dice':1.,'lesion_f1':1.,'avd_ml':0.,'ald':0.,'hd95_mm':0.,'hd95_penalized_mm':0.,'small_lesion_recall':1.,'voxel_precision':1.,'voxel_recall':1.,'iou':1.} for g in ['native','prepared']}
            with patch('finetune_train.load_base',side_effect=load),patch('finetune_train.PatchSampler',TinySampler),patch('finetune_train.validation',side_effect=fake_validation):
                run_arm(temp,temp/'full',protocol,'C_dropout',initial,'cpu')
                run_arm(temp,temp/'resumed',protocol,'C_dropout',initial,'cpu',step_limit=2)
                # A stale future best checkpoint and CSV row simulate a crash between commits.
                stale=temp/'resumed/runs/C_dropout/best.pt';stale.write_bytes(b'future incomplete')
                with (temp/'resumed/runs/C_dropout/training_loss.csv').open('a') as f:f.write('99,99,9,0,0,0,0,0,0,0\n')
                run_arm(temp,temp/'resumed',protocol,'C_dropout',initial,'cpu')
            a=torch_load(temp/'full/runs/C_dropout/last.pt');b=torch_load(temp/'resumed/runs/C_dropout/last.pt')
            for key in a['model']:self.assertTrue(torch.equal(a['model'][key],b['model'][key]))
            for i,values in a['optimizer']['state'].items():
                for key,value in values.items():self.assertTrue(torch.equal(value,b['optimizer']['state'][i][key]))
            self.assertEqual(a['sampler_counter'],90008);self.assertEqual(a['sampler_counter'],b['sampler_counter'])
            self.assertEqual(a['state']['step'],4);self.assertEqual(a['state']['best_step'],0)
            self.assertEqual((temp/'full/runs/C_dropout/sample_log.csv').read_bytes(),(temp/'resumed/runs/C_dropout/sample_log.csv').read_bytes())
            self.assertEqual(pd.read_csv(temp/'resumed/runs/C_dropout/training_loss.csv').step.tolist(),[1,2,3,4])
            best=torch_load(temp/'resumed/runs/C_dropout/best.pt')
            for key in source:self.assertTrue(torch.equal(source[key],best['model'][key]))

    def test_export_keeps_best_and_excludes_source_mri_and_last_by_default(self):
        from run_finetune_study import export_results
        import zipfile
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for name in ['inputs/runs/L_DWI_ADC/best.pt','runs/A_control/best.pt','runs/A_control/last.pt','summary.json']:
                f=root/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_text('test')
            target=export_results(root)
            with zipfile.ZipFile(target) as z:
                self.assertIn('runs/A_control/best.pt',z.namelist());self.assertNotIn('runs/A_control/last.pt',z.namelist())
                self.assertNotIn('inputs/runs/L_DWI_ADC/best.pt',z.namelist())
            export_results(root,True)
            with zipfile.ZipFile(target) as z:self.assertIn('runs/A_control/last.pt',z.namelist())


if __name__=='__main__':unittest.main()
