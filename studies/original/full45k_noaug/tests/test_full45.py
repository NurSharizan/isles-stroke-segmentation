"""Scientific/data/checkpoint regression tests. Synthetic inputs are never patient results."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from common import ROOT,VARIANTS,settings,read_json,write_json,write_csv,sha,save_checkpoint,torch_load
from models import build_base,InferenceAdapter,REFERENCES
from objective import loss_fn
from arithmetic_profile import count_arithmetic
from engine import comparison_rgba
from data_checks import verify_data
from train import rng_state,set_rng,restore_logs

class ModelTests(unittest.TestCase):
    def test_actual_four_architectures_checkpointed_backward_and_reload(self):
        torch.set_num_threads(min(2,torch.get_num_threads()));torch.manual_seed(7);c=settings()
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                base=build_base(variant,checkpointing=True).train();channels=1 if variant=='L_DWI' else 2
                x=torch.randn(1,channels,32,32,32);y=torch.zeros((1,32,32,32),dtype=torch.long);y[:,12:15,12:15,12:15]=1
                objective=loss_fn(base(x),y,variant,c);self.assertTrue(torch.isfinite(objective));objective.backward()
                grads=[p.grad for p in base.parameters() if p.grad is not None];self.assertTrue(grads);self.assertTrue(all(torch.isfinite(g).all() for g in grads))
                self.assertEqual(sum(p.numel() for p in base.parameters()),REFERENCES[variant]['parameters'])
                model=InferenceAdapter(base,variant).eval();container=torch.randn(1,2,32,32,32)
                with torch.no_grad():
                    output=model(container)[0];self.assertEqual(tuple(output.shape),(1,2,32,32,32));self.assertTrue(torch.isfinite(output).all())
                    if variant=='L_DWI':
                        other=container.clone();other[:,1]=1234;torch.testing.assert_close(model(other)[0],output,atol=0,rtol=0)
                    if variant=='M_DWI_ADC':
                        native=base(container)[0].float();expected=torch.nn.functional.interpolate(native,size=(32,32,32),mode='trilinear',align_corners=False)
                        torch.testing.assert_close(output,expected,atol=0,rtol=0)
                with tempfile.TemporaryDirectory() as td:
                    p=Path(td)/'best.pt';save_checkpoint(p,dict(model=base.state_dict(),variant=variant,step=1,config=c));payload=torch_load(p)
                    clone=build_base(variant,checkpointing=False);clone.load_state_dict(payload['model'],strict=True)
                    with torch.no_grad():torch.testing.assert_close(InferenceAdapter(clone,variant).eval()(container)[0],output,atol=0,rtol=0)
                del base,clone,model,grads,output,objective

    def test_96_cubed_arithmetic_operator_coverage(self):
        for variant in VARIANTS:
            m=InferenceAdapter(build_base(variant,checkpointing=False),variant).eval().to('meta')
            profile=count_arithmetic(m,1 if variant=='L_DWI' else 2,96)
            self.assertFalse(profile['arithmetic_unsupported_ops']);self.assertGreater(profile['arithmetic_gflops_fma2'],0)

class PolicyTests(unittest.TestCase):
    def test_noaugmentation_and_both_exclusions_are_explicit(self):
        c=settings();self.assertEqual(c['optimizer_steps'],45000);self.assertEqual(c['validation_interval'],500)
        self.assertEqual(c['effective_batch_size'],2);self.assertEqual(c['precision'],'bf16');self.assertFalse(c['data_policy']['keep_duplicates']);self.assertFalse(c['sampling']['augmentation_enabled'])
        self.assertEqual(c['augmentation']['rotation_degrees_per_axis'],[0.,0.]);self.assertEqual(c['augmentation']['noise_std'],0.);self.assertEqual(c['data_policy']['n_train'],173)
        weights=read_json(ROOT/'reference_weights.json');self.assertEqual(sum(weights.values()),174.)
        self.assertEqual(weights['sub-strokecase0090'],.5);self.assertEqual(weights['sub-strokecase0169'],.5)
        split=read_json(ROOT/'reference_split.json');self.assertTrue(set(['sub-strokecase0090','sub-strokecase0169'])<=set(split['train']))
        self.assertIn('sub-strokecase0151',split['val']);self.assertEqual([len(split[k]) for k in ['train','val','test']],[175,25,50])

    def test_uint8_mask_overlay_uses_boolean_pixel_indexing(self):
        truth=np.array([[0,1],[1,0]],np.uint8);prediction=np.array([[0,1],[0,1]],bool);rgba=comparison_rgba(truth,prediction)
        np.testing.assert_array_equal(rgba[0,0],[0,0,0,0]);np.testing.assert_allclose(rgba[0,1],[0,1,0,.8])
        np.testing.assert_allclose(rgba[1,0],[0,.4,1,.8]);np.testing.assert_allclose(rgba[1,1],[1,0,0,.8])

    def test_rng_safe_checkpoint_roundtrip_and_log_rollback(self):
        torch.manual_seed(3);np.random.seed(3);r=rng_state()
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'last.pt';save_checkpoint(p,dict(rng=r));expected=(torch.rand(4),np.random.random(4))
            set_rng(torch_load(p)['rng']);torch.testing.assert_close(torch.rand(4),expected[0]);np.testing.assert_array_equal(np.random.random(4),expected[1])
            write_csv(Path(td)/'training_loss.csv',[dict(step=i,loss=.1) for i in range(1,6)])
            restore_logs(Path(td),dict(step=3,attempted=3))
            import pandas as pd
            self.assertEqual(pd.read_csv(Path(td)/'training_loss.csv').step.tolist(),[1,2,3])

    def test_verification_never_opens_test_arrays(self):
        split=read_json(ROOT/'reference_split.json')
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'cases').mkdir();write_json(root/'split.json',split);write_json(root/'training_sampling_weights.json',read_json(ROOT/'reference_weights.json'))
            rows=[];empty=['sub-strokecase0150','sub-strokecase0151','sub-strokecase0170']
            for i,cid in enumerate(split['train']+split['val']+split['test']):
                seed=90 if cid in ['sub-strokecase0090','sub-strokecase0169'] else i+1000
                image=np.random.default_rng(seed).normal(size=(2,5,5,5)).astype(np.float32);mask=np.zeros((5,5,5),np.uint8)
                if cid not in empty:mask[2,2,2]=1
                file=root/'cases'/f'{cid}.npz'
                if cid in split['test']:
                    # Unreadable by design. Training verification must not touch it.
                    file.write_bytes(b'TEST ARRAYS MUST NOT BE OPENED')
                else:np.savez_compressed(file,image=image,mask=mask,affine=np.eye(4),original_mask=mask,original_mask_affine=np.eye(4))
                rows.append(dict(id=cid,cache_sha256=sha(file),resampled_lesion_voxels=int(mask.sum()),native_lesion_voxels=int(mask.sum())))
            write_csv(root/'quality_summary.csv',rows);write_json(root/'summary.json',dict(synthetic=True))
            write_json(root/'COMPLETE.json',dict(data_export_version='full45-prepared-v1',split_sha256=sha(root/'split.json'),quality_summary_sha256=sha(root/'quality_summary.csv'),summary_sha256=sha(root/'summary.json')))
            r=verify_data(root);self.assertFalse(r['test_arrays_opened']);self.assertEqual(len(r['ids']),200)
            self.assertFalse(set(r['ids'])&set(split['test']))
            with self.assertRaises(Exception):verify_data(root,('test',))

class PreprocessingTests(unittest.TestCase):
    def test_anisotropic_export_preserves_native_reference_and_binary_resampling(self):
        import nibabel as nib
        from raw_audit import volume_info,preprocess
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);a=np.diag([2.,2.,2.,1.]);rng=np.random.default_rng(9);record=dict(id='synthetic',center=None,images={},metadata={})
            for kind in ['dwi','adc','mask']:
                x=rng.uniform(1,2,size=(7,7,7)).astype(np.float32) if kind!='mask' else np.zeros((7,7,7),np.float32)
                if kind=='mask':x[3,3,3]=1
                n=nib.Nifti1Image(x,a);n.header.set_xyzt_units('mm');path=root/f'{kind}.nii.gz';nib.save(n,path)
                record['images'][kind]=str(path);record['metadata'][kind]=volume_info(path,kind)
            image,mask,affine,native,na,meta=preprocess(record)
            self.assertEqual(image.shape,(2,13,13,13));np.testing.assert_array_equal(affine,np.eye(4));self.assertTrue(np.isin(mask,[0,1]).all())
            self.assertEqual(int(native.sum()),1);np.testing.assert_array_equal(na,a)
            for channel in image:
                self.assertAlmostEqual(float(channel[channel!=0].mean()),0,places=5);self.assertAlmostEqual(float(channel[channel!=0].std()),1,places=5)

if __name__=='__main__':unittest.main()
