"""Scientific invariants tested with synthetic arrays, never reported as patient results."""
import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.special import expit
import torch
from common import ROOT,read_json,write_json
from probability_ops import flip_image,unflip_margin,combine_margins,combine_on_grids,native_margin,check_flip_geometry
from study_utils import atomic_array,receipt,existing_receipt,METHODS,COMPONENTS

class ProbabilityTests(unittest.TestCase):
    def test_inverse_flip_and_both_channels(self):
        x=np.arange(2*5*6*7,dtype=np.float32).reshape(2,5,6,7)
        np.testing.assert_array_equal(flip_image(flip_image(x)),x)
        np.testing.assert_array_equal(unflip_margin(flip_image(x)[0]),x[0])
        self.assertTrue(flip_image(x).flags.c_contiguous)

    def test_equal_soft_average_is_not_binary_mask_voting(self):
        a=np.full((3,4,5),4.,np.float32);b=np.full_like(a,-.02)
        probability,pred=combine_margins([a,b])
        np.testing.assert_allclose(probability,(expit(a.astype(float))+expit(b.astype(float)))/2,atol=1e-7)
        self.assertTrue(pred.all());self.assertFalse((((a>0).astype(float)+(b>0))/2>.5).any())

    def test_baseline_preserves_tiny_margin_decisions_and_ties(self):
        a=np.array([-1e-9,0,1e-9],np.float32).reshape(1,1,3)
        probability,pred=combine_margins([a]);np.testing.assert_array_equal(pred,a>0)

    def test_native_remap_and_probability_combination(self):
        rng=np.random.default_rng(5);a=rng.normal(size=(7,8,9)).astype(np.float32);b=rng.normal(size=a.shape).astype(np.float32)
        target=np.diag([1.2,1.5,2.,1.]);shape=(5,5,4)
        result=combine_on_grids([a,b],np.eye(4),shape,target)
        expected=(expit(native_margin(a,np.eye(4),shape,target).astype(float))+expit(native_margin(b,np.eye(4),shape,target).astype(float)))/2
        np.testing.assert_allclose(result['native'][0],expected,atol=1e-7)
        np.testing.assert_array_equal(result['native'][1],expected>.5)

    def test_constant_border_is_background_and_geometry_guard(self):
        shifted=np.eye(4);shifted[0,3]=100
        out=native_margin(np.ones((3,3,3),np.float32),np.eye(4),(3,3,3),shifted)
        self.assertTrue((out==-20).all());check_flip_geometry(np.eye(4))
        with self.assertRaises(ValueError):check_flip_geometry(np.diag([2.,1.,1.,1.]))
        swapped=np.eye(4);swapped[:3,:3]=np.array([[0,1,0],[1,0,0],[0,0,1]])
        with self.assertRaises(ValueError):check_flip_geometry(swapped)

    def test_receipt_detects_changed_cache(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);a=root/'x.npy';atomic_array(a,np.zeros((3,3,3),np.float32))
            receipt(root,root/'receipt.json',{'case':'synthetic'},[a],stats={})
            self.assertIsNotNone(existing_receipt(root,root/'receipt.json',{'case':'synthetic'}))
            atomic_array(a,np.ones((3,3,3),np.float32))
            with self.assertRaises(ValueError):existing_receipt(root,root/'receipt.json',{'case':'synthetic'})

class ToyModel(torch.nn.Module):
    def __init__(self,variant):
        super().__init__();self.variant=variant;self.input_channels=1 if variant=='L_DWI' else 2
    def forward(self,x):
        margin=2*x[:,0:1]
        if self.input_channels==2:margin=margin+.05*x[:,1:2]
        return [torch.cat([torch.zeros_like(margin),margin],1)]

class PipelineTests(unittest.TestCase):
    def test_interrupted_component_resumes_after_completed_patient(self):
        import component_inference as ci
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);data=root/'data';(data/'cases').mkdir(parents=True);out=root/'out'
            ids=['synthetic_a','synthetic_b']
            for cid in ids:
                np.savez_compressed(data/'cases'/(cid+'.npz'),image=np.ones((2,9,10,11),np.float32),affine=np.eye(4))
            protocol=dict(signature='synthetic resume',precision='fp32',device='cpu')
            config=read_json(ROOT/'configs/common.json');real=ci.full_margin;calls=[]
            def interrupted(*args,**kwargs):
                calls.append(1)
                if len(calls)==2:raise KeyboardInterrupt('Synthetic runtime interruption')
                return real(*args,**kwargs)
            with patch.object(ci,'COMPONENTS',{'L_ADC':('L_DWI_ADC',False)}),patch.object(ci,'model_load',return_value=ToyModel('L_DWI_ADC')):
                with patch.object(ci,'full_margin',side_effect=interrupted):
                    with self.assertRaises(KeyboardInterrupt):ci.run_components(data,out,protocol,config,'val',ids,'synthetic')
                with patch.object(ci,'full_margin',wraps=real) as resumed:
                    result=ci.run_components(data,out,protocol,config,'val',ids,'synthetic')
                    self.assertEqual(resumed.call_count,1);self.assertEqual(set(result['L_ADC']),set(ids))

    def test_export_excludes_weights_and_continuous_caches(self):
        from run_inference_study import export_results
        from zipfile import ZipFile
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for name in ['cache/big.npy','inputs/runs/L_DWI_ADC/best.pt','evaluations/val/comparison/report.csv']:
                p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('synthetic')
            target=export_results(root)
            with ZipFile(target) as z:self.assertEqual(z.namelist(),['evaluations/val/comparison/report.csv'])

    def test_protocol_roundtrip_and_precision_change_guard(self):
        from study_protocol import create,freeze
        from common import digest
        ref=read_json(ROOT/'checkpoint_reference.json');split=read_json(ROOT/'reference_split.json')
        inputs=dict(models={m:{k:r[k] for k in ['checkpoint_sha256','selected_step','parameters','training_signature']} for m,r in ref.items()},
                    training_settings=ref['L_DWI_ADC']['settings'],metadata_hashes=ref['L_DWI_ADC']['metadata_hashes'])
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);data=root/'data';trained=root/'trained';out=root/'out';data.mkdir();trained.mkdir()
            with patch('study_protocol.provision',return_value=inputs),patch('study_protocol.metadata',return_value=(inputs['metadata_hashes'],split,{})):
                first,_=create(data,trained,out,'fp32','cpu',False,True)
                second,_=create(data,trained,out,'fp32','cpu',False,True)
                self.assertEqual(first,second);self.assertEqual(read_json(out/'STUDY_PROTOCOL.json'),first)
                self.assertEqual(first['signature'],digest({k:v for k,v in first.items() if k!='signature'}))
                with self.assertRaises(ValueError):create(data,trained,out,'fp16','cpu',False,True)
                with self.assertRaises(ValueError):freeze(out,first)

    def test_test_freeze_requires_completed_validation(self):
        from study_protocol import freeze
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):freeze(Path(td),dict(smoke=False,signature='not trained'))

    def test_four_recipes_metrics_outputs_and_exact_resume(self):
        from component_inference import run_components
        from evaluate_recipes import evaluate_recipes
        from analyze_study import analyze
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);data=root/'data';(data/'cases').mkdir(parents=True);out=root/'out';out.mkdir()
            ids=read_json(ROOT/'reference_split.json')['val'][:2]
            for i,cid in enumerate(ids):
                image=np.full((2,9,10,11),-1.,np.float32);mask=np.zeros((9,10,11),np.uint8)
                if i==0:mask[3:6,4:7,5:8]=1;image[0][mask.astype(bool)]=1
                np.savez_compressed(data/'cases'/(cid+'.npz'),image=image,mask=mask,affine=np.eye(4),original_mask=mask,original_mask_affine=np.eye(4))
            ref=read_json(ROOT/'checkpoint_reference.json')
            protocol=dict(signature='SYNTHETIC TECHNICAL TEST',precision='fp32',device='cpu',save_probabilities=True,smoke=True,inputs=ref)
            config=read_json(ROOT/'configs/common.json')
            with patch('component_inference.model_load',side_effect=lambda out,variant,device:ToyModel(variant)) as load:
                stats=run_components(data,out,protocol,config,'val',ids,'synthetic')
                self.assertEqual(load.call_count,4)
                evaluate_recipes(data,out,protocol,'val',ids,'synthetic',stats)
                summary=analyze(out,'val');self.assertEqual(len(summary),8)
                self.assertTrue((out/'evaluations/val/comparison/REPORT.html').is_file())
                before={m:(out/'evaluations/val'/m/'native_per_case.csv').read_bytes() for m in METHODS}
                stats=run_components(data,out,protocol,config,'val',ids,'synthetic')
                self.assertEqual(load.call_count,4) # All four component caches were reused.
                evaluate_recipes(data,out,protocol,'val',ids,'synthetic',stats)
                for m in METHODS:self.assertEqual(before[m],(out/'evaluations/val'/m/'native_per_case.csv').read_bytes())
                import nibabel as nib
                for m in METHODS:
                    pred=nib.load(out/'evaluations/val'/m/'predictions'/(ids[0]+'_native_prediction.nii.gz'))
                    self.assertEqual(pred.shape,(9,10,11));np.testing.assert_array_equal(pred.affine,np.eye(4))
                    self.assertTrue(np.isin(pred.get_fdata(),[0,1]).all())
                    self.assertTrue((out/'evaluations/val'/m/'overlays'/(ids[0]+'_zoom.png')).exists())

    def test_actual_model_shapes_and_dwi_channel_isolation(self):
        from models import build_base,InferenceAdapter
        torch.set_num_threads(2)
        for variant in ['L_DWI_ADC','L_DWI','SegResNet_DWI_ADC']:
            model=InferenceAdapter(build_base(variant,checkpointing=False),variant).eval()
            x=torch.randn((1,2,32,32,32))
            with torch.no_grad():
                y=model(x)[0];self.assertEqual(tuple(y.shape),(1,2,32,32,32));self.assertTrue(torch.isfinite(y).all())
                if variant=='L_DWI':
                    x[:,1]=987;torch.testing.assert_close(y,model(x)[0],atol=0,rtol=0)

if __name__=='__main__':unittest.main()
