import copy,csv,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from common import ROOT,settings,read_json,write_json,append_csv,write_csv
from augment import DEFAULT_CONFIG,PatchSampler
from training_policy import TrainingSampler,effective_partition
from experiment import compare_configuration,runtime_comparison,freeze,BASELINE_SHA
from validation_history import validation_history_row
from numerics import safe_loss,safe_predict

class C04Tests(unittest.TestCase):
    def test_exact_matched_configuration_and_original_recipe(self):
        c=settings();self.assertTrue(compare_configuration(c)['matched_settings']);self.assertEqual(c['precision'],'bf16')
        self.assertEqual(c['augmentation'],DEFAULT_CONFIG);self.assertEqual(c['optimizer_steps'],45000);self.assertEqual(c['effective_batch_size'],2)
        wrong=copy.deepcopy(c);wrong['optimizer']['learning_rate']=.0001
        with self.assertRaises(ValueError):compare_configuration(wrong)
        with self.assertRaises(ValueError):settings('fp16')
    def test_runtime_difference_is_explicit(self):
        baseline=read_json(ROOT/'baseline_reference/config.json')['environment']
        with patch('experiment.environment',return_value=baseline):self.assertTrue(runtime_comparison()['matches'])
        different=copy.deepcopy(baseline);different['gpu']='different GPU'
        with patch('experiment.environment',return_value=different):
            with self.assertRaises(ValueError):runtime_comparison(False)
            self.assertFalse(runtime_comparison(True)['matches'])
    def test_policy_exclusions_empty_membership_and_replay(self):
        with tempfile.TemporaryDirectory()as t:
            root=Path(t);write_json(root/'split.json',read_json(ROOT/'reference_split.json'));write_json(root/'training_sampling_weights.json',read_json(ROOT/'reference_weights.json'))
            active=effective_partition(root)
            self.assertEqual(len(active['train']),173);self.assertIn('sub-strokecase0150',active['train']);self.assertIn('sub-strokecase0170',active['train']);self.assertIn('sub-strokecase0151',active['val'])
            on=TrainingSampler(root,DEFAULT_CONFIG);again=TrainingSampler(root,DEFAULT_CONFIG);off=PatchSampler(root,DEFAULT_CONFIG,augment=False,exclude=['sub-strokecase0090','sub-strokecase0169'])
            # Shared synthetic image for every legitimate TRAINING identifier, avoiding fake patient claims.
            image=np.ones((2,100,100,100),np.float32);mask=np.zeros((100,100,100),np.uint8);mask[45:55,45:55,45:55]=1
            pools={'foreground':np.flatnonzero(image[0]),'lesion':np.flatnonzero(mask),'nonlesion_foreground':np.flatnonzero(mask==0),'background':np.array([],int)}
            def load(cid):return image,mask,pools
            on.load=load;again.load=load;off.load=load
            a=on.sample();b=again.sample();c=off.sample()
            np.testing.assert_array_equal(a[0],b[0]);np.testing.assert_array_equal(a[1],b[1]);self.assertEqual(a[2],b[2]);self.assertEqual(a[2]['case_id'],c[2]['case_id'])
            self.assertNotIn(a[2]['case_id'],['sub-strokecase0090','sub-strokecase0169']);self.assertTrue(np.isin(a[1],[0,1]).all())
            with self.assertRaises(ValueError):TrainingSampler(root,DEFAULT_CONFIG,augment=False)
    def test_validation_schema_stays_fixed_and_append_rejects_shift(self):
        a=validation_history_row(500,{'prepared':{'dice':.5},'native':{'dice':.6}})
        b=validation_history_row(1000,{'prepared':{'dice':.7,'a_new_field':4},'native':{'dice':.8,'network_windows':15}})
        self.assertEqual(list(a),list(b));self.assertEqual(b['native_dice'],.8)
        with tempfile.TemporaryDirectory()as t:
            f=Path(t)/'history.csv';append_csv(f,a);append_csv(f,b)
            with self.assertRaises(ValueError):append_csv(f,dict(step=1500,dice=.9))
            raw=list(csv.reader(f.open()));self.assertTrue(all(len(r)==len(raw[0])for r in raw))
    def test_strict_nonfinite_stops_without_fp32_retry(self):
        class Bad(torch.nn.Module):
            def __init__(self):super().__init__();self.calls=0
            def forward(self,x):self.calls+=1;return[x[:,0:1].repeat(1,2,1,1,1)*float('nan')]
        m=Bad();x=torch.ones((1,2,4,4,4));target=torch.zeros((1,4,4,4),dtype=torch.long)
        with self.assertRaises(RuntimeError):safe_loss(m,x,target,'L_DWI_ADC',settings(),'cpu')
        self.assertEqual(m.calls,1)
        with self.assertRaises(RuntimeError):safe_predict(m,x,'bf16','cpu')
        self.assertEqual(m.calls,2)
    def test_smoke_cannot_unlock_test(self):
        with patch('experiment.load',return_value={'smoke':True}):
            with self.assertRaises(ValueError):freeze(Path('not_a_real_study'))

class RealModelTests(unittest.TestCase):
    def test_baseline_and_new_model_strict_load_and_forward(self):
        from models import build_base,InferenceAdapter
        from common import torch_load,sha
        torch.set_num_threads(2);self.assertEqual(sha(ROOT/'baseline_reference/best.pt'),BASELINE_SHA)
        p=torch_load(ROOT/'baseline_reference/best.pt');model=build_base('L_DWI_ADC',False)
        self.assertEqual(sum(t.numel()for t in model.parameters()),2193675);model.load_state_dict(p['model'],strict=True)
        adapter=InferenceAdapter(model,'L_DWI_ADC').eval()
        with torch.no_grad():out=adapter(torch.randn(1,2,32,32,32))[0]
        self.assertEqual(tuple(out.shape),(1,2,32,32,32));self.assertTrue(torch.isfinite(out).all())

if __name__=='__main__':unittest.main()
