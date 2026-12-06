"""Guards specific to the newly uploaded completed 16GB experiment."""
import tempfile
import unittest
from pathlib import Path
import torch
from common import ROOT, read_json
from inputs import _extracted_root
from numerics import safe_predict

class NewRunTests(unittest.TestCase):
    def test_new_checkpoint_identity_and_policy(self):
        refs=read_json(ROOT/'checkpoint_reference.json')
        l=refs['L_DWI_ADC']
        self.assertEqual(l['selected_step'],33500)
        self.assertEqual(l['checkpoint_sha256'],'efb23aebc321b2c2144e1e46a97aee348d75d157244d053e053c6f286333bc5d')
        self.assertEqual(l['settings']['precision'],'bf16')
        self.assertFalse(l['settings']['sampling']['augmentation_enabled'])
        self.assertFalse(l['settings']['data_policy']['keep_duplicates'])
        self.assertTrue(l['settings']['data_policy']['keep_empty_masks'])
        self.assertEqual(len(l['training_ids']),173)
        self.assertEqual(len(l['validation_ids']),25)
        for ref in refs.values():
            self.assertEqual(ref['settings'],l['settings'])
            self.assertEqual(ref['training_ids'],l['training_ids'])
            self.assertEqual(ref['metadata_hashes'],l['metadata_hashes'])
        for cid in ['sub-strokecase0090','sub-strokecase0169']:
            self.assertNotIn(cid,l['training_ids'])
        self.assertIn('sub-strokecase0150',l['training_ids'])
        self.assertIn('sub-strokecase0170',l['training_ids'])
        self.assertIn('sub-strokecase0151',l['validation_ids'])

    def test_real_results_root_wins_over_nested_smoke(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for prefix in ['', 'smoke/']:
                p=root/(prefix+'runs/L_DWI_ADC/best.pt')
                p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'x')
            self.assertEqual(_extracted_root(root),root)

    def test_wrapped_results_skip_smoke(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for prefix in ['new_results/', 'new_results/smoke/']:
                p=root/(prefix+'runs/L_DWI_ADC/best.pt')
                p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'x')
            self.assertEqual(_extracted_root(root),root/'new_results')

    def test_nonfinite_window_retries_same_input(self):
        class Retry(torch.nn.Module):
            def __init__(self):super().__init__();self.inputs=[]
            def forward(self,x):
                self.inputs.append(x.detach().clone())
                return torch.full((1,2,8,8,8),float('nan') if len(self.inputs)==1 else 1.)
        m=Retry();x=torch.rand(1,2,8,8,8)
        output,retried=safe_predict(m,x,'fp32','cpu')
        self.assertTrue(retried);self.assertTrue(torch.isfinite(output[0]).all())
        self.assertTrue(torch.equal(m.inputs[0],m.inputs[1]))

    def test_nonfinite_window_never_invents_prediction(self):
        class Invalid(torch.nn.Module):
            def forward(self,x):return torch.full((1,2,8,8,8),float('nan'))
        with self.assertRaises(RuntimeError):safe_predict(Invalid(),torch.rand(1,2,8,8,8),'fp32','cpu')

if __name__=='__main__':unittest.main()
