"""Real sliding-window/native-mapping/export path on a synthetic labelled CPU case."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
import nibabel as nib
from engine import evaluate

class ToyPredictor(torch.nn.Module):
    input_channels=2
    variant='L_DWI_ADC'
    outside_block_checkpointing=False
    def forward(self,x):return [torch.stack([-x[:,0],x[:,0]],dim=1)]

class InferenceTests(unittest.TestCase):
    def test_whole_volume_metrics_predictions_affines_and_overlay(self):
        torch.set_num_threads(min(2,torch.get_num_threads()))
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'cases').mkdir();mask=np.zeros((9,9,9),np.uint8);mask[3:5,3:5,3:5]=1
            image=np.zeros((2,9,9,9),np.float32);image[0]=np.where(mask,1,-1);image[1]=image[0]
            np.savez(root/'cases/synthetic.npz',image=image,mask=mask,affine=np.eye(4),original_mask=mask,original_mask_affine=np.eye(4))
            out=root/'evaluated';result=evaluate(ToyPredictor(),root,['synthetic'],out,'bf16',1,visuals=True,save_predictions=True,device='cpu')
            for grid in ['prepared','native']:
                self.assertEqual(result[grid]['dice'],1);self.assertEqual(result[grid]['lesion_f1'],1);self.assertEqual(result[grid]['hd95_mm'],0)
                ni=nib.load(out/'predictions'/f'synthetic_{grid}_prediction.nii.gz');np.testing.assert_array_equal(ni.get_fdata(),mask);np.testing.assert_array_equal(ni.affine,np.eye(4))
                self.assertEqual(ni.header.get_xyzt_units()[0],'mm')
            self.assertTrue((out/'overlays/synthetic.png').is_file())
            self.assertTrue((out/'native_per_lesion.csv').is_file())
            from unittest.mock import patch
            with patch('engine.infer_margin',side_effect=AssertionError('Saved patient should not be inferred twice')):
                again=evaluate(ToyPredictor(),root,['synthetic'],out,'bf16',1,visuals=True,save_predictions=True,device='cpu')
            self.assertEqual(again['native']['dice'],1)
            self.assertEqual(again['native']['inference_fp32_retry_windows'],0)

if __name__=='__main__':unittest.main()
