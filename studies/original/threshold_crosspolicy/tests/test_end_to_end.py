"""Synthetic25-val/50-test end-to-end cache/scoring/freeze/recovery, no CUDA."""
import unittest,tempfile,sys,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.special import logit
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from common import read_json,write_json,sha
from study_utils import METHODS,BASELINE,COMPONENTS,receipt,atomic_array
from inference_cache import component_identity,prepare_probabilities
from score_methods import score,profiles
from study_protocol import freeze,validate_models
from analyze_calibration import analyze

class EndToEndTests(unittest.TestCase):
    def test_all_ten_settings_selection_freeze_and_test(self):
        split=read_json(ROOT/'reference_split.json')
        p=dict(signature='synthetic-test-only',models=validate_models(False),val_ids=split['val'],test_ids=split['test'],smoke=False,precision='bf16',selection='Synthetic fixture: fixed protective validation rule.')
        with tempfile.TemporaryDirectory()as temp:
            root=Path(temp);data=root/'prepared';(data/'cases').mkdir(parents=True);out=root/'results';out.mkdir()
            for partition in ['val','test']:
                record=dict(fingerprint='synthetic-'+partition)
                for i,cid in enumerate(p[partition+'_ids']):
                    truth=np.zeros((40,40,40),np.uint8)
                    if cid!='sub-strokecase0151':
                        if i==0:truth[2:26,2:26,2:26]=1
                        else:truth[10:13,10:13,10:13]=1
                        truth[28,28,28]=1
                    image=np.ones((2,40,40,40),np.float32)
                    np.savez(data/'cases'/f'{cid}.npz',image=image,mask=truth,affine=np.eye(4),original_mask=truth,original_mask_affine=np.eye(4))
                    n=np.where(truth,.85,.1).astype(np.float32);c=np.where(truth,.85,.1).astype(np.float32)
                    if truth.any():n[10,10,10]=.48;n[30,10,10]=.52
                    else:n[30,10,10]=.48
                    for component,(role,flip)in COMPONENTS.items():
                        folder=out/'cache'/partition/'components'/component;f=folder/(cid+'.npy')
                        atomic_array(f,logit(n if role=='N'else c).astype(np.float32))
                        receipt(folder,folder/(cid+'.json'),component_identity(p,record,partition,component,cid),[f],
                            stats=dict(window_inference_seconds=1.,transform_seconds=.01,inference_seconds=1.01,network_windows=1,
                                inference_fp32_retry_windows=0,gpu_peak_allocated_gib=1.,gpu_peak_reserved_gib=1.2))
                prepare_probabilities(data,out,p,record,partition)
                score(data,out,p,record,partition)
                if partition=='val':
                    write_json(out/'evaluations/val/baseline_reproduction.json',dict(review_required=False,note='Synthetic unit fixture; not real-data reproduction.'))
                    frozen=freeze(out,p);self.assertTrue(frozen['selected_method'].startswith('CrossPolicy_TTA'))
                    self.assertEqual(frozen,freeze(out,p));analyze(out,p,'val')
                    snapshot=(out/'FROZEN_TEST_PROTOCOL.json').read_bytes()
                else:
                    analyze(out,p,'test');self.assertEqual(snapshot,(out/'FROZEN_TEST_PROTOCOL.json').read_bytes())
                self.assertEqual(len(list((out/'evaluations'/partition).glob('*/COMPLETE.json'))),10)
                # Rescoring uses cached receipts, not new computations or overwrites.
                path=out/'evaluations'/partition/BASELINE/'summary.json';before=sha(path)
                score(data,out,p,record,partition);self.assertEqual(sha(path),before)
            self.assertTrue((out/'evaluations/test/comparison/main_native_comparison.csv').is_file())
            self.assertTrue((out/'evaluations/test/comparison/threshold_tradeoffs.png').is_file())
            profile=read_json(out/'profiles/recipe_efficiency.json')
            self.assertEqual(profile['N_TTA']['parameters'],2193675);self.assertEqual(profile['CrossPolicy_TTA']['parameters'],4387350)
            self.assertEqual(profile['CrossPolicy_TTA']['network_passes_per_window'],4)
            # The frozen selection must reject any post-validation modification.
            f=out/'evaluations/val'/BASELINE/'native_per_case.csv'
            with f.open('a')as stream:stream.write('tampering')
            with self.assertRaises(ValueError):freeze(out,p)

    def test_incomplete_validation_cannot_unlock_test(self):
        with tempfile.TemporaryDirectory()as t:
            root=Path(t);write_json(root/'evaluations/val/baseline_reproduction.json',dict(review_required=False))
            with self.assertRaises(FileNotFoundError):freeze(root,dict(smoke=False,signature='x'))

if __name__=='__main__':unittest.main()
