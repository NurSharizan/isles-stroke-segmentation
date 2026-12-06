"""No transforms, 173 active patients, immutable inputs, duplicate-load rejection."""
from pathlib import Path
import tempfile,unittest
import numpy as np
from common import ROOT,read_json,write_json,sha,settings
from training_policy import TrainingSampler,effective_partition
from augment import identity_parameters

class NoAugPolicyTests(unittest.TestCase):
    def test_exact_identity_integer_crop_and_training_exclusions(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'cases').mkdir()
            write_json(root/'split.json',read_json(ROOT/'reference_split.json'));write_json(root/'training_sampling_weights.json',read_json(ROOT/'reference_weights.json'))
            before={n:sha(root/n) for n in ['split.json','training_sampling_weights.json']}
            cfg=settings();s=TrainingSampler(root,cfg['augmentation']);active=effective_partition(root)
            self.assertEqual(len(s.ids),173);self.assertEqual(set(active['excluded_train']),{'sub-strokecase0090','sub-strokecase0169'})
            self.assertEqual(set(active['training_sampling_weights'].values()),{1.});self.assertEqual(len(active['val']),25);self.assertEqual(len(active['test']),50)
            for cid in ['sub-strokecase0090','sub-strokecase0169',active['val'][0],active['test'][0]]:
                with self.assertRaises(ValueError):s.load(cid)
            rng=np.random.default_rng(np.random.SeedSequence([cfg['seed'],0]).spawn(3)[0]);cid=str(rng.choice(s.ids,p=s.weights))
            image=np.random.default_rng(7).normal(size=(2,104,104,104)).astype(np.float32)
            mask=np.zeros((104,104,104),np.uint8);mask[40:60,40:60,40:60]=1
            np.savez(root/'cases'/f'{cid}.npz',image=image,mask=mask,affine=np.eye(4))
            x,y,meta=s.sample();self.assertEqual(meta['parameters'],identity_parameters());self.assertFalse(meta['augmentation_enabled'])
            np.testing.assert_array_equal(meta['output_to_input_matrix'],np.eye(3));offset=np.asarray(meta['output_to_input_offset']);np.testing.assert_array_equal(offset,offset.astype(int))
            expected=np.zeros_like(x);target=np.zeros_like(y);start=offset.astype(int)
            src=tuple(slice(max(0,int(v)),min(104,int(v+96))) for v in start);dst=tuple(slice(max(0,int(-v)),min(96,int(104-v))) for v in start)
            expected[(slice(None),)+dst]=image[(slice(None),)+src];target[dst]=mask[src]
            np.testing.assert_array_equal(x,expected);np.testing.assert_array_equal(y,target)
            self.assertEqual(before,{n:sha(root/n) for n in before})
            with self.assertRaises(ValueError):TrainingSampler(root,cfg['augmentation'],augment=True)
            with self.assertRaises(ValueError):TrainingSampler(root,cfg['augmentation'],exclude=[])

if __name__=='__main__':unittest.main()
