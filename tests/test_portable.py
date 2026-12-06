import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
import portable as p


class PortableTests(unittest.TestCase):
    def test_output_cannot_overlap_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            data=Path(tmp)/'data'
            for out in [data,data/'results',Path(tmp)]:
                with self.assertRaises(ValueError):p.output_outside_inputs(out,data)

    def test_rng_restores_python_numpy_and_torch(self):
        state=p.capture_rng('cpu')
        def draw():return p.random.random(),np.random.rand(),torch.rand(3)
        expected=draw();p.restore_rng(state,'cpu');actual=draw()
        self.assertEqual(expected[:2],actual[:2]);self.assertTrue(torch.equal(expected[2],actual[2]))

    def test_test_requires_freeze_before_data_access(self):
        a=p.parser().parse_args(['evaluate','--data','absent','--out','local/test-guard',
            '--checkpoint','absent.pt','--split','test','--device','cpu'])
        with patch.object(p,'inference_identity',return_value={}),patch.object(p,'verify_data') as verify:
            with self.assertRaisesRegex(ValueError,'requires --freeze'):p.evaluate(a)
            verify.assert_not_called()

    def test_frozen_checkpoint_tampering_blocks_test_arrays(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);checkpoint=root/'model.pt';checkpoint.write_bytes(b'fixture hash only')
            data=root/'data';data.mkdir()
            frozen=root/'frozen'
            a=p.parser().parse_args(['freeze','--data',str(data),'--out',str(frozen),
                '--checkpoint',str(checkpoint),'--device','cpu'])
            with patch.object(p,'metadata',return_value=({'split':'hash'},{'test':['held_out']},{'held_out':{'cache_sha256':'hash'}})),patch.object(p,'verify_data') as verify:
                p.freeze(a);verify.assert_not_called()
                checkpoint.write_bytes(b'changed weights')
                a=p.parser().parse_args(['evaluate','--data',str(data),'--out',str(root/'test'),
                    '--checkpoint',str(checkpoint),'--device','cpu','--split','test',
                    '--freeze',str(frozen/'frozen_test_protocol.json')])
                with self.assertRaisesRegex(ValueError,'Frozen checkpoint/settings changed'):p.evaluate(a)
                verify.assert_not_called()

    def test_real_model_pause_resume_prediction_and_metrics(self):
        """Small artificial prepared dataset; integrity verifier is tested separately.

        Exercise actual architecture, sampling, optimizer, RNG resume, full volume
        inference, label-free export and dual-grid evaluation together on CPU.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'data';(data/'cases').mkdir(parents=True)
            split={'train':['train_case',*p.DUPLICATES],'val':['val_case'],'test':['test_case']}
            p.write_json(data/'split.json',split)
            p.write_json(data/'training_sampling_weights.json',{cid:1. for cid in split['train']})
            rng=np.random.default_rng(7);image=rng.normal(size=(2,32,32,32)).astype(np.float32)
            target=np.zeros((32,32,32),np.uint8);target[8:24,8:24,8:24]=1
            for cid in ['train_case','val_case']:
                np.savez_compressed(data/'cases'/f'{cid}.npz',image=image,mask=target,affine=np.eye(4),
                                    original_mask=target,original_mask_affine=np.eye(4))
            # Test array deliberately absent: training/validation must not open it.
            def verify(_,partitions):
                self.assertNotIn('test',partitions)
                return dict(fingerprint='synthetic-fixture',ids=sum([split[k] for k in partitions],[]))
            def args(out):return p.parser().parse_args(['train','--data',str(data),'--out',str(out),
                '--device',os.environ.get('ISLES_TEST_DEVICE','cpu'),'--steps','2','--patch','32','--validation-interval','1',
                '--checkpoint-interval','1','--smoke'])
            baseline=root/'baseline';resumed=root/'resumed'
            with patch.object(p,'verify_data',side_effect=verify):
                p.train(args(baseline))
                original=p.evaluate_model
                def stop_after_validation(*a,**kw):
                    result=original(*a,**kw);(resumed/'STOP_REQUESTED').touch();return result
                with patch.object(p,'evaluate_model',side_effect=stop_after_validation):p.train(args(resumed))
                self.assertEqual(p.torch_load(resumed/'last.pt')['state']['step'],1)
                self.assertFalse((resumed/'completed.json').exists())
                changed=args(resumed);changed.resume=True;changed.patch=48
                with self.assertRaisesRegex(ValueError,'changed'):p.train(changed)
                a=args(resumed);a.resume=True;p.train(a)
                one=p.torch_load(baseline/'last.pt');two=p.torch_load(resumed/'last.pt')
                self.assertEqual(one['sampler_counter'],4);self.assertEqual(one['state']['samples'],two['state']['samples'])
                for key in one['model']:
                    self.assertTrue(torch.allclose(one['model'][key],two['model'][key],atol=1e-6,rtol=1e-5),key)
                for row1,row2 in zip(one['state']['validation'],two['state']['validation']):
                    self.assertAlmostEqual(row1['prepared_dice'],row2['prepared_dice'],places=5)
                del one,two
                input_path=root/'label_free.npz';np.savez_compressed(input_path,image=image,affine=np.eye(4))
                pred=root/'prediction'
                a=p.parser().parse_args(['predict','--input',str(input_path),'--checkpoint',str(resumed/'best.pt'),
                    '--out',str(pred),'--device',os.environ.get('ISLES_TEST_DEVICE','cpu')])
                p.predict(a)
                self.assertFalse(p.read_json(pred/'prediction.json')['labels_read'])
                self.assertTrue((pred/'prepared_prediction.nii.gz').is_file())
                a=p.parser().parse_args(['evaluate','--data',str(data),'--checkpoint',str(resumed/'best.pt'),
                    '--out',str(root/'eval'),'--device',os.environ.get('ISLES_TEST_DEVICE','cpu'),'--save-predictions'])
                p.evaluate(a)
                summary=p.read_json(root/'eval/summary.json')
                self.assertEqual(summary['native']['n_cases'],1)
                self.assertEqual(summary['prepared']['dice'],summary['native']['dice'])
                self.assertTrue((root/'eval/REPORT.md').is_file())


if __name__=='__main__':unittest.main()
