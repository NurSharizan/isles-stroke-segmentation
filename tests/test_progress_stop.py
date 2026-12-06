import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import portable as p


class WindowModel(torch.nn.Module):
    def __init__(self, stop=None):
        super().__init__();self.calls=0;self.stop=stop

    def forward(self,x):
        self.calls+=1
        if self.stop: self.stop.touch()
        return [torch.cat([x[:,:1]*.2,x[:,1:2]*.7],dim=1)]


class ProgressTests(unittest.TestCase):
    def test_window_progress_and_results_match_original_blending(self):
        from monai.inferers import sliding_window_inference
        for shape in [(17,17,17),(35,47,16),(64,33,32)]:
            with self.subTest(shape=shape):
                image=np.random.default_rng(2).normal(size=(2,*shape)).astype(np.float32)
                model=WindowModel();log=io.StringIO()
                with contextlib.redirect_stdout(log):actual=p.margin(model,image,'cpu',32)
                self.assertEqual(model.calls,p.window_count(shape,32))
                self.assertIn(f'{model.calls}/{model.calls} windows (100.0%)',log.getvalue())
                self.assertIn('estimated remaining',log.getvalue())
                with torch.inference_mode():
                    expected=sliding_window_inference(torch.from_numpy(image)[None],(32,)*3,1,
                        lambda w:WindowModel()(w)[0],overlap=.5,mode='gaussian',sw_device='cpu',device='cpu')
                np.testing.assert_array_equal(actual,(expected[0,1]-expected[0,0]).numpy())

    def test_stop_during_first_or_final_window_returns_no_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            stop=Path(tmp)/'STOP_REQUESTED'
            for shape in [(32,32,32),(48,48,48)]:
                stop.unlink(missing_ok=True);model=WindowModel(stop)
                with self.assertRaises(p.StopRequested):p.margin(model,np.ones((2,*shape),np.float32),'cpu',32,stop)
                self.assertEqual(model.calls,1)

    def test_inference_stop_receipt_and_lock_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'output'
            with p.inference_output(out) as stop:
                stop.touch();p.check_stop(stop)
            self.assertEqual(p.read_json(out/'run_status.json')['status'],'stopped')
            self.assertFalse((out/'STOP_REQUESTED').exists())
            self.assertFalse((out/'RUNNING.lock').exists())
            self.assertFalse((out/'prediction.json').exists())


class TinyNet(torch.nn.Module):
    """Control-flow tests use a small network; the existing suite tests real L."""
    def __init__(self):super().__init__();self.layer=torch.nn.Conv3d(2,2,1)
    def forward(self,x):return self.layer(x)


class TinySampler:
    def __init__(self,*_,**__):self.counter=0
    def sample(self):
        index=self.counter;self.counter+=1
        rng=np.random.default_rng(index)
        return rng.normal(size=(2,4,4,4)).astype(np.float32),np.ones((4,4,4),np.uint8),dict(
            case_id='training',draw_index=index,sampling_mode='lesion',center_input_voxels=[1,1,1])


class ResumeValidationTests(unittest.TestCase):
    def test_final_update_survives_validation_pause_and_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'data';data.mkdir()
            p.write_json(data/'split.json',{'train':['training'],'val':['validation'],'test':['heldout']})
            def args(folder):return p.parser().parse_args(['train','--data',str(data),'--out',str(folder),
                '--device','cpu','--steps','1','--smoke'])
            def summary(*a,**kw):return {'prepared':{'dice':.5},'native':{'dice':.5}}
            def loss(output,target,*_):return torch.nn.functional.cross_entropy(output,target)
            with patch.object(p,'verify_data',return_value={'fingerprint':'fixture'}), \
                 patch.object(p,'PortableSampler',TinySampler), \
                 patch('models.build_base',side_effect=lambda *a,**kw:TinyNet()), \
                 patch('objective.loss_fn',side_effect=loss):
                base=root/'baseline'
                with patch.object(p,'evaluate_model',side_effect=summary):p.train(args(base))
                expected=p.torch_load(base/'last.pt')
                for failure in ['pause','exception']:
                    with self.subTest(failure=failure):
                        out=root/failure
                        def interrupted(*a,**kw):
                            saved=p.torch_load(out/'last.pt')
                            self.assertEqual(saved['state']['step'],1)
                            self.assertEqual(saved['state']['pending_validation'],1)
                            self.assertEqual(saved['sampler_counter'],2)
                            self.assertEqual(saved['state']['validation'],[])
                            self.assertFalse((out/'best.pt').exists())
                            if failure=='pause':
                                Path(kw['stop_path']).touch();p.check_stop(kw['stop_path'])
                            raise RuntimeError('simulated validation failure')
                        with patch.object(p,'evaluate_model',side_effect=interrupted):
                            if failure=='pause':p.train(args(out))
                            else:
                                with self.assertRaisesRegex(RuntimeError,'simulated'):p.train(args(out))
                        self.assertFalse((out/'completed.json').exists())
                        self.assertFalse((out/'RUNNING.lock').exists())
                        if failure=='pause':self.assertEqual(p.read_json(out/'run_status.json')['status'],'paused')
                        a=args(out);a.resume=True
                        with patch.object(p,'evaluate_model',side_effect=summary) as evaluate, \
                             patch.object(torch.optim.AdamW,'step',side_effect=AssertionError('Must not retrain final update')):
                            p.train(a)
                        evaluate.assert_called_once()
                        actual=p.torch_load(out/'last.pt')
                        self.assertIsNone(actual['state']['pending_validation'])
                        self.assertEqual(actual['state']['samples'],expected['state']['samples'])
                        self.assertEqual(actual['state']['validation'],expected['state']['validation'])
                        for key,value in actual['model'].items():self.assertTrue(torch.equal(value,expected['model'][key]))
                        self.assertEqual(p.read_json(out/'completed.json')['successful_optimizer_steps'],1)


if __name__=='__main__':unittest.main()
