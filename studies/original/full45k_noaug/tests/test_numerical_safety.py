"""Fallback, failure recovery and patient resume tests; synthetic CPU data only."""
import argparse,copy,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from common import ROOT,settings,read_json,write_json,torch_load
from numerics import safe_loss,safe_predict
from test_training_resume import ToySampler
import train

class Flaky(torch.nn.Module):
 def __init__(self,always=False):
  super().__init__();self.conv=torch.nn.Conv3d(2,2,1);self.calls=0;self.always=always
 def forward(self,x):
  self.calls+=1;y=self.conv(x)
  return y*float('inf') if self.always or self.calls==1 else y

class NumericalTests(unittest.TestCase):
 def test_finite_loss_with_empty_targets(self):
  model=torch.nn.Conv3d(2,2,1);x=torch.randn(1,2,8,8,8);y=torch.zeros(1,8,8,8,dtype=torch.long)
  loss,event=safe_loss(model,x,y,'SegResNet_DWI_ADC',settings(),'cpu');loss.backward()
  self.assertFalse(event['fp32_retry']);self.assertTrue(torch.isfinite(loss));self.assertTrue(torch.isfinite(model.weight.grad).all())
 def test_forward_fp32_retry_preserves_weights_and_has_gradients(self):
  model=Flaky();original={k:v.clone() for k,v in model.state_dict().items()}
  x=torch.randn(1,2,8,8,8);y=torch.zeros(1,8,8,8,dtype=torch.long)
  loss,event=safe_loss(model,x,y,'SegResNet_DWI_ADC',settings(),'cpu');loss.backward()
  self.assertEqual(model.calls,2);self.assertTrue(event['fp32_retry']);self.assertTrue(torch.isfinite(loss))
  for k,v in model.state_dict().items():torch.testing.assert_close(v,original[k],atol=0,rtol=0)
  self.assertTrue(torch.isfinite(model.conv.weight.grad).all());self.assertTrue(model.conv.weight.grad.abs().sum()>0)
 def test_failed_retry_does_not_invent_a_loss_or_prediction(self):
  x=torch.randn(1,2,8,8,8);y=torch.zeros(1,8,8,8,dtype=torch.long)
  with self.assertRaises(RuntimeError):safe_loss(Flaky(True),x,y,'SegResNet_DWI_ADC',settings(),'cpu')
  with self.assertRaises(RuntimeError):safe_predict(Flaky(True),x,'fp16','cpu')
 def test_inference_retry_is_counted(self):
  values,retry=safe_predict(Flaky(),torch.randn(1,2,8,8,8),'fp16','cpu')
  self.assertTrue(retry);self.assertTrue(torch.isfinite(values[0]).all())
 def test_emergency_checkpoint_before_first_periodic_save_and_resume(self):
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);data=root/'data';data.mkdir();write_json(data/'split.json',read_json(ROOT/'reference_split.json'))
   c=copy.deepcopy(settings());c['checkpoint_interval']=100
   record=dict(partitions=['train','val'],test_arrays_opened=False,fingerprint='synthetic safety fixture',metadata_hashes={})
   def args(out,resume=False):return argparse.Namespace(data=data,out=out,manifest=root/'manifest',variant='SegResNet_DWI_ADC',precision=None,smoke=True,device='cpu',resume=resume)
   calls=[0]
   def fail_after_two(*a,**k):
    calls[0]+=1
    if calls[0]==5:raise RuntimeError('synthetic nonfinite model failure')
    return safe_loss(*a,**k)
   ToySampler.interrupt_at=None
   with patch.object(train,'settings',return_value=c),patch.object(train,'check_record',return_value=record),patch.object(train,'PatchSampler',ToySampler),patch.object(train,'build_base',side_effect=lambda *a,**k:torch.nn.Conv3d(2,2,1)),patch.object(train,'validation',return_value={'prepared':{'dice':.5},'native':{'dice':.5}}):
    train.run(args(root/'full'))
    with patch.object(train,'safe_loss',side_effect=fail_after_two):
     with self.assertRaises(RuntimeError):train.run(args(root/'resumed'))
    p=torch_load(root/'resumed/last.pt');self.assertEqual(p['state']['step'],2);self.assertEqual(p['sampler_counter'],4)
    self.assertTrue((root/'resumed/numerical_failure.json').is_file())
    train.run(args(root/'resumed',True))
   a=torch_load(root/'full/last.pt');b=torch_load(root/'resumed/last.pt')
   for k in a['model']:torch.testing.assert_close(a['model'][k],b['model'][k],atol=0,rtol=0)
   self.assertEqual(b['state']['step'],10);self.assertEqual(b['sampler_counter'],20)

if __name__=='__main__':unittest.main()

class HardwareSelectionTests(unittest.TestCase):
 def test_auto_bf16_requires_native_hardware(self):
  from runtime import native_bf16_supported
  with patch('torch.cuda.is_available',return_value=True),patch('torch.cuda.is_bf16_supported',return_value=True):
   with patch('torch.cuda.get_device_capability',return_value=(7,0)):self.assertFalse(native_bf16_supported())
   with patch('torch.cuda.get_device_capability',return_value=(8,6)):self.assertTrue(native_bf16_supported())
