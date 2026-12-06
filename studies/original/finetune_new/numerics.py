"""Declared AMP-first arithmetic, FP32 retry, and explicit diagnostic events.

The SAME inputs/model/parameters and RNG are used on retry. No case is dropped,
no loss is clipped/replaced, and the optimizer is not stepped on an invalid loss.
"""
import contextlib
import torch
from models import output_list
from objective import loss_fn

POLICY={
 'forward':'BF16 on supported GPUs or explicit FP16, with FP32 loss; nonfinite AMP logits/loss retry SAME microbatch in FP32 before any optimizer step.',
 'inference':'Use trained AMP precision first; retry each nonfinite output window in FP32; count every retry and include its time/memory.',
 'gradient':'FP16 GradScaler may skip/replay an entire update; restore draw counter and RNG, zero gradients, count ONLY successful updates.',
 'failure':'If FP32 also fails, abort visibly after an emergency pre-update checkpoint; preserve failing sample and reason.',
 'no_data_changes':True,
}

def random_state(device):
 return (torch.get_rng_state().clone(),torch.cuda.get_rng_state_all() if device=='cuda' else [])

def restore_random(state):
 torch.set_rng_state(state[0])
 if state[1]:torch.cuda.set_rng_state_all(state[1])

def context(precision,device):
 if device!='cuda' or precision=='fp32':return torch.autocast(device_type=device,enabled=False) if device in ('cuda','cpu') else contextlib.nullcontext()
 return torch.autocast('cuda',dtype=torch.bfloat16 if precision=='bf16' else torch.float16)

def finite_outputs(outputs):
 return all(bool(torch.isfinite(v).all()) for v in output_list(outputs))

def safe_loss(model,x,target,variant,config,device='cuda'):
 precision=config['precision'];rng=random_state(device)
 with context(precision,device):
  outputs=model(x);valid=finite_outputs(outputs)
  loss=loss_fn(outputs,target,variant,config) if valid else None
 if valid and bool(torch.isfinite(loss)):
  return loss,dict(fp32_retry=False,requested_precision=precision,output_shapes=[list(v.shape) for v in output_list(outputs)])
 reason='nonfinite AMP logits' if not valid else 'nonfinite AMP loss'
 del outputs,loss
 restore_random(rng)
 if not bool(torch.isfinite(x).all()):raise RuntimeError('Nonfinite input; FP32 retry cannot fix corrupted input.')
 if not all(bool(torch.isfinite(p).all()) for p in model.parameters()):raise RuntimeError('Nonfinite model parameters before optimizer update.')
 with context('fp32',device):
  outputs=model(x.float());valid=finite_outputs(outputs)
  loss=loss_fn(outputs,target,variant,config) if valid else None
 if not valid or not bool(torch.isfinite(loss)):
  raise RuntimeError(reason+'; same-microbatch FP32 retry also nonfinite. No optimizer update allowed.')
 return loss,dict(fp32_retry=True,requested_precision=precision,reason=reason,retry_precision='fp32',output_shapes=[list(v.shape) for v in output_list(outputs)])

def safe_predict(model,x,precision,device='cuda'):
 with context(precision,device):outputs=model(x)
 values=output_list(outputs)
 if finite_outputs(values):return values,False
 del outputs,values
 with context('fp32',device):outputs=model(x.float())
 values=output_list(outputs)
 if not finite_outputs(values):raise RuntimeError('Inference logits nonfinite in AMP and FP32; evaluation stopped without inventing a prediction.')
 return values,True
