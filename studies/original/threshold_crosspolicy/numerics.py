"""Fixed BF16 CUDA forward, FP32 loss/reductions. No forward precision fallback."""
import contextlib
import torch
from models import output_list
from objective import loss_fn
POLICY=dict(forward='BF16 CUDA autocast',parameters_optimizer='FP32',loss='FP32',fallback='STOP on nonfinite values',CPU='FP32 technical tests only')
def context(precision,device):
    if precision!='bf16':raise ValueError('Precision is fixed to BF16.')
    return torch.autocast('cuda',dtype=torch.bfloat16) if device=='cuda' else contextlib.nullcontext()
def finite_outputs(outputs):return all(bool(torch.isfinite(v).all()) for v in output_list(outputs))
def safe_loss(model,x,target,variant,config,device='cuda'):
    with context(config['precision'],device):outputs=model(x)
    if not finite_outputs(outputs):raise RuntimeError('Nonfinite BF16 logits. No optimizer update or precision fallback.')
    loss=loss_fn(outputs,target,variant,config)
    if not bool(torch.isfinite(loss)):raise RuntimeError('Nonfinite FP32 loss. No label/precision replacement.')
    return loss,dict(fp32_retry=False,requested_precision='bf16',output_shapes=[list(v.shape) for v in output_list(outputs)])
def safe_predict(model,x,precision,device='cuda'):
    with context(precision,device):outputs=model(x)
    if not finite_outputs(outputs):raise RuntimeError('Nonfinite BF16 inference logits. No fallback.')
    return output_list(outputs),False
