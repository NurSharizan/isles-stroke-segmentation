"""Validate prepared files and perform one real-patch 96-cubed GPU backward pass."""
import argparse
from pathlib import Path
import numpy as np
import torch
from common import ROOT,verify_data,read_json,write_json
from augment import PatchSampler
from model import build_model
from engine import loss_fn

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('preflight_result.json'));a=p.parse_args()
    result=verify_data(a.data)
    if not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable. Enable a GPU runtime/install a compatible CUDA PyTorch wheel.')
    sampler=PatchSampler(a.data,read_json(ROOT/'augmentation_config.json'),2026,True)
    image,mask,meta=sampler.sample();model=build_model().cuda().train()
    x=torch.from_numpy(image)[None].cuda();y=torch.from_numpy(mask.astype(np.int64))[None].cuda()
    with torch.autocast('cuda',dtype=torch.float16):
        outputs=model(x);loss=loss_fn(outputs,y)
    if not torch.isfinite(loss):raise RuntimeError('Preflight produced nonfinite loss.')
    loss.backward()
    gradients=[p.grad for p in model.parameters() if p.grad is not None]
    if not gradients or not all(torch.isfinite(g).all() for g in gradients) or not any(g.abs().sum()>0 for g in gradients):
        raise RuntimeError('Preflight gradients are nonfinite or all zero.')
    result.update(gpu=torch.cuda.get_device_name(0),input_shape=list(x.shape),output_shapes=[list(t.shape) for t in outputs],
        parameters=sum(p.numel() for p in model.parameters()),loss=float(loss.item()),sample=meta,
        note='One GPU backward pass; smoke runs are still required before the full factorial pilot.')
    write_json(a.out,result);print('PASS:',a.out)
