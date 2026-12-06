"""Explicit shared numerical settings, AMP and recorded hardware/software."""
import contextlib
import importlib.metadata
import os
import platform
import subprocess
import numpy as np
import torch
import monai

def environment(device='cuda'):
    result=dict(python=platform.python_version(),platform=platform.platform(),torch=str(torch.__version__),
        monai=monai.__version__,numpy=np.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),device=device,
        torch_num_threads=torch.get_num_threads(),torch_num_interop_threads=torch.get_num_interop_threads())
    dependencies={}
    for name in ['scipy','nibabel','pandas','matplotlib','connected-components-3d','fvcore','einops','pypdf','python-pptx','imageio','imageio-ffmpeg']:
        try:dependencies[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:dependencies[name]='missing'
    result['dependencies']=dependencies
    if device=='cuda':
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable. Activate the working NVIDIA GPU environment before running this package.')
        props=torch.cuda.get_device_properties(0)
        result.update(gpu=torch.cuda.get_device_name(0),gpu_total_gib=props.total_memory/1024**3,
            compute_capability=list(torch.cuda.get_device_capability(0)),gpu_uuid=str(getattr(props,'uuid','unavailable')),
            cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES','not set'))
        try:
            result['nvidia_driver']=subprocess.run(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],capture_output=True,text=True,check=True,timeout=10).stdout.strip()
            result['nvidia_driver'] = '\n'.join(sorted(set(result['nvidia_driver'].splitlines())))
        except (OSError,subprocess.SubprocessError):result['nvidia_driver']='not available via nvidia-smi'
    return result

def native_bf16_supported():
    return torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0]>=8 and torch.cuda.is_bf16_supported()

def configure(config,device='cuda'):
    precision=config['precision']
    if precision!='bf16':raise ValueError('This study fixes BF16. FP16 is not an alternative CLI choice.')
    if config['numerical'].get('forward_fp32_retry') or not config['numerical'].get('emergency_checkpoint'):raise ValueError('Strict BF16 forward, FP32 loss, no arithmetic-format fallback required.')
    torch.set_num_threads(config['numerical']['cpu_threads'])
    if device=='cuda':
        environment(device)
        total=torch.cuda.get_device_properties(0).total_memory
        budget=min(config['numerical']['gpu_memory_cap_gib']*1024**3,.90*total)
        torch.cuda.set_per_process_memory_fraction(budget/total,0)
        if precision=='bf16' and not native_bf16_supported():
            raise RuntimeError('Native BF16 GPU required. This package will not switch to FP16 or FP32. Use a supported GPU such as the working RTX 5060 Ti.')
    n=config['numerical'];torch.backends.cudnn.benchmark=n['cudnn_benchmark'];torch.backends.cudnn.deterministic=n['cudnn_deterministic']
    torch.backends.cuda.matmul.allow_tf32=n['allow_tf32'];torch.backends.cudnn.allow_tf32=n['allow_tf32']

def autocast(precision,device='cuda'):
    if device=='cpu':return contextlib.nullcontext()
    if precision!='bf16':raise ValueError('Fixed BF16 required.')
    return torch.autocast('cuda',dtype=torch.bfloat16)

def synchronize(device='cuda'):
    if device=='cuda':torch.cuda.synchronize()

def peaks(device='cuda'):
    return dict(allocated_gib=torch.cuda.max_memory_allocated()/1024**3,reserved_gib=torch.cuda.max_memory_reserved()/1024**3) if device=='cuda' else dict(allocated_gib=0.,reserved_gib=0.)


def numerical_contract(env):
    return {k:v for k,v in env.items() if k not in ['gpu_uuid','platform','cuda_visible_devices','torch_num_interop_threads']}
