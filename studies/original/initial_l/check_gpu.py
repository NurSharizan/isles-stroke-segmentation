"""Run a real CUDA convolution and backward pass; no patient data needed."""
import json
import platform
import torch
import monai

if __name__=='__main__':
    print('Python:',platform.python_version(),'PyTorch:',torch.__version__,'MONAI:',monai.__version__)
    if not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable. Check NVIDIA driver and GPU PyTorch installation.')
    p=torch.cuda.get_device_properties(0)
    print(json.dumps(dict(gpu=p.name,memory_gib=p.total_memory/1024**3,
        cuda_runtime=torch.version.cuda,compute_capability=torch.cuda.get_device_capability(0),
        compiled_architectures=torch.cuda.get_arch_list()),indent=2))
    model=torch.nn.Conv3d(2,4,3,padding=1).cuda()
    x=torch.randn(1,2,16,16,16,device='cuda')
    with torch.autocast('cuda',dtype=torch.float16): loss=model(x).float().square().mean()
    loss.backward();torch.cuda.synchronize()
    if not torch.isfinite(loss) or not torch.isfinite(model.weight.grad).all():
        raise RuntimeError('GPU computation failed finite-value checks.')
    print('PASS: CUDA convolution and backward pass.')
