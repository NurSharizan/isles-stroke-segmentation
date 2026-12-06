"""Install pinned project packages, preserving an already working CUDA PyTorch."""
import importlib.util
from pathlib import Path
import subprocess
import sys

if __name__=='__main__':
    if not (3,10)<=sys.version_info[:2]<=(3,12):raise SystemExit('Use Python 3.10, 3.11 or 3.12.')
    if importlib.util.find_spec('torch') is None:
        subprocess.run([sys.executable,'-m','pip','install','torch==2.8.0','--index-url','https://download.pytorch.org/whl/cu128'],check=True)
    subprocess.run([sys.executable,'-m','pip','install','-r',str(Path(__file__).with_name('requirements.txt'))],check=True)
    import torch
    print('PyTorch:',torch.__version__,'CUDA:',torch.cuda.is_available())
    if not torch.cuda.is_available():raise SystemExit('Activate/fix the NVIDIA CUDA environment before training. CPU-only PyTorch is not automatically replaced.')
    print('GPU:',torch.cuda.get_device_name(0),'BF16 supported:',torch.cuda.is_bf16_supported())
    print('LaTeX compiler is needed only to build the final IEEE PDF; see START_HERE.md.')
