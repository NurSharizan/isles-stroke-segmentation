"""Install dependencies. Preserve installed PyTorch; install CUDA 12.8 torch only if absent."""
import importlib.util
import subprocess
import sys
from pathlib import Path

if __name__=='__main__':
    if not (3,10)<=sys.version_info[:2]<=(3,12):
        raise SystemExit('Use Python 3.10, 3.11 or 3.12 for these pinned dependencies.')
    if importlib.util.find_spec('torch') is None:
        subprocess.run([sys.executable,'-m','pip','install','torch==2.8.0','--index-url','https://download.pytorch.org/whl/cu128'],check=True)
    subprocess.run([sys.executable,'-m','pip','install','-r',str(Path(__file__).with_name('requirements.txt'))],check=True)
    import torch
    print('PyTorch:',torch.__version__,'CUDA available:',torch.cuda.is_available())
    if torch.cuda.is_available(): print('GPU:',torch.cuda.get_device_name(0))
    else: print('Training requires a working NVIDIA CUDA GPU. Resolve CUDA availability before preflight.')
