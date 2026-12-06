"""Install pinned study dependencies while preserving working CUDA PyTorch."""
from pathlib import Path
import importlib.util,subprocess,sys

if __name__=='__main__':
    if not (3,10)<=sys.version_info[:2]<=(3,12):
        raise SystemExit('Use Python3.10-3.12, recommended3.11. These dependency pins do not support the newer Colab Python3.13 environment.')
    if importlib.util.find_spec('torch') is None:
        subprocess.run([sys.executable,'-m','pip','install','torch==2.8.0','--index-url','https://download.pytorch.org/whl/cu128'],check=True)
    subprocess.run([sys.executable,'-m','pip','install','-r',str(Path(__file__).with_name('requirements.txt'))],check=True)
    import torch
    print('PyTorch:',torch.__version__,'CUDA available:',torch.cuda.is_available())
    if tuple(map(int,torch.__version__.split('+')[0].split('.')[:2]))<(2,5):raise SystemExit('PyTorch2.5 or newer required by the tested torch.amp API; use the pinned new environment.')
    if not torch.cuda.is_available():raise SystemExit('Activate a working NVIDIA CUDA environment. An existing CPU-only PyTorch is not automatically replaced.')
    print('GPU:',torch.cuda.get_device_name(0),'BF16 supported:',torch.cuda.is_bf16_supported())
    if torch.cuda.get_device_capability(0)[0]<8 or not torch.cuda.is_bf16_supported():raise SystemExit('Native BF16 hardware required. This study will not switch precision.')
    print('BF16 is fixed for all new GPU training/inference. FP32 loss/optimizer is intentional; no FP16 or FP32-forward fallback.')
