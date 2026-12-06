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
    if not torch.cuda.is_available():raise SystemExit('Activate a working NVIDIA CUDA environment. An existing CPU-only PyTorch is not automatically replaced.')
    print('GPU:',torch.cuda.get_device_name(0),'BF16 supported:',torch.cuda.is_bf16_supported())
    print('Default BF16 matches the new16GB noaug/nodup training. Use the same precision in EVERY command; a precision change requires a NEW output directory.')
