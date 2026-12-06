"""Run inside a new Python 3.11 virtual environment; downloads GPU dependencies."""
from pathlib import Path
import subprocess
import sys

if __name__ == '__main__':
    if sys.version_info[:2] != (3, 11):
        raise SystemExit('Use Python 3.11 for the documented local environment.')
    if sys.prefix == sys.base_prefix:
        raise SystemExit('Create a virtual environment first; see START_HERE.txt.')
    root = Path(__file__).resolve().parent
    for args in [
        ['-m','pip','install','--upgrade','pip'],
        ['-m','pip','install','torch==2.8.0','--index-url','https://download.pytorch.org/whl/cu128'],
        ['-m','pip','install','-r',str(root/'requirements.txt')],
        ['-m','pip','check'],
    ]:
        subprocess.run([sys.executable] + args, check=True)
    print('Environment installed. Next run bootstrap_model.py and check_gpu.py.')
