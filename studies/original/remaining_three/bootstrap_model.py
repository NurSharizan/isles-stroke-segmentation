"""Fetch the authors' complete repository at the project commit; preserve its license."""
import argparse
from pathlib import Path
import shutil
import subprocess

COMMIT='803f7efed9b728ac93ae4e0d8a2602501135241f'
URL='https://github.com/SLDGroup/EfficientMedNeXt.git'

def setup(destination):
    destination=Path(destination).resolve()
    if not shutil.which('git'): raise RuntimeError('Install Git, then reopen the terminal.')
    if not destination.exists():
        subprocess.run(['git','clone',URL,str(destination)],check=True)
    if not (destination/'.git').exists():
        raise RuntimeError('Destination is not a Git clone; use a new destination.')
    dirty=subprocess.check_output(['git','-C',str(destination),'status','--porcelain'],text=True)
    if dirty.strip(): raise RuntimeError('Repository has changes; use a new destination to preserve them.')
    known=subprocess.run(['git','-C',str(destination),'cat-file','-e',COMMIT+'^{commit}'],capture_output=True)
    if known.returncode:
        subprocess.run(['git','-C',str(destination),'fetch','origin',COMMIT],check=True)
    subprocess.run(['git','-C',str(destination),'checkout','--detach',COMMIT],check=True)
    actual=subprocess.check_output(['git','-C',str(destination),'rev-parse','HEAD'],text=True).strip()
    if actual!=COMMIT: raise RuntimeError('Repository commit verification failed.')
    print('PASS: pinned architecture repository:',destination)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parent/'EfficientMedNeXt')
    setup(p.parse_args().repo)
