"""Desktop NVIDIA-GPU entry point. Inputs are read only; checkpoints stay separate."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent

def invoke(script,*args,cwd=None):
    subprocess.run([sys.executable,str(ROOT/script),*map(str,args)],cwd=str(cwd or ROOT),check=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,default=ROOT/'augmentation_results')
    p.add_argument('--baseline',type=Path,help='Optional old pilot root with both complete C04 seed folders.')
    p.add_argument('--stage',choices=['plan','preview','check','smoke','run','compare','all'],default='all')
    p.add_argument('--profile',choices=['all','A0_current','A1_milder_spatial','A2_stronger_intensity'],default='all')
    a=p.parse_args();base=['--data',a.data.resolve(),'--out',a.out.resolve()]
    if a.baseline:base+=['--baseline',a.baseline.resolve()]
    if a.stage=='compare':invoke('compare_augmentation.py','--study',a.out.resolve());return
    if a.stage in ['check','all']:
        subprocess.run([sys.executable,'-m','unittest','-v','test_augmentation'],cwd=ROOT,check=True)
        subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-v'],cwd=ROOT/'core',check=True)
        invoke('core/preflight.py','--data',a.data.resolve(),'--out',a.out.resolve()/'GPU_PREFLIGHT.json')
    if a.stage in ['preview','all']:invoke('preview_packages.py','--data',a.data.resolve(),'--out',a.out.resolve(),'--count','24')
    if a.stage in ['smoke','all']:invoke('augmentation_study.py',*base,'--smoke')
    if a.stage=='plan':invoke('augmentation_study.py',*base,'--plan-only')
    if a.stage in ['run','all']:invoke('augmentation_study.py',*base,'--profile',a.profile)

if __name__=='__main__':main()
