"""Matched-centre, training-only previews for the three packages; no model training."""
import argparse
from pathlib import Path
import subprocess
import sys
from profiles import profiles
from augmentation_study import create_implementation

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--count',type=int,default=24);a=p.parse_args()
    if a.out.resolve().is_relative_to(a.data.resolve()):raise ValueError('Keep output outside the prepared data.')
    for profile in profiles():
        implementation=create_implementation(a.out,profile)
        subprocess.run([sys.executable,str(implementation/'preview_augmentation.py'),'--data',str(a.data),
            '--out',str(a.out/'previews'/profile),'--count',str(a.count)],check=True)
    print('Training-only previews saved in',a.out/'previews')
