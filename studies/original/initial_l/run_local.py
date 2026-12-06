"""Local launcher with persistent console log; setup and data checks run separately."""
import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--repo',type=Path,default=ROOT/'EfficientMedNeXt')
    p.add_argument('--stage',choices=['smoke','full'],default='smoke')
    p.add_argument('--augmentation',choices=['on','off'],default='on')
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--steps',type=int)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--run',type=Path)
    a=p.parse_args()
    name=f'L_{a.augmentation}_seed{a.seed}'+('_smoke' if a.stage=='smoke' else '')
    run=a.run.resolve() if a.run else ROOT/'runs'/name
    # Hash verification only here; run verify_data.py explicitly for deep checks.
    subprocess.run([sys.executable,str(ROOT/'verify_data.py'),'--data',str(a.data.resolve()),'--hashes-only'],check=True)
    cmd=[sys.executable,'-u',str(ROOT/'train.py'),'--data',str(a.data.resolve()),
        '--repo',str(a.repo.resolve()),'--run',str(run),'--mode',a.stage,
        '--augmentation',a.augmentation,'--seed',str(a.seed),'--steps',str(a.steps or (10 if a.stage=='smoke' else 45000)),
        '--validate-every',str(10 if a.stage=='smoke' else 500),
        '--save-every',str(5 if a.stage=='smoke' else 100)]
    if a.resume:cmd.append('--resume')
    logs=ROOT/'console_logs';logs.mkdir(exist_ok=True)
    path=logs/f'{run.name}_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}.txt'
    print('Console log:',path,flush=True)
    with path.open('w',encoding='utf-8',buffering=1) as log:
        log.write('Command: '+repr(cmd)+'\n')
        with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                text=True,encoding='utf-8',errors='replace',bufsize=1) as child:
            try:
                for line in child.stdout:
                    print(line,end='',flush=True);log.write(line)
                code=child.wait()
            except KeyboardInterrupt:
                child.terminate()
                try:child.wait(timeout=15)
                except subprocess.TimeoutExpired:child.kill();child.wait()
                print('\nStopped. Resume from the last completed checkpoint; unsaved updates must be replayed.')
                return 130
    if code:print(f'Run failed with code {code}. Read {path}')
    return code

if __name__=='__main__':sys.exit(main())
