"""Run remaining configurations in separate folders, with automatic safe resume."""
import argparse
from pathlib import Path
import subprocess
import sys
from datetime import datetime
ROOT=Path(__file__).resolve().parent
VARIANTS=['M_DWI_ADC','SegResNet_DWI_ADC','L_DWI']

def command(args, variant):
    steps={'smoke':10,'pilot':1000,'full':45000}[args.stage]
    precision=args.precision or ('fp32' if variant=='SegResNet_DWI_ADC' else 'fp16')
    folder=args.runs/f'{variant}_{args.stage}{steps}_{precision}_seed2026'
    cmd=[sys.executable,'-u',str(ROOT/'train.py'),'--variant',variant,
        '--data',str(args.data.resolve()),'--repo',str(args.repo.resolve()),'--run',str(folder.resolve()),
        '--mode','smoke' if args.stage=='smoke' else 'full','--augmentation','on',
        '--steps',str(steps),'--validate-every',str(10 if args.stage=='smoke' else 500),
        '--save-every',str(5 if args.stage=='smoke' else 100),'--seed','2026','--precision',precision]
    if (folder/'last.pt').is_file():cmd.append('--resume')
    return cmd,folder

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--repo',type=Path,default=ROOT/'EfficientMedNeXt_clean')
    p.add_argument('--runs',type=Path,default=ROOT/'runs')
    p.add_argument('--stage',choices=['smoke','pilot','full'],default='smoke')
    p.add_argument('--variants',nargs='+',choices=VARIANTS,default=VARIANTS)
    p.add_argument('--precision',choices=['fp16','fp32'],help='Override default FP16 M/L and FP32 SegResNet.')
    a=p.parse_args()
    subprocess.run([sys.executable,str(ROOT/'verify_data.py'),'--data',str(a.data),'--hashes-only'],check=True)
    logs=a.runs/'console_logs';logs.mkdir(parents=True,exist_ok=True)
    for variant in a.variants:
        cmd,folder=command(a,variant)
        print('Run:',folder,flush=True)
        log=logs/f'{folder.name}_{datetime.now():%Y%m%d_%H%M%S}.txt'
        with log.open('w',encoding='utf-8') as stream:
            stream.write(repr(cmd)+'\n');stream.flush()
            with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
                                  encoding='utf-8',errors='replace',bufsize=1) as child:
                try:
                    for line in child.stdout:
                        print(line,end='',flush=True);stream.write(line);stream.flush()
                    status=child.wait()
                except KeyboardInterrupt:
                    child.terminate()
                    try:child.wait(timeout=15)
                    except subprocess.TimeoutExpired:child.kill();child.wait()
                    raise
        if status:raise SystemExit(f'{variant} stopped. Read {log}. Do not repeatedly retry a numerical failure.')
    print('All requested runs completed. Best checkpoints selected using validation only.')

if __name__=='__main__':main()
