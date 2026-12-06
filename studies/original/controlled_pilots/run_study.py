"""Launch 8 conditions x 2 seeds, safe resume, best validation exports and analysis."""
import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from common import ROOT,conditions,verify_data,write_json,write_csv,read_json,code_hashes

def launch(command,log):
    print('Running:', ' '.join(str(x) for x in command),flush=True)
    with Path(log).open('w',encoding='utf-8') as stream:
        stream.write(repr([str(x) for x in command])+'\n');stream.flush()
        with subprocess.Popen([str(x) for x in command],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
            text=True,encoding='utf-8',errors='replace',bufsize=1) as child:
            try:
                for line in child.stdout:print(line,end='',flush=True);stream.write(line);stream.flush()
                status=child.wait()
            except KeyboardInterrupt:
                child.terminate()
                try:child.wait(timeout=15)
                except subprocess.TimeoutExpired:child.kill();child.wait()
                raise
    if status:raise SystemExit(f'Process stopped with exit {status}. Read {log}; do not blindly retry numerical failures.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=[2026,2027])
    p.add_argument('--conditions',nargs='+',choices=[x['condition'] for x in conditions()])
    p.add_argument('--steps',type=int,default=2000);p.add_argument('--precision',choices=['fp16','fp32'],default='fp16')
    p.add_argument('--smoke',action='store_true');p.add_argument('--dry-run',action='store_true')
    p.add_argument('--save-all-predictions',action='store_true',help='Also save predictions at every intermediate evaluation.')
    a=p.parse_args()
    if a.steps<4 or len(a.seeds)!=len(set(a.seeds)):raise ValueError('Invalid steps or repeated seeds.')
    # Full design is always recorded even when distributing conditions among teammates.
    design=[dict(**c,seed=seed) for seed in a.seeds for c in conditions()]
    print(f'Full design: {len(design)} runs, {len(design)*(10 if a.smoke else a.steps):,} successful updates.')
    for c in conditions():print(c['condition'],c)
    if a.dry_run:return
    import torch
    import monai
    import numpy as np
    if not torch.cuda.is_available():raise RuntimeError('CUDA required. Use --dry-run to inspect the plan without a GPU.')
    a.out=a.out.resolve()
    if a.out.is_relative_to(a.data.resolve()):raise ValueError('Output must be outside the prepared-data directory.')
    a.out.mkdir(parents=True,exist_ok=True)
    verification=verify_data(a.data);manifest=a.out/'verified_data.json'
    identity=dict(steps=10 if a.smoke else a.steps,smoke=a.smoke,seeds=a.seeds,precision=a.precision,
        gpu=torch.cuda.get_device_name(0),code_hashes=code_hashes(),data_fingerprint=verification['fingerprint'],
        versions=dict(torch=torch.__version__,monai=monai.__version__,numpy=np.__version__))
    identity_path=a.out/'study_config.json'
    if identity_path.exists() and read_json(identity_path)!=identity:
        raise ValueError('This output folder belongs to another study configuration. Use a fresh folder.')
    write_json(identity_path,identity);write_json(manifest,verification);write_csv(a.out/'design.csv',design)
    logs=a.out/'console_logs';logs.mkdir(exist_ok=True)
    for item in design:
        cid=item['condition'];seed=item['seed']
        if a.conditions and cid not in a.conditions:continue
        folder=a.out/'runs'/f'{cid}_seed{seed}'
        stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
        command=[sys.executable,'-u',ROOT/'train.py','--data',a.data.resolve(),'--manifest',manifest,
            '--out',folder,'--condition',cid,'--seed',seed,'--steps',a.steps,'--precision',a.precision]
        if a.smoke:command+=['--smoke']
        if a.save_all_predictions:command+=['--save-predictions']
        if (folder/'last.pt').exists():command+=['--resume']
        if not (folder/'completed.json').exists():launch(command,logs/f'{cid}_seed{seed}_{stamp}_train.txt')
        best_out=folder/'best_evaluation'
        if not (best_out/'COMPLETE.json').exists():
            launch([sys.executable,'-u',ROOT/'evaluate_checkpoint.py','--data',a.data.resolve(),
                '--manifest',manifest,'--checkpoint',folder/'best.pt','--out',best_out],
                logs/f'{cid}_seed{seed}_{stamp}_best_validation.txt')
    if not a.smoke:
        if not (a.out/'model_profile.json').exists():
            launch([sys.executable,ROOT/'profile_model.py','--out',a.out/'model_profile.json'],logs/f'{stamp}_flops.txt')
        launch([sys.executable,ROOT/'analyze.py','--study',a.out],logs/f'{stamp}_analysis.txt')
    print('Done. Rerun the same command to resume or complete remaining runs.',flush=True)

if __name__=='__main__':main()
