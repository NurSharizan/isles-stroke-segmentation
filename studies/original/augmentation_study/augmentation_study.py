"""Fresh 3-package comparison, fixed C04 policy. Original data are read only."""
import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from profiles import ROOT,profiles,DESCRIPTIONS

sys.path.insert(0,str(ROOT/'core'))
from common import conditions,read_json,write_json,write_csv,sha,digest,verify_data,code_hashes

POLICY=next(c for c in conditions() if c['condition']=='C04')

def expected_core_hashes(profile):
    expected=code_hashes().copy()
    expected['augmentation_config.json']=hashlib.sha256(json.dumps(profiles()[profile],indent=2).encode()).hexdigest()
    return expected

def execute(command,log):
    log=Path(log);log.parent.mkdir(parents=True,exist_ok=True)
    print('Running:', ' '.join(map(str,command)),flush=True)
    with log.open('w',encoding='utf-8') as stream:
        stream.write(repr([str(x) for x in command])+'\n');stream.flush()
        with subprocess.Popen([str(x) for x in command],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                text=True,encoding='utf-8',errors='replace',bufsize=1) as child:
            try:
                for line in child.stdout:print(line,end='',flush=True);stream.write(line);stream.flush()
                code=child.wait()
            except KeyboardInterrupt:
                child.terminate()
                try:child.wait(timeout=15)
                except subprocess.TimeoutExpired:child.kill();child.wait()
                raise
    if code:raise RuntimeError(f'Command failed ({code}). Read {log}. Resolve the cause before continuing.')

def template_files():
    return [p for p in (ROOT/'core').rglob('*') if p.is_file() and '__pycache__' not in p.parts
            and p.suffix!='.pyc' and p.name!='MANIFEST_SHA256.json']

def create_implementation(out,profile):
    destination=Path(out)/'implementations'/profile
    expected={}
    for source in template_files():
        relative=source.relative_to(ROOT/'core');data=source.read_bytes()
        if str(relative)=='augmentation_config.json':data=json.dumps(profiles()[profile],indent=2).encode()
        expected[str(relative).replace('\\','/')]=hashlib.sha256(data).hexdigest()
        target=destination/relative
        if target.exists():
            if sha(target)!=expected[str(relative).replace('\\','/')]:
                raise ValueError(f'Existing implementation changed: {target}. Use a new study folder.')
        else:target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
    write_json(destination/'IMPLEMENTATION_SHA256.json',expected)
    return destination

def compatible_baseline(source,identity,seed,validation_ids):
    """Validate an old C04 result without loading or executing its checkpoint."""
    source=Path(source)/'runs'/f'C04_seed{seed}'
    cfg=read_json(source/'config.json');done=read_json(source/'completed.json')
    checks={
        'condition':cfg['condition']==POLICY,
        'seed':cfg['seed']==seed,
        'full_2000_budget':cfg['steps']==2000 and done['successful_optimizer_steps']==2000 and not cfg['smoke'],
        'current_augmentation':cfg['augmentation_config']==dict(profiles()['A0_current'],seed=seed),
        'data':cfg['data_fingerprint']==identity['data_fingerprint'],
        'versions':cfg['versions']==identity['versions'],
        'gpu':cfg['gpu']==identity['gpu'],
        'precision':cfg['precision']==identity['precision'],
        'validation_ids':cfg['validation_ids']==validation_ids,
        'checkpoints':cfg['milestones']==[1000,1500,2000],
        'known_original_code':cfg['code_hashes']==read_json(ROOT/'LEGACY_CORE_HASHES.json')}
    failed=[k for k,v in checks.items() if not v]
    if failed:raise ValueError('Old C04 is not a matched baseline: '+', '.join(failed)+'. Omit --baseline and use a NEW output folder to train all three packages on this GPU.')
    for step in [1000,1500,2000]:
        for grid in ['prepared','native']:
            with (source/f'evaluation_step_{step}'/f'{grid}_per_case.csv').open(newline='') as f:rows=list(csv.DictReader(f))
            if len(rows)!=25 or {r['case_id'] for r in rows}!=set(validation_ids):raise ValueError('Old baseline patient coverage differs.')
    if not (source/'best_evaluation/COMPLETE.json').is_file():raise ValueError('Old C04 best-checkpoint evaluation is missing.')
    return source

def import_baseline(source,out,seed,identity,validation_ids):
    source=compatible_baseline(source,identity,seed,validation_ids)
    destination=Path(out)/'runs'/'A0_current'/f'seed{seed}'
    paths=[source/'config.json',source/'completed.json',source/'training_loss.csv',source/'validation_history.csv']
    for step in [1000,1500,2000]:paths+=list((source/f'evaluation_step_{step}').glob('*.csv'))
    paths+=list((source/'best_evaluation').glob('*.csv'))+[source/'best_evaluation/COMPLETE.json']
    hashes={}
    for p in paths:
        relative=p.relative_to(source);target=destination/relative
        if target.exists() and sha(target)!=sha(p):raise ValueError(f'Conflicting baseline import: {target}')
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():shutil.copyfile(p,target)
        hashes[str(relative)]=sha(p)
    write_json(destination/'REUSED_BASELINE.json',dict(original_source=str(source),copied_sha256=hashes,
        note='Results only; no old weights loaded. Hardware, software, data, seeds and metric protocol matched.'))
    return destination

def run(args):
    import torch,monai,numpy as np
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable: activate the working NVIDIA CUDA PyTorch environment on this computer.')
    data=Path(args.data).resolve();out=Path(args.out).resolve()
    if out.is_relative_to(data):raise ValueError('Results must be outside prepared data.')
    if args.smoke:out=out/'smoke'
    out.mkdir(parents=True,exist_ok=True)
    verification=verify_data(data);write_json(out/'verified_data.json',verification)
    identity=dict(steps=10 if args.smoke else 2000,seeds=[2026,2027],precision='fp16',
        gpu=torch.cuda.get_device_name(0),versions=dict(torch=torch.__version__,monai=monai.__version__,numpy=np.__version__),
        data_fingerprint=verification['fingerprint'],policy=POLICY,profiles=profiles(),
        core_hashes=code_hashes(),driver_hashes={p.name:sha(p) for p in ROOT.glob('*.py')},
        baseline_source=str(Path(args.baseline).resolve()) if args.baseline and not args.smoke else None,
        smoke=args.smoke)
    path=out/'augmentation_study.json'
    if path.exists() and read_json(path)!=identity:raise ValueError('Study environment/config/data changed. Use the same settings or a new result folder.')
    write_json(path,identity)
    write_csv(out/'design.csv',[dict(profile=p,seed=s,description=DESCRIPTIONS[p],n_train=173,steps=identity['steps'])
        for s in ([2026] if args.smoke else identity['seeds']) for p in profiles()])
    if args.baseline and not args.smoke:
        # Validate both old seeds before starting any new training.
        for seed in identity['seeds']:compatible_baseline(args.baseline,identity,seed,read_json(data/'split.json')['val'])
        for seed in identity['seeds']:import_baseline(args.baseline,out,seed,identity,read_json(data/'split.json')['val'])
    selected=list(profiles()) if args.profile=='all' else [args.profile]
    print('Data policy: remove duplicate records; retain both empty training masks. Validation and test membership unchanged.',flush=True)
    todo=[(p,s) for p in selected for s in ([2026] if args.smoke else identity['seeds'])
        if not (p=='A0_current' and args.baseline and not args.smoke)
        and not (out/'runs'/p/f'seed{s}'/'completed.json').exists()]
    print(f'New training runs pending in this selection: {len(todo)}; successful updates: {len(todo)*identity["steps"]:,}.',flush=True)
    if args.plan_only:
        print('Plan only: no training started.',flush=True);return
    for profile in selected:
        if profile=='A0_current' and args.baseline and not args.smoke:print('A0_current: matched old baseline reused.');continue
        implementation=create_implementation(out,profile)
        for seed in ([2026] if args.smoke else identity['seeds']):
            folder=out/'runs'/profile/f'seed{seed}';stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
            if not (folder/'completed.json').exists():
                command=[sys.executable,'-u',implementation/'train.py','--data',data,'--manifest',out/'verified_data.json',
                    '--out',folder,'--condition','C04','--seed',seed,'--steps','2000','--precision','fp16']
                if args.smoke:command+=['--smoke']
                if (folder/'last.pt').exists():command+=['--resume']
                execute(command,out/'logs'/f'{profile}_{seed}_{stamp}_train.txt')
            if not (folder/'best_evaluation/COMPLETE.json').exists():
                execute([sys.executable,'-u',implementation/'evaluate_checkpoint.py','--data',data,
                    '--manifest',out/'verified_data.json','--checkpoint',folder/'best.pt','--out',folder/'best_evaluation'],
                    out/'logs'/f'{profile}_{seed}_{stamp}_evaluate.txt')
    if not args.smoke:
        execute([sys.executable,ROOT/'compare_augmentation.py','--study',out],out/'logs'/f'{datetime.now():%Y%m%d_%H%M%S}_comparison.txt')
    print('Saved results:',out,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--profile',choices=['all']+list(DESCRIPTIONS),default='all')
    p.add_argument('--baseline',type=Path,help='Optional previous study root containing both complete C04 seed folders.')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--plan-only',action='store_true')
    run(p.parse_args())
