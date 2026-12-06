"""Four full 45k no-augmentation/exclude-both runs, separate 25-val/50-test evaluation."""
import argparse
from pathlib import Path
import shutil,subprocess,sys
from common import ROOT,VARIANTS,settings,read_json,write_json,code_hashes,sha,digest
from data_checks import verify_data
from training_policy import effective_partition


def invoke(script,*args):subprocess.run([sys.executable,str(ROOT/script),*map(str,args)],cwd=ROOT,check=True)


def snapshot(out):
    dest=out/'source_snapshot';current=code_hashes()
    if (dest/'SOURCE_HASHES.json').exists() and read_json(dest/'SOURCE_HASHES.json')!=current:raise ValueError('Source differs from this study; use a new output folder.')
    for p in ROOT.rglob('*'):
        if not p.is_file() or any(part in ['__pycache__','.git','.venv','venv'] for part in p.relative_to(ROOT).parts):continue
        target=dest/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and p.name!='team.json' and sha(p)!=sha(target):raise ValueError('Snapshot differs: '+str(target))
        if not target.exists():shutil.copyfile(p,target)
    write_json(dest/'SOURCE_HASHES.json',current)


def preflight_matches(out,config,record):
    from runtime import configure,environment,numerical_contract
    configure(config);r=read_json(out/'GPU_PREFLIGHT.json')
    return (r['status']=='pass' and r['source_hashes']==code_hashes() and r['settings_digest']==digest(config)
        and r['numerical_contract']==numerical_contract(environment()) and r['data_fingerprint']==record['fingerprint'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--stage',choices=['check','preview','smoke','train','validate','freeze','test','report','audit','package','analysis-zip','complete'],required=True)
    p.add_argument('--variant',choices=['all']+VARIANTS,default='all');p.add_argument('--precision',choices=['bf16','fp16'],default=None)
    p.add_argument('--recover-previous-runtime',action='store_true',help='Only after confirming the old VM/job has ended; reclaim its training lock.')
    p.add_argument('--test-protocol-frozen',action='store_true',help='Required only for unattended complete stage.')
    a=p.parse_args();data=a.data.resolve();out=a.out.resolve();stage=a.stage
    if out==data or data in out.parents or out==ROOT or ROOT in out.parents or out in ROOT.parents:p.error('Use a NEW results folder outside code and data.')
    if stage=='complete' and (not a.test_protocol_frozen or a.variant!='all'):p.error('complete requires all four models and --test-protocol-frozen.')
    out.mkdir(parents=True,exist_ok=True);config=settings(a.precision);variants=VARIANTS if a.variant=='all' else [a.variant]
    # Author names and a PDF compiler are required only for final documents, not GPU training.
    if stage in ['report','package']:
        names=read_json(ROOT/'team.json')['authors']
        if not 1<=len(names)<=3 or any(not n.strip() or 'FILL_' in n for n in names):raise ValueError('Fill actual team names in team.json before final document generation.')
    if stage in ['check','smoke','train','complete']:
        record=verify_data(data);manifest=out/'verification/train_val.json'
        if manifest.exists() and read_json(manifest)!=record:raise ValueError('Prepared data changed. Use a new study.')
        write_json(manifest,record);snapshot(out)
        policy=effective_partition(data);policy['settings_digest']=digest(config);policy['source_hashes']=code_hashes();policy['signature']=digest(policy)
        if (out/'ACTIVE_DATA_POLICY.json').exists() and read_json(out/'ACTIVE_DATA_POLICY.json')!=policy:raise ValueError('Active data/augmentation/precision policy changed. Use a new study.')
        write_json(out/'ACTIVE_DATA_POLICY.json',policy);write_json(out/'effective_split.json',{k:policy[k] for k in ['train','val','test','excluded_train']})
    if stage in ['check','complete']:
        subprocess.run([sys.executable,'-m','unittest','discover','-s',str(ROOT/'tests'),'-v'],cwd=ROOT,check=True)
        if not (out/'GPU_PREFLIGHT.json').exists() or not preflight_matches(out,config,record):
            if (out/'GPU_PREFLIGHT.json').exists():raise ValueError('Preflight is incompatible with this code/data/GPU type/software/precision. Use the matching runtime or a new study folder.')
            invoke('preflight.py','--data',data,'--manifest',manifest,'--out',out/'GPU_PREFLIGHT.json','--precision',config['precision'])
        else:print('Compatible four-model GPU preflight already passed.',flush=True)
        for variant in VARIANTS:
            profile=out/'preflight_profiles'/f'{variant}.json'
            if not profile.exists():invoke('profile_models.py','--variant',variant,'--out',profile)
            measured=read_json(profile)
            if measured.get('fvcore_error') or measured['arithmetic_unsupported_ops']:raise RuntimeError('Incomplete FLOP profile; fix before training: '+str(profile))
    if stage in ['preview','complete']:invoke('preview_augmentation.py','--data',data,'--out',out/'unaugmented_patch_previews','--count','12','--precision',config['precision'])
    if stage in ['smoke','train','complete']:
        if not preflight_matches(out,config,record):raise ValueError('Matching successful four-model GPU preflight required. Run --stage check first.')
        target=out/'smoke' if stage=='smoke' else out;target.mkdir(exist_ok=True)
        for variant in variants:
            run=target/'runs'/variant;args=['--data',data,'--manifest',manifest,'--out',run,'--variant',variant,'--precision',config['precision']]
            if stage=='smoke':args.append('--smoke')
            if (run/'last.pt').exists():args.append('--resume')
            if a.recover_previous_runtime:args.append('--recover-previous-runtime')
            invoke('train.py',*args)
            from evaluate_models import evaluate_all
            evaluate_all(data,target,'val',[variant],stage=='smoke')
    if stage=='validate':
        from evaluate_models import evaluate_all
        evaluate_all(data,out,'val',variants,False)
    if stage in ['freeze','complete']:
        from evaluate_models import freeze
        freeze(data,out)
    if stage in ['test','complete']:
        from evaluate_models import evaluate_all
        evaluate_all(data,out,'test',None,False)
    if stage in ['report','complete']:
        invoke('make_report.py','--out',out,'--source-only');invoke('make_presentation.py','--out',out);invoke('make_demo.py','--out',out);invoke('finalize_report.py','--out',out)
    if stage in ['audit','complete']:invoke('audit_submission.py','--out',out,'--strict')
    if stage in ['package','complete']:invoke('package_submission.py','--out',out)
    if stage=='analysis-zip':invoke('export_analysis.py','--out',out)
    print('Finished stage:',stage,flush=True)

if __name__=='__main__':
    # Protect all stages, not only individual training jobs.
    import socket
    from run_lock import claim_lock
    preliminary=argparse.ArgumentParser(add_help=False);preliminary.add_argument('--out',type=Path);preliminary.add_argument('--recover-previous-runtime',action='store_true')
    known,_=preliminary.parse_known_args()
    if known.out is None:main()
    else:
        folder=known.out.resolve();folder.mkdir(parents=True,exist_ok=True);path=folder/'RUNNING.lock'
        if path.exists() and known.recover_previous_runtime:
            old=read_json(path)
            if old.get('host')!=socket.gethostname():
                write_json(folder/'recovered_previous_orchestrator_lock.json',old);path.unlink()
        lock=claim_lock(folder,True)
        try:main()
        finally:
            if lock.exists():lock.unlink()

