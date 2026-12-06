"""One GPU process, BF16 only. Screening and optional fresh factorial runs."""
import argparse,copy,gc,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
from common import ROOT,read_json,write_json,save_checkpoint,digest,sha,torch_load
from runtime import configure,environment
from finetune_protocol import create,verify_partition,check_completed
from finetune_utils import ARMS,METHODS,source_hashes,seed_all,checkpoint_path,existing_receipt
from finetune_model import load_base
from finetune_train import run_arm,optimizer_for,update
from finetune_eval import evaluate_method,profile
from study_sampler import StudySampler
from run_lock import claim_lock

FACTORIAL={
 'F0_aug_on_keep':dict(augmentation=True,keep_duplicates=True),
 'F1_aug_off_keep':dict(augmentation=False,keep_duplicates=True),
 'F2_aug_on_drop':dict(augmentation=True,keep_duplicates=False),
 'F3_aug_off_drop':dict(augmentation=False,keep_duplicates=False),
}

def baseline_reproduction(out,p,partition):
    """Report historical same-checkpoint drift; stop material drift before training/test comparison."""
    import pandas as pd
    rows=[]
    for grid in ['native','prepared']:
        old=ROOT/'baseline_reference'/partition/f'L_DWI_ADC_{grid}.csv'
        if not old.exists():raise FileNotFoundError('Missing pinned baseline reference: '+str(old))
        a=pd.read_csv(old).set_index('case_id').loc[p[partition+'_ids']]
        b=pd.read_csv(Path(out)/'evaluations'/partition/'baseline'/(grid+'_per_case.csv')).set_index('case_id').loc[p[partition+'_ids']]
        for metric in ['dice','lesion_f1','avd_ml','ald','hd95_mm']:
            d=(b[metric]-a[metric]).dropna()
            rows.append(dict(grid=grid,metric=metric,n_pairs=len(d),mean_delta=float(d.mean()),max_absolute_delta=float(d.abs().max())))
    review=any(abs(r['mean_delta'])>.001 for r in rows if r['metric']=='dice')
    write_json(Path(out)/'evaluations'/partition/'baseline_reproduction.json',dict(comparisons=rows,review_required=review,mean_Dice_stop_threshold=.001,original_precision='bf16',current_precision='bf16'))
    if review:raise ValueError('Same-checkpoint baseline Dice drift exceeds0.001. Inspect data/software/GPU/evaluator before comparing conditions; no automatic precision change.')

def protocol(out):
    p=read_json(Path(out)/'STUDY_PROTOCOL.json')
    if p['source_hashes']!=source_hashes():raise ValueError('Source changed. Restore exact saved code or start a new study.')
    return p

def preflight(data,out,p):
    path=Path(out)/'GPU_PREFLIGHT.json'
    if path.exists():
        saved=read_json(path)
        if saved['study_signature']!=p['signature'] or saved['status']!='pass':raise ValueError('Incompatible preflight.')
        return
    rows=[]
    for arm,condition in p['arms'].items():
        seed_all(p['seed']);cfg=copy.deepcopy(p['config']);cfg['loss']['kind']=condition['loss']
        model=load_base(checkpoint_path(out,'baseline'),0.,True);opt=optimizer_for(model,condition,cfg)
        sampler=StudySampler(data,cfg['augmentation'],p['seed'],condition['augmentation'],p['excluded_train_ids'],condition['component_first'])
        sampler.counter=p['sampler_start_counter'];scaler=torch.amp.GradScaler('cuda',enabled=False);stats=[]
        # Initial warmup plus two measured true optimizer updates at effective batch2.
        for j in range(3):
            st,_=update(model,opt,scaler,sampler,cfg)
            if not st['success'] or st['fp32_retry_microbatches']:raise RuntimeError('Preflight precision contract failed.')
            stats.append(st);print(f'PREFLIGHT {arm} {j+1}/3: {st["seconds"]:.2f}s, {st["allocated_gib"]:.2f}GiB',flush=True)
        rows.append(dict(arm=arm,mean_update_seconds=float(np.mean([s['seconds']for s in stats[1:]])),peak_allocated_gib=max(s['allocated_gib']for s in stats),fresh_optimizer_confirmed=True))
        del model,opt,scaler,sampler;gc.collect();torch.cuda.empty_cache()
    write_json(path,dict(status='pass',study_signature=p['signature'],arms=rows,precision='bf16',loss_precision='fp32',
        estimated_training_only_hours=sum(r['mean_update_seconds'] for r in rows)*p['config']['optimizer_steps']/3600,
        discarded_temporary_weights=True,validation_overhead_not_included=True,test_arrays_opened=False))

def create_factorial(data,out,seed,cell,smoke=False,memory_gib=12.):
    from data_checks import metadata
    from models import build_base
    from augment import DEFAULT_CONFIG
    import shutil
    hashes,split,_=metadata(data);policy=FACTORIAL[cell]
    cfg=copy.deepcopy(read_json(ROOT/'configs/common.json'));cfg['precision']='bf16'
    cfg['numerical'].update(forward_fp32_retry=False,gpu_memory_cap_gib=memory_gib)
    cfg['optimizer_steps']=2 if smoke else 45000;cfg['validation_interval']=2 if smoke else 500;cfg['checkpoint_interval']=1 if smoke else 100
    cfg['loss'].update(kind='dice_ce',alpha_fp=.4,beta_fn=.6);cfg['augmentation']=copy.deepcopy(DEFAULT_CONFIG)
    if not policy['augmentation']:
        cfg['augmentation']=read_json(ROOT/'augmentation_config.json')
    excluded=[]if policy['keep_duplicates']else['sub-strokecase0090','sub-strokecase0169']
    ids=[x for x in split['train']if x not in excluded];weights={x:(.5 if x in ['sub-strokecase0090','sub-strokecase0169']else 1.)for x in ids}
    cfg['data_policy'].update(keep_duplicates=policy['keep_duplicates'],n_train=len(ids),excluded_training_ids=excluded,duplicate_sampling_weight_each=.5 if policy['keep_duplicates']else None)
    cfg['sampling'].update(augmentation_enabled=policy['augmentation'],excluded_ids=excluded)
    cfg['experiment']='fresh_BF16_factorial_'+cell;cfg['assignment_deviations']=['Supplementary full-budget data-policy factorial; preserve original split; no augmentation in off cells.']
    configure(cfg);seed_all(seed);base=build_base('L_DWI_ADC',checkpointing=True)
    initial={k:v.detach().cpu().clone()for k,v in base.state_dict().items()};del base
    # Model hash independent of torch.save container filename/timestamps.
    import hashlib
    h=hashlib.sha256()
    for k,v in sorted(initial.items()):h.update(k.encode());h.update(v.contiguous().numpy().tobytes())
    cp=checkpoint_path(out,'baseline')
    if cp.exists():
        saved=torch_load(cp)
        if saved.get('initial_state_sha256')!=h.hexdigest():raise ValueError('Changed initial weights.')
    else:save_checkpoint(cp,dict(model=initial,variant='L_DWI_ADC',step=0,initial_state_sha256=h.hexdigest()))
    del initial
    arms={cell:dict(learning_rate=1e-3,weight_decay=.08,dropout=0.,component_first=False,loss='dice_ce',**policy)}
    p=dict(version=1,study_mode='factorial45k',arms=arms,baseline=dict(checkpoint_sha256=sha(cp),selected_step=0,parameters=2193675),
        config=cfg,metadata_hashes=hashes,train_ids=ids,original_train_ids=split['train'],excluded_train_ids=excluded,
        resolved_sampling_weights=weights,val_ids=split['val'][:1]if smoke else split['val'],test_ids=split['test'],
        seed=int(seed),sampler_start_counter=0,precision='bf16',initial_state_sha256=h.hexdigest(),
        checkpoint_selection='Highest prepared mean validation Dice, first wins ties; native validation for final recipe selection.',
        environment=environment(),source_hashes=source_hashes(),smoke=smoke,
        interpretation='Fresh matched-initialization L-only 2x2 factorial. Does not reuse historical unequal-code cells; one seed is not population-level evidence.',
        test_history='These 50 test patients were previously examined. This is follow-up testing.')
    p['signature']=digest(p);path=Path(out)/'STUDY_PROTOCOL.json'
    if path.exists()and read_json(path)!=p:raise ValueError('Factorial data/code/software changed; use exact original setup.')
    write_json(path,p);write_json(Path(out)/'effective_split.json',dict(train=ids,val=split['val'],test=split['test'],excluded_train=excluded))
    for src in ROOT.rglob('*'):
        if src.is_file()and'__pycache__'not in src.parts and src.suffix!='.pyc':
            dst=Path(out)/'source_snapshot'/src.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True)
            if not dst.exists():shutil.copyfile(src,dst)
    return p

def evaluate_validation(data,out,p):
    record=verify_partition(data,out,p,'val')
    for m in ['baseline']+list(p['arms']):
        if m!='baseline':check_completed(out,p,m)
        evaluate_method(data,out,p,m,'val',record)

def freeze_local(out,p):
    scores={};checks={}
    for m in ['baseline']+list(p['arms']):
        if m!='baseline':check_completed(out,p,m)
        folder=Path(out)/'evaluations/val'/m;obj=read_json(folder/'COMPLETE.json')
        existing_receipt(folder,folder/'COMPLETE.json',obj['identity'])
        if obj['identity']['study_signature']!=p['signature']or len(obj['identity']['ids'])!=25:raise ValueError('25 matching validation patients required before test.')
        scores[m]=obj['summary']['native']['dice'];checks[m]=sha(checkpoint_path(out,m))
    result=dict(study_signature=p['signature'],scores=scores,checkpoint_hashes=checks,source_hashes=p['source_hashes'],smoke=p['smoke'])
    if p['smoke']:raise ValueError('Smoke cannot unlock test.')
    write_json(Path(out)/'LOCAL_VALIDATION_FREEZE.json',result)
    return result

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--data',type=Path,required=True);ap.add_argument('--trained',type=Path)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--stage',choices=['preflight','smoke','train','validate','test'],required=True)
    ap.add_argument('--seed',type=int,choices=[2026,2027],default=2026);ap.add_argument('--factorial-cell',choices=list(FACTORIAL));ap.add_argument('--arm')
    ap.add_argument('--max-gpu-gib',type=float,default=12.);a=ap.parse_args()
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    for src in [ROOT,a.data.resolve(),a.trained.resolve()if a.trained else ROOT]:
        if out==src or src in out.parents or out in src.parents:raise ValueError('Output must be external to code and inputs.')
    lock=claim_lock(out,True)
    try:
        if not torch.cuda.is_available():raise RuntimeError('CUDA GPU required. Offline analysis/tests are separate CPU commands.')
        if a.stage=='test':
            p=protocol(out);configure(p['config'])
            parent=out.parent if not a.factorial_cell else out.parent.parent
            frozen=read_json(parent/'FROZEN_TEST_PROTOCOL.json')
            # Global freeze fingerprints every validation receipt and selected checkpoint.
            root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
            from study_summary import freeze_study
            if freeze_study(parent,mode='factorial'if a.factorial_cell else'screen',write=False)!=frozen:raise ValueError('Global freeze differs; no test arrays opened.')
            record=verify_partition(a.data,out,p,'test')
            for m in ['baseline']+list(p['arms']):
                evaluate_method(a.data,out,p,m,'test',record)
                if m=='baseline'and not a.factorial_cell:baseline_reproduction(out,p,'test')
            return
        smoke=a.stage=='smoke'
        if a.factorial_cell:p=create_factorial(a.data,out,a.seed,a.factorial_cell,smoke,a.max_gpu_gib)
        else:
            if a.trained is None:raise ValueError('--trained must point to the NEW BF16 full45k output or all four new ZIP parts.')
            p=create(a.data,a.trained,out,'bf16',a.max_gpu_gib,smoke,seed=a.seed)
        with (out/'environment.txt').open('w')as f:subprocess.run([sys.executable,'-m','pip','freeze'],stdout=f,check=True)
        if a.stage in ['preflight','smoke','train']:
            record=verify_partition(a.data,out,p,'train_val');preflight(a.data,out,p);profile(out)
            if a.stage=='preflight':return
            initial=evaluate_method(a.data,out,p,'baseline','val',record)
            if not a.factorial_cell and not smoke:baseline_reproduction(out,p,'val')
            arms=list(p['arms'])if not a.arm else[a.arm]
            if not set(arms)<=set(p['arms']):raise ValueError('Unknown arm.')
            for arm in arms:
                run_arm(a.data,out,p,arm,initial)
                evaluate_method(a.data,out,p,arm,'val',record)
            if not smoke and all((out/'runs'/arm/'completed.json').exists()for arm in p['arms']):freeze_local(out,p)
        elif a.stage=='validate':evaluate_validation(a.data,out,p);freeze_local(out,p)
    finally:
        if lock.exists():lock.unlink()

if __name__=='__main__':main()
