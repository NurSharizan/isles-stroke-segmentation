"""Real96-cubed train forward/backward/AdamW checks for p=0 and p=.1."""
from pathlib import Path
import gc,time
import torch
from common import write_json,read_json
from finetune_utils import ARMS,seed_all,checkpoint_path
from finetune_model import load_base
from finetune_train import optimizer_for,update
from augment import PatchSampler


def preflight(data,out,protocol):
    path=Path(out)/'GPU_PREFLIGHT.json'
    if path.exists():
        obj=read_json(path)
        if obj['study_signature']!=protocol['signature'] or obj['status']!='pass':raise ValueError('Changed preflight.')
        return obj
    rows=[];config=protocol['config']
    for arm in ['A_control','C_dropout']:
        seed_all(protocol['seed']);model=load_base(checkpoint_path(out,'baseline'),ARMS[arm]['dropout'])
        optimizer=optimizer_for(model,ARMS[arm],config)
        if optimizer.state:raise ValueError('Fresh optimizer required.')
        scaler=torch.amp.GradScaler('cuda',enabled=config['precision']=='fp16',init_scale=config['numerical']['initial_grad_scaler'])
        sampler=PatchSampler(data,config['augmentation'],protocol['seed'],False,exclude=protocol['excluded_train_ids'])
        sampler.counter=protocol['sampler_start_counter'];times=[]
        index=0;skips=0;peak_allocated=peak_reserved=0.
        while index<3:
            stats,draws=update(model,optimizer,scaler,sampler,config)
            peak_allocated=max(peak_allocated,stats['allocated_gib']);peak_reserved=max(peak_reserved,stats['reserved_gib'])
            if not stats['success']:
                skips+=1
                print(f'PREFLIGHT {arm}: FP16 scale reduced to {stats["scale_after"]}; retrying identical patch/RNG.',flush=True)
                if skips>config['numerical']['max_consecutive_overflows']:raise RuntimeError('Persistent preflight AMP overflow.')
                continue
            if index:times.append(stats['seconds'])
            index+=1
            print(f'PREFLIGHT {arm} update{index}/3: {stats["seconds"]:.2f}s; peak{stats["allocated_gib"]:.2f}GiB',flush=True)
        row=dict(arm=arm,mean_measured_update_seconds=sum(times)/len(times),
                 peak_allocated_gib=peak_allocated,peak_reserved_gib=peak_reserved,skipped_updates=skips,effective_batch=2,patch=[96,96,96],
                 optimizer_state_after_updates=bool(optimizer.state),finite_loss=True)
        rows.append(row);del model,optimizer,scaler,sampler;gc.collect();torch.cuda.empty_cache()
    estimate=(3*rows[0]['mean_measured_update_seconds']+rows[1]['mean_measured_update_seconds'])*5000/3600
    obj=dict(status='pass',study_signature=protocol['signature'],models=rows,
             estimated_20000_update_hours_excluding_validation=estimate,
             note='Temporary models discarded. No study weights updated. Approximate timing only; excludes all validation,data verification,plots,profiling and exports.',test_arrays_opened=False)
    write_json(path,obj);print(f'Preflight passed. Training-only estimate for all four arms:{estimate:.2f}hours; validation adds time.',flush=True)
    return obj
