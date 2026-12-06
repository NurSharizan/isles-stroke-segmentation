"""One 45k run, or an explicitly labelled technical smoke. Training never opens test arrays."""
import argparse
import csv
import json
import random
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch
from training_policy import TrainingSampler as PatchSampler
from common import ROOT,VARIANTS,settings,read_json,write_json,write_csv,append_csv,code_hashes,digest,torch_load,save_checkpoint,sha
from data_checks import check_record
from models import build_base,channels,InferenceAdapter
from objective import loss_fn
from numerics import safe_loss,POLICY
from runtime import configure,environment,numerical_contract,autocast,synchronize,peaks
from run_lock import claim_lock

def restore_logs(folder,state):
    for name,key,limit in [('training_loss.csv','step',state['step']),('sample_log.csv','step',state['step']),
        ('validation_history.csv','step',state['step']),('skipped_updates.csv','attempt',state['attempted']),('fp32_retries.csv','attempt',state['attempted'])]:
        path=folder/name
        if path.exists():
            with path.open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
            keep=[r for r in rows if int(r[key])<=limit]
            if keep:write_csv(path,keep)
            elif rows:
                with path.open('w',newline='',encoding='utf-8') as f:csv.DictWriter(f,list(rows[0])).writeheader()

def rng_state():
    n=np.random.get_state()
    return dict(python=random.getstate(),numpy=[n[0],n[1].tolist(),n[2],n[3],n[4]],torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])

def set_rng(r):
    random.setstate(r['python']);n=r['numpy'];np.random.set_state((n[0],np.asarray(n[1],np.uint32),n[2],n[3],n[4]))
    torch.set_rng_state(r['torch'])
    if r['cuda']:torch.cuda.set_rng_state_all(r['cuda'])

def validation(base,variant,data,ids,out,config,step,device):
    from engine import evaluate
    old=base.training;cp=getattr(base,'outside_block_checkpointing',None)
    wrapped=InferenceAdapter(base,variant)
    try:return evaluate(wrapped,data,ids,out,config['precision'],step,visuals=False,save_predictions=False,device=device)
    finally:
        if cp is not None:base.outside_block_checkpointing=cp
        base.train(old)

def run(a):
    config=settings(a.precision);device=a.device;configure(config,device)
    if device=='cpu' and not a.smoke:raise ValueError('CPU is supported only for explicitly labelled smoke diagnostics.')
    record=check_record(a.data,a.manifest)
    if record['partitions']!=['train','val'] or record['test_arrays_opened']:raise ValueError('Training requires train/val-only verification.')
    data=Path(a.data).resolve();out=Path(a.out).resolve()
    if out==data or data in out.parents:raise ValueError('Output must be outside data.')
    split=read_json(data/'split.json');seed=config['seed'];steps=10 if a.smoke else config['optimizer_steps']
    from training_policy import effective_partition
    active=effective_partition(data)
    interval=steps if a.smoke else config['validation_interval'];val_ids=split['val'][:2] if a.smoke else split['val']
    protocol=dict(variant=a.variant,settings=config,seed=seed,steps=steps,smoke=a.smoke,data_fingerprint=record['fingerprint'],
        metadata_hashes=record['metadata_hashes'],train_ids=active['train'],original_train_ids=split['train'],excluded_train_ids=active['excluded_train'],resolved_sampling_weights={cid:1. for cid in active['train']},validation_ids=val_ids,test_evaluated=False,
        source_hashes=code_hashes(),environment=numerical_contract(environment(device)),constructor=read_json(ROOT/'configs'/f'{a.variant}.json'))
    signature=digest(protocol);out.mkdir(parents=True,exist_ok=True)
    if (out/'completed.json').exists():
        done=read_json(out/'completed.json')
        if done['signature']!=signature:raise ValueError('Completed run settings differ. Use a new output folder.')
        if sha(out/'best.pt')!=done['best_checkpoint_sha256']:raise ValueError('Completed best.pt changed.')
        print('Already complete:',out,flush=True);return
    if not a.resume and any(out.iterdir()):raise FileExistsError('Run folder is not empty. Use --resume or a new output folder.')
    if a.resume and not (out/'last.pt').is_file():raise FileNotFoundError('No resumable last.pt.')
    if getattr(a,'recover_previous_runtime',False) and (out/'RUNNING.lock').exists():
        import socket
        old=read_json(out/'RUNNING.lock')
        if old.get('host')!=socket.gethostname():
            if not a.resume:raise RuntimeError('Previous-runtime lock requires a resumable checkpoint.')
            write_json(out/'recovered_previous_vm_lock.json',old);(out/'RUNNING.lock').unlink()
    lock=claim_lock(out,a.resume)
    try:
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        if device=='cuda':torch.cuda.manual_seed_all(seed)
        sampler=PatchSampler(data,config['augmentation'],seed,True,exclude=config['sampling']['excluded_ids'])
        if len(sampler.ids)!=173 or set(sampler.ids)!=set(active['train']):raise ValueError('Exactly 173 active training records required.')
        base=build_base(a.variant,checkpointing=True).to(device)
        from experiment import state_fingerprint
        initial_weights=state_fingerprint(base)
        if not a.resume:write_json(out/'INITIALIZATION.json',dict(seed=seed,state_sha256=initial_weights,from_scratch=True,baseline_weights_loaded=False))
        o=config['optimizer'];optimizer=torch.optim.AdamW(base.parameters(),lr=o['learning_rate'],weight_decay=o['weight_decay'],
            betas=tuple(o['betas']),eps=o['eps'],amsgrad=o['amsgrad'])
        scaler=torch.amp.GradScaler('cuda',enabled=device=='cuda' and config['precision']=='fp16',init_scale=config['numerical']['initial_grad_scaler'])
        state=dict(fp32_retry_microbatches=0,fp32_retry_attempts=0,step=0,attempted=0,best=-1.,best_step=None,total_update_seconds=0.,active_seconds=0.,
            training_peak_allocated_gib=0.,training_peak_reserved_gib=0.,skipped_updates=0)
        if a.resume:
            previous=torch_load(out/'last.pt')
            if previous['signature']!=signature:raise ValueError('Code/config/data/GPU/software changed. Start a NEW study.')
            base.load_state_dict(previous['model'],strict=True);optimizer.load_state_dict(previous['optimizer']);scaler.load_state_dict(previous['scaler'])
            state=previous['state'];sampler.counter=previous['sampler_counter'];set_rng(previous['rng']);restore_logs(out,state)
            if sampler.counter!=state['step']*2:raise ValueError('Patch schedule must have two draws per successful update.')
            del previous
        write_json(out/'config.json',dict(protocol,signature=signature,parameters=sum(p.numel() for p in base.parameters())))
        segments=read_json(out/'runtime_segments.json') if (out/'runtime_segments.json').exists() else []
        segments.append(dict(resumed_from=state['step'],environment=environment(device)));write_json(out/'runtime_segments.json',segments)
        with (out/'environment.txt').open('w') as f:subprocess.run([sys.executable,'-m','pip','freeze'],stdout=f,check=True)
        segment=time.perf_counter();consecutive=0
        def persist():
            nonlocal segment
            now=time.perf_counter();state['active_seconds']+=now-segment;segment=now
            save_checkpoint(out/'last.pt',dict(format_version=1,signature=signature,variant=a.variant,model=base.state_dict(),optimizer=optimizer.state_dict(),
                scaler=scaler.state_dict(),state=state,sampler_counter=sampler.counter,rng=rng_state(),config=protocol))
        # Commit initial state too: even failures before update100 can be recovered.
        if not (out/'last.pt').exists():persist()
        while state['step']<steps:
            base.train();retries_this_update=0;optimizer.zero_grad(set_to_none=True);state['attempted']+=1
            draw_start=sampler.counter;random_start=rng_state()
            if device=='cuda':torch.cuda.reset_peak_memory_stats()
            synchronize(device);tick=time.perf_counter();loss_value=0.;draws=[]
            for _ in range(config['effective_batch_size']//config['microbatch_size']):
                image,mask,meta=sampler.sample();draws.append(meta)
                x=torch.from_numpy(image[:channels(a.variant)])[None].to(device);y=torch.from_numpy(mask.astype(np.int64))[None].to(device)
                try:
                    loss,event=safe_loss(base,x,y,a.variant,config,device)
                except RuntimeError as error:
                    write_json(out/'numerical_failure.json',dict(step=state['step'],attempt=state['attempted'],sample=meta,
                        reason=str(error),category='gpu_memory' if isinstance(error,torch.cuda.OutOfMemoryError) else 'numerical_forward',optimizer_updated=False,emergency_checkpoint='last.pt',numerical_policy=POLICY))
                    sampler.counter=draw_start;set_rng(random_start);optimizer.zero_grad(set_to_none=True);persist()
                    raise RuntimeError(('GPU memory exhausted' if isinstance(error,torch.cuda.OutOfMemoryError) else 'Nonfinite forward/loss after declared checks')+'. Emergency pre-update last.pt saved; see numerical_failure.json.') from error
                if event['fp32_retry']:
                    state['fp32_retry_microbatches']+=1;retries_this_update+=1
                    append_csv(out/'fp32_retries.csv',dict(attempt=state['attempted'],before_step=state['step'],draw_index=meta['draw_index'],case_id=meta['case_id'],reason=event['reason'],loss=float(loss.detach())))
                scaler.scale(loss/2).backward();loss_value+=float(loss.item())/2;del x,y,loss
            scaler.unscale_(optimizer);grads=[p.grad for p in base.parameters() if p.grad is not None]
            finite=bool(grads) and bool(torch.stack([torch.isfinite(g).all() for g in grads]).all())
            if finite and not bool(torch.stack([torch.count_nonzero(g)>0 for g in grads]).any()):raise RuntimeError('All gradients are zero.')
            if not finite and not (device=='cuda' and config['precision']=='fp16'):
                write_json(out/'numerical_failure.json',dict(step=state['step'],attempt=state['attempted'],reason='nonfinite gradients; update blocked'))
                sampler.counter=draw_start;set_rng(random_start);optimizer.zero_grad(set_to_none=True);persist()
                raise RuntimeError('Nonfinite gradients; emergency pre-update checkpoint saved. Inspect numerical_failure.json.')
            before=scaler.get_scale();scaler.step(optimizer);scaler.update();synchronize(device)
            elapsed=time.perf_counter()-tick;mem=peaks(device)
            state['total_update_seconds']+=elapsed
            state['training_peak_allocated_gib']=max(state['training_peak_allocated_gib'],mem['allocated_gib'])
            state['training_peak_reserved_gib']=max(state['training_peak_reserved_gib'],mem['reserved_gib'])
            if scaler.get_scale()<before:
                state['skipped_updates']+=1;consecutive+=1
                sampler.counter=draw_start;set_rng(random_start)  # Replay the same patches after AMP scale reduction.
                append_csv(out/'skipped_updates.csv',dict(attempt=state['attempted'],successful_step=state['step'],scale_before=before,scale_after=scaler.get_scale()))
                if consecutive>config['numerical']['max_consecutive_overflows']:raise RuntimeError('Persistent FP16 overflow. No silent precision change: inspect and start a new declared protocol.')
                continue
            if not bool(torch.stack([torch.isfinite(p).all() for p in base.parameters()]).all()):
                write_json(out/'optimizer_failure.json',dict(step=state['step'],attempt=state['attempted'],reason='nonfinite weights after optimizer; last.pt retains previous committed state'))
                raise RuntimeError('Optimizer produced nonfinite weights; use previous committed last.pt, never this in-memory state.')
            state['fp32_retry_attempts']+=retries_this_update
            consecutive=0;state['step']+=1;step=state['step']
            append_csv(out/'training_loss.csv',dict(step=step,attempt=state['attempted'],loss=loss_value,learning_rate=optimizer.param_groups[0]['lr'],
                seconds=elapsed,peak_allocated_gib=mem['allocated_gib'],peak_reserved_gib=mem['reserved_gib'],amp_scale=scaler.get_scale(),fp32_retry_microbatches=retries_this_update))
            for meta in draws:append_csv(out/'sample_log.csv',dict(step=step,case_id=meta['case_id'],draw_index=meta['draw_index'],sampling_mode=meta['sampling_mode'],
                lesion_voxels=meta['lesion_voxels'],fallback=meta['fallback'],augmentation_parameters=json.dumps(meta['parameters']),
                center_input_voxels=json.dumps(meta.get('center_input_voxels')),foreground_fraction=meta.get('foreground_fraction'),sampling_attempts=meta.get('attempts')))
            if step==1 or step%50==0:print(f'{a.variant}: {step}/{steps}; loss={loss_value:.4f}',flush=True)
            if step%interval==0 or step==steps:
                summary=validation(base,a.variant,data,val_ids,out/'validation'/f'step_{step}',config,step,device)
                from validation_history import validation_history_row
                row=validation_history_row(step,summary)
                append_csv(out/'validation_history.csv',row);score=summary['prepared']['dice']
                if score>state['best']:
                    state['best']=score;state['best_step']=step
                    save_checkpoint(out/'best.pt',dict(format_version=1,variant=a.variant,model=base.state_dict(),step=step,dice=score,signature=signature,config=protocol))
                    write_json(out/'best_selection.json',dict(step=step,validation_prepared_dice=score,selection_rule='maximum mean prepared-grid validation Dice; first checkpoint wins ties'))
            if step%config['checkpoint_interval']==0 or step%interval==0 or step==steps:persist()
        done=dict(status='complete',signature=signature,variant=a.variant,smoke=a.smoke,successful_optimizer_steps=state['step'],attempted_updates=state['attempted'],
            fp32_retry_microbatches=state['fp32_retry_microbatches'],fp32_retry_microbatches_successful_updates=state['fp32_retry_attempts'],numerical_policy=POLICY,
            sample_log_sha256=sha(out/'sample_log.csv'),last_checkpoint_sha256=sha(out/'last.pt'),
            skipped_updates=state['skipped_updates'],best_step=state['best_step'],best_prepared_dice=state['best'],best_checkpoint_sha256=sha(out/'best.pt'),
            total_logged_update_seconds=state['total_update_seconds'],training_active_wall_seconds=state['active_seconds']+time.perf_counter()-segment,
            training_peak_allocated_gib=state['training_peak_allocated_gib'],training_peak_reserved_gib=state['training_peak_reserved_gib'],test_evaluated=False)
        write_json(out/'completed.json',done);print('TRAINING COMPLETE:',out,flush=True)
    finally:
        if lock.exists():lock.unlink()

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['data','out','manifest']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--variant',choices=VARIANTS,required=True);p.add_argument('--precision',choices=['bf16'],default=None)
    p.add_argument('--recover-previous-runtime',action='store_true',help='Only after confirming the previous VM/job ended; reclaims its foreign-host lock.')
    p.add_argument('--resume',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    return p

if __name__=='__main__':run(parser().parse_args())
