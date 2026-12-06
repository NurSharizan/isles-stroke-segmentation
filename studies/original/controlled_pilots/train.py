"""One fresh or explicitly resumed condition. Validation only; no test inference."""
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
import monai
from augment import PatchSampler
from common import ROOT, conditions, read_json, write_json, write_csv, code_hashes, digest, validate_manifest, aggregate
from model import build_model
from engine import loss_fn,evaluate

def save_checkpoint(path,obj):
    tmp=Path(str(path)+'.tmp');torch.save(obj,tmp);tmp.replace(path)

def run(args):
    if not torch.cuda.is_available():raise RuntimeError('A CUDA NVIDIA GPU is required for training.')
    condition=next(c for c in conditions() if c['condition']==args.condition)
    config=read_json(ROOT/'augmentation_config.json');config['seed']=args.seed
    data=Path(args.data).resolve();out=Path(args.out).resolve()
    if out.is_relative_to(data):raise ValueError('Output must be outside the prepared-data directory.')
    fingerprint=validate_manifest(data,args.manifest)
    sampler=PatchSampler(data,config,args.seed,condition['augmentation'],condition['exclude'])
    split=read_json(data/'split.json');val_ids=split['val'][:2] if args.smoke else split['val']
    if len(sampler.ids)!=condition['n_train']:raise ValueError('Unexpected post-exclusion training size.')
    steps=10 if args.smoke else args.steps
    milestones=[steps] if args.smoke else sorted(set([steps//2,3*steps//4,steps]))
    protocol=dict(condition=condition,seed=args.seed,steps=steps,smoke=args.smoke,
        augmentation_config=config,precision=args.precision,learning_rate=.001,weight_decay=.08,
        effective_batch_size=2,microbatch_size=1,data_fingerprint=fingerprint,
        validation_ids=val_ids,milestones=milestones,code_hashes=code_hashes(),
        versions=dict(torch=torch.__version__,monai=monai.__version__,numpy=np.__version__),
        gpu=torch.cuda.get_device_name(0),supervision_weights=[16/31,8/31,4/31,2/31,1/31],
        screening_rule='mean prepared Dice across the three fixed validation milestones',
        grids=['prepared_1mm','original_annotation_grid'],test_evaluation=False)
    signature=digest(protocol)
    out.mkdir(parents=True,exist_ok=True)
    latest=out/'last.pt'
    if not args.resume and any(out.iterdir()):raise FileExistsError('Run folder is nonempty; use --resume or a fresh output folder.')
    if args.resume and not latest.is_file():raise FileNotFoundError('Resume requested without last.pt.')
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    model=build_model().cuda();optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.08)
    scaler=torch.amp.GradScaler('cuda',enabled=args.precision=='fp16')
    state=dict(step=0,attempted=0,best=-1.,best_step=None,train_rows=[],validation_rows=[],sample_rows=[])
    if args.resume:
        # Only resume checkpoints produced by this package in the user's own study folder.
        previous=torch.load(latest,map_location='cpu',weights_only=False)
        if previous['signature']!=signature:raise ValueError('Code, data, GPU, environment or protocol changed; start a new study/run.')
        model.load_state_dict(previous['model']);optimizer.load_state_dict(previous['optimizer']);scaler.load_state_dict(previous['scaler'])
        state=previous['state'];sampler.counter=previous['sampler_counter']
        random.setstate(previous['python_rng']);np.random.set_state(previous['numpy_rng'])
        torch.set_rng_state(previous['torch_rng']);torch.cuda.set_rng_state_all(previous['cuda_rng'])
        del previous
    write_json(out/'config.json',dict(protocol,signature=signature,parameters=sum(p.numel() for p in model.parameters())))
    with (out/'environment.txt').open('w') as stream:subprocess.run([sys.executable,'-m','pip','freeze'],stdout=stream,check=True)
    session_start=time.perf_counter();skips=0
    print(f'{args.condition}, seed {args.seed}, {len(sampler.ids)} training patients; starting at {state["step"]}/{steps}',flush=True)
    def persist():
        save_checkpoint(latest,dict(signature=signature,model=model.state_dict(),optimizer=optimizer.state_dict(),
            scaler=scaler.state_dict(),state=state,sampler_counter=sampler.counter,
            python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()))
        write_csv(out/'training_loss.csv',state['train_rows']);write_csv(out/'validation_history.csv',state['validation_rows'])
        write_csv(out/'sample_log.csv',state['sample_rows'])
    while state['step']<steps:
        model.train();optimizer.zero_grad(set_to_none=True);state['attempted']+=1
        tick=time.perf_counter();loss_value=0.;draws=[]
        for _ in range(2):
            image,mask,meta=sampler.sample();draws.append(meta)
            x=torch.from_numpy(image)[None].cuda();y=torch.from_numpy(mask.astype(np.int64))[None].cuda()
            with torch.autocast('cuda',dtype=torch.float16,enabled=args.precision=='fp16'):
                loss=loss_fn(model(x),y)
            if not torch.isfinite(loss):
                write_json(out/'numerical_failure.json',dict(step=state['step'],sample=meta,reason='nonfinite loss'))
                raise RuntimeError('Nonfinite loss; no update performed. Inspect numerical_failure.json.')
            scaler.scale(loss/2).backward();loss_value+=loss.item()/2
            del x,y,loss
        scaler.unscale_(optimizer)
        grads=[p.grad for p in model.parameters() if p.grad is not None]
        if not any(torch.count_nonzero(g).item() for g in grads):raise RuntimeError('No nonzero gradients.')
        if args.precision=='fp32' and not all(torch.isfinite(g).all() for g in grads):
            write_json(out/'numerical_failure.json',dict(step=state['step'],reason='nonfinite FP32 gradients'))
            raise RuntimeError('Nonfinite FP32 gradients; update prevented.')
        before=scaler.get_scale();scaler.step(optimizer);scaler.update()
        if scaler.get_scale()<before:
            skips+=1;print('AMP overflow: update skipped, reducing scale.',flush=True)
            if skips>20:raise RuntimeError('Repeated AMP overflow. Inspect configuration/data.')
            continue
        skips=0;state['step']+=1;step=state['step'];torch.cuda.synchronize()
        state['train_rows'].append(dict(step=step,loss=loss_value,seconds=time.perf_counter()-tick))
        for meta in draws:
            state['sample_rows'].append(dict(step=step,case_id=meta['case_id'],draw=meta['draw_index'],
                mode=meta['sampling_mode'],lesion_voxels=meta['lesion_voxels'],fallback=meta['fallback'],parameters=json.dumps(meta['parameters'])))
        if step%50==0 or step in [1,steps]:print(f'Step {step}/{steps}: loss={loss_value:.4f}',flush=True)
        if step in milestones:
            summary=evaluate(model,data,val_ids,out/f'evaluation_step_{step}',args.precision,step,
                visuals=True,save_predictions=args.save_predictions)
            row=dict(step=step)
            for grid,values in summary.items():row.update({grid+'_'+k:v for k,v in values.items()})
            state['validation_rows'].append(row);score=summary['prepared']['dice']
            if score>state['best']:
                state['best']=score;state['best_step']=step
                save_checkpoint(out/'best.pt',dict(model=model.state_dict(),step=step,config=protocol,signature=signature,dice=score))
        if step%100==0 or step in milestones:persist()
    write_json(out/'completed.json',dict(status='complete',smoke=args.smoke,successful_optimizer_steps=state['step'],
        attempted_updates=state['attempted'],best_step=state['best_step'],best_prepared_dice=state['best'],
        screening_dice=float(np.mean([r['prepared_dice'] for r in state['validation_rows']])),
        total_logged_update_seconds=sum(r['seconds'] for r in state['train_rows']),
        last_session_seconds=time.perf_counter()-session_start,test_evaluated=False))

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['data','out','manifest']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--condition',choices=[c['condition'] for c in conditions()],required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--precision',choices=['fp16','fp32'],default='fp16')
    p.add_argument('--resume',action='store_true');p.add_argument('--smoke',action='store_true')
    p.add_argument('--save-predictions',action='store_true')
    return p

if __name__=='__main__':
    args=parser().parse_args()
    if args.steps<4:raise ValueError('Need at least four steps.')
    run(args)
