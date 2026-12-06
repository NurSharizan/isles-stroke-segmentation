"""Real96³ forward/backward/AdamW on all models; SegResNet128-update stability check."""
import argparse,gc,random,time
from pathlib import Path
import numpy as np
import torch
from training_policy import TrainingSampler
from common import VARIANTS,settings,write_json,code_hashes,digest
from models import build_base,channels,output_list
from numerics import safe_loss,POLICY
from runtime import configure,environment,numerical_contract,peaks
from data_checks import check_record


def preflight(data,manifest,out,precision=None):
 c=settings(precision);configure(c);record=check_record(data,manifest);results=[]
 from train import rng_state,set_rng
 for variant in VARIANTS:
  random.seed(c['seed']);np.random.seed(c['seed']);torch.manual_seed(c['seed']);torch.cuda.manual_seed_all(c['seed'])
  sampler=TrainingSampler(data,c['augmentation'],c['seed']);base=build_base(variant).cuda().train();o=c['optimizer']
  optimizer=torch.optim.AdamW(base.parameters(),lr=o['learning_rate'],weight_decay=o['weight_decay'],betas=tuple(o['betas']),eps=o['eps'],amsgrad=o['amsgrad'])
  scaler=torch.amp.GradScaler('cuda',enabled=c['precision']=='fp16',init_scale=c['numerical']['initial_grad_scaler'])
  wanted=c['numerical']['preflight_segresnet_updates'] if variant=='SegResNet_DWI_ADC' else 3
  update=attempts=skips=fallbacks=consecutive=0;durations=[];max_alloc=max_reserve=0.;last_ids=[];shapes=[];losses=[]
  while update<wanted:
   attempts+=1;start_draw=sampler.counter;rng=rng_state();optimizer.zero_grad(set_to_none=True)
   torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();tick=time.perf_counter();last_ids=[];losses=[]
   for _ in range(2):
    image,mask,meta=sampler.sample();last_ids.append(meta['case_id'])
    x=torch.from_numpy(image[:channels(variant)])[None].cuda();y=torch.from_numpy(mask.astype(np.int64))[None].cuda()
    try:loss,event=safe_loss(base,x,y,variant,c)
    except RuntimeError as error:
     write_json(str(out)+'.failed.json',dict(variant=variant,successful_updates=update,attempt=attempts,sample=meta,reason=str(error),technical_check_only=True))
     raise
    shapes=event['output_shapes']
    expected_size=48 if variant=='M_DWI_ADC' else 96
    if shapes[0]!=[1,2,expected_size,expected_size,expected_size]:raise RuntimeError('Wrong real96³ primary head shape: '+variant)
    fallbacks+=int(event['fp32_retry']);scaler.scale(loss/2).backward();losses.append(float(loss.detach()));del x,y,loss
   scaler.unscale_(optimizer);grads=[p.grad for p in base.parameters() if p.grad is not None]
   finite=bool(grads) and bool(torch.stack([torch.isfinite(g).all() for g in grads]).all())
   nonzero=bool(grads) and bool(torch.stack([torch.count_nonzero(g)>0 for g in grads]).any())
   if not finite and c['precision']!='fp16':raise RuntimeError('Nonfinite preflight gradients: '+variant)
   before=scaler.get_scale();scaler.step(optimizer);scaler.update();torch.cuda.synchronize()
   stats=peaks();max_alloc=max(max_alloc,stats['allocated_gib']);max_reserve=max(max_reserve,stats['reserved_gib'])
   if scaler.get_scale()<before:
    skips+=1;consecutive+=1;sampler.counter=start_draw;set_rng(rng)
    if consecutive>c['numerical']['max_consecutive_overflows']:raise RuntimeError('Persistent preflight FP16 gradient overflow.')
    continue
   if not finite or not nonzero:raise RuntimeError('Nonfinite/all-zero gradients in preflight.')
   if not bool(torch.stack([torch.isfinite(p).all() for p in base.parameters()]).all()):raise RuntimeError('Nonfinite preflight optimizer weights.')
   consecutive=0;update+=1
   if update>1:durations.append(time.perf_counter()-tick)
   if update==1 or update%16==0 or update==wanted:print(f'PREFLIGHT {variant}: {update}/{wanted}; peak{max_alloc:.2f}GiB; FP32 retries{fallbacks}; AMP skips{skips}',flush=True)
  results.append(dict(variant=variant,parameters=sum(p.numel() for p in base.parameters()),input_channels=channels(variant),input_patch=[96,96,96],
   native_head_shapes=shapes,mean_loss=float(np.mean(losses)),finite_gradients=True,optimizer_update=True,training_memory=dict(allocated_gib=max_alloc,reserved_gib=max_reserve),
   successful_updates=update,attempts=attempts,skipped_updates=skips,fp32_retry_microbatches=fallbacks,mean_update_seconds=float(np.mean(durations)),
   estimate_45000_update_hours_excluding_validation=float(np.mean(durations))*45000/3600,augmentation=False,active_training_records=173,selected_ids=last_ids))
  write_json(str(out)+'.progress.json',dict(technical_check_only=True,completed_models=results))
  del base,optimizer,scaler,grads,sampler;gc.collect();torch.cuda.empty_cache()
 result=dict(status='pass',environment=environment(),numerical_contract=numerical_contract(environment()),precision=c['precision'],models=results,
  numerical_policy=POLICY,technical_check_only=True,test_evaluated=False,source_hashes=code_hashes(),settings_digest=digest(c),data_fingerprint=record['fingerprint'],
  estimated_all_four_training_hours_excluding_validation=sum(r['estimate_45000_update_hours_excluding_validation'] for r in results),
  note='Temporary preflight weights discarded.128 SegResNet updates cover the previously observed attempt67 failure region; this does not guarantee every later patch.')
 write_json(out,result);return result

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 for n in ['data','manifest','out']:p.add_argument('--'+n,type=Path,required=True)
 p.add_argument('--precision',choices=['bf16','fp16']);a=p.parse_args();preflight(a.data,a.manifest,a.out,a.precision)
