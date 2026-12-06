"""Four reusable component passes, with only ONE network resident on the GPU."""
from pathlib import Path
import contextlib,gc,time
import numpy as np
import torch
from common import read_json,torch_load,write_json
from models import build_base,InferenceAdapter
from runtime import synchronize,peaks
from engine import warmup
from numerics import safe_predict
from study_utils import COMPONENTS,atomic_array,receipt,existing_receipt
from probability_ops import flip_image,unflip_margin,check_flip_geometry

def amp(precision,device):
    if device=='cpu' or precision=='fp32':return contextlib.nullcontext()
    return torch.autocast('cuda',dtype=torch.bfloat16 if precision=='bf16' else torch.float16)

def model_load(out,variant,device):
    payload=torch_load(Path(out)/'inputs/runs'/variant/'best.pt')
    base=build_base(variant,checkpointing=False);base.load_state_dict(payload['model'],strict=True)
    del payload
    return InferenceAdapter(base,variant).to(device).eval()

def full_margin(model,image,precision,config,device):
    from monai.inferers import sliding_window_inference
    volume=torch.from_numpy(np.ascontiguousarray(image[:model.input_channels])).float()[None]
    cfg=config['evaluation']
    counts={'windows':0,'fp32_retries':0}
    def predictor(patch):
        values,retry=safe_predict(model,patch,precision,device);counts['windows']+=1;counts['fp32_retries']+=int(retry)
        return values[0].float()
    synchronize(device)
    if device=='cuda':torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter()
    with torch.no_grad():
        logits=sliding_window_inference(volume,tuple(cfg['window']),1,predictor,
                    overlap=cfg['overlap'],mode=cfg['blend'],sw_device=device,device='cpu')
    synchronize(device);seconds=time.perf_counter()-started
    if not bool(torch.isfinite(logits).all()):raise RuntimeError('Nonfinite inference output.')
    margin=(logits[0,1]-logits[0,0]).numpy().astype(np.float32)
    return margin,dict(window_inference_seconds=seconds,inference_fp32_retry_windows=counts['fp32_retries'],network_windows=counts['windows'],**peaks(device))

def _warm(model,protocol,config):
    # Same2 excluded warmup patches as the original evaluation; explicit FP32 supported.
    device=protocol['device'];tick=time.perf_counter()
    with torch.no_grad():
        x=torch.zeros((1,model.input_channels,96,96,96),device=device)
        for _ in range(config['evaluation']['warmup_patches']):safe_predict(model,x,protocol['precision'],device)
    del x;synchronize(device)
    return time.perf_counter()-tick

def preflight(data,out,protocol,config):
    out=Path(out);identity=dict(study_signature=protocol['signature'],kind='inference_preflight')
    path=out/'GPU_PREFLIGHT.json'
    if path.exists():
        old=read_json(path)
        if old['identity']!=identity or old['status']!='pass':raise ValueError('Preflight contract differs.')
        return old
    cid=protocol['val_ids'][0]
    with np.load(Path(data)/'cases'/f'{cid}.npz',allow_pickle=False) as z:
        image=z['image'].copy();check_flip_geometry(z['affine'])
    patch=np.zeros((2,96,96,96),np.float32)
    start=[max(0,(n-96)//2) for n in image.shape[1:]]
    cropped=image[(slice(None),)+tuple(slice(s,s+96) for s in start)]
    patch[(slice(None),)+tuple(slice(0,n) for n in cropped.shape[1:])]=cropped
    rows=[]
    for variant in ['L_DWI_ADC','L_DWI','SegResNet_DWI_ADC']:
        model=model_load(out,variant,protocol['device']);_warm(model,protocol,config)
        margin,stats=full_margin(model,patch,protocol['precision'],config,protocol['device'])
        if margin.shape!=(96,96,96) or not np.isfinite(margin).all():raise RuntimeError('Preflight failed: '+variant)
        rows.append(dict(model=variant,finite_output=True,parameters=sum(p.numel() for p in model.parameters()),**stats))
        print('96-cubed INFERENCE PREFLIGHT PASS:',variant,stats,flush=True)
        del model,margin;gc.collect()
        if protocol['device']=='cuda':torch.cuda.empty_cache()
    result=dict(identity=identity,status='pass',models=rows,training_performed=False,test_arrays_opened=False)
    write_json(path,result);return result

def run_components(data,out,protocol,config,partition,ids,fingerprint):
    out=Path(out);device=protocol['device'];all_stats={}
    for component,(variant,flipped) in COMPONENTS.items():
        cache=out/'cache'/partition/component;cache.mkdir(parents=True,exist_ok=True)
        model=None;warm_seconds=0.;load_seconds=0.;all_stats[component]={}
        for index,cid in enumerate(ids,1):
            identity=dict(study_signature=protocol['signature'],partition=partition,component=component,
                          case_id=cid,data_fingerprint=fingerprint)
            path=cache/(cid+'.json');old=existing_receipt(cache,path,identity)
            if old is not None:
                all_stats[component][cid]=old['stats'];continue
            if model is None:
                tick=time.perf_counter();model=model_load(out,variant,device);synchronize(device)
                load_seconds=time.perf_counter()-tick;warm_seconds=_warm(model,protocol,config)
            with np.load(Path(data)/'cases'/f'{cid}.npz',allow_pickle=False) as z:
                image=z['image'].copy();affine=z['affine'].copy()
            check_flip_geometry(affine)
            tick=time.perf_counter();source=flip_image(image) if flipped else image
            transform_seconds=time.perf_counter()-tick
            margin,stats=full_margin(model,source,protocol['precision'],config,device)
            tick=time.perf_counter()
            if flipped:margin=unflip_margin(margin)
            transform_seconds+=time.perf_counter()-tick
            stats.update(transform_seconds=transform_seconds,
                         inference_seconds=stats['window_inference_seconds']+transform_seconds,
                         gpu_peak_allocated_gib=stats.pop('allocated_gib') if device=='cuda' else None,
                         gpu_peak_reserved_gib=stats.pop('reserved_gib') if device=='cuda' else None)
            dest=cache/(cid+'.npy');atomic_array(dest,margin)
            receipt(cache,path,identity,[dest],stats=stats)
            all_stats[component][cid]=stats
            print(f'{partition} {component}: {index}/{len(ids)} {cid}; {stats["inference_seconds"]:.2f}s',flush=True)
            del image,source,margin
        write_json(cache/'COMPONENT.json',dict(component=component,variant=variant,flipped=flipped,
                    model_load_seconds_this_session=load_seconds,warmup_seconds_this_session=warm_seconds,
                    note='Model loading and warmup excluded from steady-state per-case timing; model retained across patients. Completed per-case measurements reused on resume.'))
        if model is not None:del model
        gc.collect()
        if device=='cuda':torch.cuda.empty_cache();synchronize(device)
    return all_stats
