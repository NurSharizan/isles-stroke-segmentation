"""One resident network, four reusable BF16 component passes, lossless caches."""
from pathlib import Path
import gc,time
import numpy as np
import torch
from common import ROOT,read_json,write_json,digest,sha
from runtime import synchronize
from finetune_model import load_inference
from engine import infer_margin,warmup
from numerics import safe_predict
from probability_ops import check_flip_geometry,flip_image,unflip_margin
from study_utils import COMPONENTS,atomic_array,receipt,existing
from calibration_math import two_recipes

def model_load(role,protocol):
    ref=protocol['models'][role]
    if sha(ROOT/ref['filename'])!=ref['sha256']:raise ValueError('Checkpoint changed.')
    return load_inference(ROOT/ref['filename'],ref['dropout'],'cuda')

def preflight(data,out,p):
    path=Path(out)/'GPU_PREFLIGHT.json'
    if path.exists():
        old=read_json(path)
        if old['study_signature']!=p['signature']or old['status']!='pass':raise ValueError('Preflight identity changed.')
        return old
    cid=p['val_ids'][0]
    with np.load(Path(data)/'cases'/f'{cid}.npz',allow_pickle=False)as z:
        image=z['image'].copy();check_flip_geometry(z['affine'])
    patch=np.zeros((2,96,96,96),np.float32);start=[max(0,(n-96)//2)for n in image.shape[1:]]
    crop=image[(slice(None),)+tuple(slice(s,s+96)for s in start)]
    patch[(slice(None),)+tuple(slice(0,n)for n in crop.shape[1:])]=crop
    rows=[]
    for role in ['N','C']:
        model=model_load(role,p);warmup(model,'bf16')
        for flipped in [False,True]:
            source=flip_image(patch)if flipped else patch;pred,stats=infer_margin(model,source,'bf16')
            if pred.shape!=(96,96,96)or not np.isfinite(pred).all()or stats['inference_fp32_retry_windows']:raise RuntimeError('Strict BF16 preflight failed.')
            rows.append(dict(model=role,flip=flipped,finite_output=True,parameters=sum(x.numel()for x in model.parameters()),**stats))
        del model;gc.collect();torch.cuda.empty_cache()
    obj=dict(status='pass',study_signature=p['signature'],precision='bf16',forward_precision_switches=0,rows=rows,training_performed=False,test_arrays_opened=False)
    write_json(path,obj);return obj

def component_identity(p,record,partition,component,cid):
    return dict(study_signature=p['signature'],data_fingerprint=record['fingerprint'],partition=partition,component=component,case_id=cid)

def run_components(data,out,p,record,partition):
    out=Path(out);ids=p[partition+'_ids']
    for role in ['N','C']:
        model=None;load_seconds=warm_seconds=0.
        for i,cid in enumerate(ids,1):
            image=None
            for component,(r,flipped)in COMPONENTS.items():
                if r!=role:continue
                folder=out/'cache'/partition/'components'/component;identity=component_identity(p,record,partition,component,cid)
                prior=existing(folder,folder/(cid+'.json'),identity)
                if prior:continue
                if model is None:
                    tick=time.perf_counter();model=model_load(role,p);synchronize();load_seconds=time.perf_counter()-tick
                    tick=time.perf_counter();warmup(model,'bf16');warm_seconds=time.perf_counter()-tick
                if image is None:
                    with np.load(Path(data)/'cases'/f'{cid}.npz',allow_pickle=False)as z:image=z['image'].copy();a=z['affine'].copy()
                    if image.shape[0]!=2 or not np.isfinite(image).all():raise ValueError('Aligned finite DWI+ADC required.')
                    check_flip_geometry(a)
                tick=time.perf_counter();source=flip_image(image)if flipped else image;transform=time.perf_counter()-tick
                margin,stats=infer_margin(model,source,'bf16')
                tick=time.perf_counter()
                if flipped:margin=unflip_margin(margin)
                transform+=time.perf_counter()-tick
                if stats['inference_fp32_retry_windows']:raise RuntimeError('A precision retry occurred in a strict BF16 study.')
                stats.update(window_inference_seconds=stats.pop('inference_seconds'),transform_seconds=transform)
                stats['inference_seconds']=stats['window_inference_seconds']+transform
                dest=folder/(cid+'.npy');atomic_array(dest,margin)
                receipt(folder,folder/(cid+'.json'),identity,[dest],stats=stats)
                print(f'{partition} {component} {i}/{len(ids)} {cid}: {stats["inference_seconds"]:.2f}s',flush=True)
                del source,margin
            if image is not None:del image
        write_json(out/'cache'/partition/'sessions'/(role+'.json'),dict(model=role,model_load_seconds_this_session=load_seconds,warmup_seconds_this_session=warm_seconds,
            note='Loading/warmup excluded from per-case standalone latency; old verified measurements reused on resume.'))
        if model is not None:del model
        gc.collect();torch.cuda.empty_cache()

def probability_identity(p,record,partition,cid):
    return dict(study_signature=p['signature'],data_fingerprint=record['fingerprint'],partition=partition,case_id=cid,kind='float64_recipe_probabilities')

def prepare_probabilities(data,out,p,record,partition):
    out=Path(out)
    for i,cid in enumerate(p[partition+'_ids'],1):
        folder=out/'cache'/partition/'probabilities'/cid;identity=probability_identity(p,record,partition,cid)
        if existing(folder,folder/'COMPLETE.json',identity):continue
        margins={};measurements={}
        for component in COMPONENTS:
            cf=out/'cache'/partition/'components'/component
            saved=existing(cf,cf/(cid+'.json'),component_identity(p,record,partition,component,cid))
            if saved is None:raise FileNotFoundError('Missing component pass: '+component+'/'+cid)
            margins[component]=np.load(cf/(cid+'.npy'),allow_pickle=False);measurements[component]=saved['stats']
        with np.load(Path(data)/'cases'/f'{cid}.npz',allow_pickle=False)as z:
            a=z['affine'].copy();na=z['original_mask_affine'].copy();shape=z['original_mask'].shape
        tick=time.perf_counter();combined=two_recipes(margins,a,shape,na);elapsed=time.perf_counter()-tick
        # Measure complete standalone CPU mapping/combination separately per recipe.
        # N recipe does not pay for C's mapping/combination.
        from calibration_math import probability_mean
        from probability_ops import native_margin
        tick=time.perf_counter()
        n_pre=probability_mean([margins['N_original'],margins['N_flip']])
        n_native=probability_mean([native_margin(margins[k],a,shape,na)for k in ['N_original','N_flip']])
        n_seconds=time.perf_counter()-tick
        # Verify separately timed computation returns the exact same maps.
        if not np.array_equal(n_pre,combined['prepared']['N_TTA'])or not np.array_equal(n_native,combined['native']['N_TTA']):raise ValueError('Probability computation changed between recipes.')
        files=[]
        for grid,recipes in combined.items():
            for recipe,prob in recipes.items():
                f=folder/f'{recipe}_{grid}.npy';atomic_array(f,prob);files.append(f)
        receipt(folder,folder/'COMPLETE.json',identity,files,component_stats=measurements,
            recipe_postprocess_seconds={'N_TTA':n_seconds,'CrossPolicy_TTA':elapsed},dtype='float64')
        print(f'{partition} cached probability recipes {i}/{len(p[partition+"_ids"])} {cid}',flush=True)
