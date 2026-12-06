"""Evaluation only: whole-volume inference and dual-grid metrics."""
import time
from pathlib import Path
import numpy as np
from scipy.ndimage import affine_transform
from common import ROOT,read_json,write_csv, write_json, aggregate
from metrics import compute_metrics, validate_affine
from runtime import autocast,synchronize,peaks
from numerics import safe_predict

def to_native(margin,source_affine,target_shape,target_affine):
    a=np.linalg.inv(validate_affine(source_affine))@validate_affine(target_affine)
    # Resample continuous foreground-minus-background logits, THEN threshold.
    return affine_transform(margin,matrix=a[:3,:3],offset=a[:3,3],output_shape=target_shape,
        output=np.float32,order=1,mode='constant',cval=-20,prefilter=False)>0

def warmup(model,precision,device='cuda'):
    import torch
    cfg=read_json(ROOT/'configs/common.json')['evaluation']
    with torch.no_grad():
        x=torch.zeros((1,getattr(model,'input_channels',2),96,96,96),device=device)
        for _ in range(cfg['warmup_patches']): safe_predict(model,x,precision,device)
    del x
    synchronize(device)

def infer_margin(model,image,precision,device='cuda'):
    import torch
    from monai.inferers import sliding_window_inference
    cfg=read_json(ROOT/'configs/common.json')['evaluation']
    volume=torch.from_numpy(np.ascontiguousarray(image[:getattr(model,'input_channels',2)])).float()[None]
    counts={'windows':0,'fp32_retries':0}
    def predictor(patch):
        values,retry=safe_predict(model,patch,precision,device)
        counts['windows']+=1;counts['fp32_retries']+=int(retry)
        return values[0].float()
    synchronize(device)
    if device=='cuda':torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    with torch.no_grad():
        logits=sliding_window_inference(volume,tuple(cfg['window']),cfg['window_batch_size'],predictor,overlap=cfg['overlap'],
            mode=cfg['blend'],sw_device=device,device='cpu')
    synchronize(device);elapsed=time.perf_counter()-start
    if not torch.isfinite(logits).all(): raise RuntimeError('Nonfinite inference logits.')
    mem=peaks(device)
    stats=dict(inference_seconds=elapsed,network_windows=counts['windows'],inference_fp32_retry_windows=counts['fp32_retries'],gpu_peak_allocated_gib=mem['allocated_gib'],gpu_peak_reserved_gib=mem['reserved_gib'])
    return (logits[0,1]-logits[0,0]).numpy().astype(np.float32),stats

def comparison_rgba(truth,pred):
    truth=np.asarray(truth,dtype=bool);pred=np.asarray(pred,dtype=bool)
    rgb=np.zeros(truth.shape+(4,),dtype=float)
    rgb[truth&pred]=[0,1,0,.8];rgb[truth&~pred]=[0,.4,1,.8];rgb[~truth&pred]=[1,0,0,.8]
    return rgb

def save_overlay(path,image,truth,pred,cid,step,scores=None,variant=''):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    occupied=np.flatnonzero(truth.any(axis=(0,1)))
    if len(occupied): slices=np.quantile(occupied,[.2,.5,.8]).astype(int)
    else: slices=np.array([image.shape[-1]//4,image.shape[-1]//2,3*image.shape[-1]//4])
    fig,axs=plt.subplots(3,3,figsize=(9,9))
    for row,z in enumerate(slices):
        gt=truth[:,:,z].T.astype(bool);pr=pred[:,:,z].T.astype(bool)
        rgb=comparison_rgba(gt,pr)
        for col,channel in enumerate([0,1,0]):
            axs[row,col].imshow(image[channel,:,:,z].T,cmap='gray',origin='lower',vmin=-2,vmax=3)
            if col==2:axs[row,col].imshow(rgb,origin='lower')
            axs[row,col].set_title(f'{["DWI","ADC","Prediction comparison"][col]} | slice {z}',fontsize=9)
            axs[row,col].axis('off')
    label=f'{variant} | {cid}, step {step}'
    if variant=='L_DWI': label+=' | ADC shown for reference only; not a model input'
    if scores is not None:label+=f' | prepared Dice {scores["dice"]:.3f}, lesion-F1 {scores["lesion_f1"]:.3f}'
    fig.suptitle(label+'\nGreen: overlap; blue: missed reference; red: extra prediction\nArray view; not clinical orientation',fontsize=10)
    fig.tight_layout(rect=(0,0,1,.91));Path(path).parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=140);plt.close(fig)

def evaluate(model,root,ids,out,precision,step,visuals=False,save_predictions=False,device='cuda'):
    import torch,hashlib
    from common import sha,digest
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    old=model.training;old_cp=model.outside_block_checkpointing
    model.eval();model.outside_block_checkpointing=False
    h=hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        array=value.detach().cpu().contiguous().numpy();h.update(name.encode());h.update(str(array.shape).encode());h.update(array.tobytes())
    identity=dict(model_state_sha256=h.hexdigest(),ids=list(ids),precision=precision,step=int(step),visuals=visuals,
        save_predictions=save_predictions,evaluation=read_json(ROOT/'configs/common.json')['evaluation'])
    identity['signature']=digest(identity)
    if (out/'EVALUATION_IDENTITY.json').exists() and read_json(out/'EVALUATION_IDENTITY.json')!=identity:
        raise ValueError('Cannot reuse partial evaluation from different model weights/settings.')
    write_json(out/'EVALUATION_IDENTITY.json',identity)
    tables={'prepared':[],'native':[]};lesion_tables={'prepared':[],'native':[]};warm=False
    try:
        for index,cid in enumerate(ids,1):
            casepath=Path(root)/'cases'/f'{cid}.npz';input_hash=sha(casepath)
            receipt_path=out/'case_records'/f'{cid}.json'
            if receipt_path.exists():
                saved=read_json(receipt_path)
                if saved['evaluation_signature']!=identity['signature'] or saved['input_sha256']!=input_hash:raise ValueError('Changed cached evaluation patient: '+cid)
                for name,expected in saved['files'].items():
                    if not (out/name).is_file() or sha(out/name)!=expected:raise ValueError('Missing/changed saved patient result: '+name)
                for grid in tables:tables[grid].append(saved['rows'][grid]);lesion_tables[grid].extend(saved['lesions'][grid])
                print(f'Reused evaluation {index}/{len(ids)} {cid}',flush=True);continue
            if not warm:warmup(model,precision,device);warm=True
            tick=time.perf_counter()
            with np.load(casepath,allow_pickle=False) as z:
                image=z['image'].copy();truth=z['mask'].copy();affine=z['affine'].copy()
                native_truth=z['original_mask'].copy();native_affine=z['original_mask_affine'].copy()
            loading_seconds=time.perf_counter()-tick
            margin,stats=infer_margin(model,image,precision,device)
            tick=time.perf_counter();pred=margin>0
            native_pred=to_native(margin,affine,native_truth.shape,native_affine)
            mapping_seconds=time.perf_counter()-tick
            stats.update(network_inference_seconds=stats['inference_seconds'],native_postprocess_seconds=mapping_seconds,
                         inference_seconds=stats['inference_seconds']+mapping_seconds,data_loading_seconds=loading_seconds)
            rows={};case_lesions={};files=[]
            for grid,p,t,a in [('prepared',pred,truth,affine),('native',native_pred,native_truth,native_affine)]:
                row,lesions=compute_metrics(p,t,a);row.update(case_id=cid,step=step,grid=grid,**stats)
                rows[grid]=row;tables[grid].append(row)
                case_lesions[grid]=[dict(case_id=cid,step=step,grid=grid,**r) for r in lesions]
                lesion_tables[grid].extend(case_lesions[grid])
                if save_predictions:
                    import nibabel as nib
                    folder=out/'predictions';folder.mkdir(exist_ok=True)
                    ni=nib.Nifti1Image(p.astype(np.uint8),a);ni.header.set_xyzt_units('mm')
                    path=folder/f'{cid}_{grid}_prediction.nii.gz';nib.save(ni,path);files.append(path)
            if visuals:
                path=out/'overlays'/f'{cid}.png'
                save_overlay(path,image,truth,pred,cid,step,tables['prepared'][-1],getattr(model,'variant',''));files.append(path)
            write_json(receipt_path,dict(evaluation_signature=identity['signature'],input_sha256=input_hash,rows=rows,lesions=case_lesions,
                files={p.relative_to(out).as_posix():sha(p) for p in files}))
            print(f'Evaluation {index}/{len(ids)} {cid}: prepared Dice={rows["prepared"]["dice"]:.4f}; native Dice={rows["native"]["dice"]:.4f}; FP32 windows={stats.get("inference_fp32_retry_windows",0)}',flush=True)
            del image,truth,margin,pred,native_pred,native_truth
        summary={}
        for grid in tables:
            write_csv(out/f'{grid}_per_case.csv',tables[grid])
            if lesion_tables[grid]:write_csv(out/f'{grid}_per_lesion.csv',lesion_tables[grid])
            else:(out/f'{grid}_per_lesion.csv').write_text('case_id,step,grid,component,volume_ml,detected,size_group\n',encoding='utf-8')
            summary[grid]=aggregate(tables[grid])
            summary[grid]['inference_fp32_retry_windows']=sum(r.get('inference_fp32_retry_windows',0) for r in tables[grid])
            summary[grid]['network_windows']=sum(r.get('network_windows',0) for r in tables[grid])
            summary[grid]['network_inference_seconds']=float(np.mean([r['network_inference_seconds'] for r in tables[grid]]))
            summary[grid]['native_postprocess_seconds']=float(np.mean([r['native_postprocess_seconds'] for r in tables[grid]]))
        write_json(out/'summary.json',summary)
        return summary
    finally:
        model.outside_block_checkpointing=old_cp;model.train(old)
