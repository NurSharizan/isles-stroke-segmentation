"""Training objective, whole-volume inference and dual-grid validation."""
import time
from pathlib import Path
import numpy as np
from scipy.ndimage import affine_transform
from common import write_csv, write_json, aggregate
from metrics import compute_metrics, validate_affine

def loss_fn(outputs,target):
    import torch.nn.functional as F
    if not isinstance(outputs,(list,tuple)) or len(outputs)!=5:
        raise ValueError('Expected five native deep-supervision heads.')
    weights=np.array([1,.5,.25,.125,.0625]);weights/=weights.sum();loss=0
    for w,logits in zip(weights,outputs):
        logits=logits.float()
        y=F.interpolate(target[:,None].float(),size=logits.shape[2:],mode='nearest')[:,0].long()
        p=logits.softmax(1)[:,1];truth=(y==1).float()
        dice=(2*(p*truth).sum((1,2,3))+1e-5)/(p.sum((1,2,3))+truth.sum((1,2,3))+1e-5)
        loss=loss+float(w)*(F.cross_entropy(logits,y)+1-dice.mean())
    return loss

def to_native(margin,source_affine,target_shape,target_affine):
    a=np.linalg.inv(validate_affine(source_affine))@validate_affine(target_affine)
    # Resample continuous foreground-minus-background logits, THEN threshold.
    return affine_transform(margin,matrix=a[:3,:3],offset=a[:3,3],output_shape=target_shape,
        output=np.float32,order=1,mode='constant',cval=-20,prefilter=False)>0

def warmup(model,precision):
    import torch
    with torch.no_grad(), torch.autocast('cuda',dtype=torch.float16,enabled=precision=='fp16'):
        x=torch.zeros((1,2,96,96,96),device='cuda')
        for _ in range(2): model(x)
    del x
    torch.cuda.synchronize()

def infer_margin(model,image,precision):
    import torch
    from monai.inferers import sliding_window_inference
    volume=torch.from_numpy(np.ascontiguousarray(image)).float()[None]
    def predictor(patch):
        with torch.autocast('cuda',dtype=torch.float16,enabled=precision=='fp16'):
            return model(patch)[0].float()
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    with torch.no_grad():
        logits=sliding_window_inference(volume,(96,96,96),1,predictor,overlap=.5,
            mode='gaussian',sw_device='cuda',device='cpu')
    torch.cuda.synchronize();elapsed=time.perf_counter()-start
    if not torch.isfinite(logits).all(): raise RuntimeError('Nonfinite inference logits.')
    stats=dict(inference_seconds=elapsed,
        gpu_peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
        gpu_peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3)
    return (logits[0,1]-logits[0,0]).numpy().astype(np.float32),stats

def save_overlay(path,image,truth,pred,cid,step,scores=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    occupied=np.flatnonzero(truth.any(axis=(0,1)))
    if len(occupied): slices=np.quantile(occupied,[.2,.5,.8]).astype(int)
    else: slices=np.array([image.shape[-1]//4,image.shape[-1]//2,3*image.shape[-1]//4])
    fig,axs=plt.subplots(3,3,figsize=(9,9))
    for row,z in enumerate(slices):
        gt=truth[:,:,z].T;pr=pred[:,:,z].T
        rgb=np.zeros(gt.shape+(4,));rgb[gt&pr]=[0,1,0,.8];rgb[gt&~pr]=[0,.4,1,.8];rgb[~gt&pr]=[1,0,0,.8]
        for col,channel in enumerate([0,1,0]):
            axs[row,col].imshow(image[channel,:,:,z].T,cmap='gray',origin='lower',vmin=-2,vmax=3)
            if col==2:axs[row,col].imshow(rgb,origin='lower')
            axs[row,col].set_title(f'{["DWI","ADC","Prediction comparison"][col]} | slice {z}',fontsize=9)
            axs[row,col].axis('off')
    label=f'{cid}, step {step}'
    if scores is not None:label+=f' | prepared Dice {scores["dice"]:.3f}, lesion-F1 {scores["lesion_f1"]:.3f}'
    fig.suptitle(label+'\nGreen: overlap; blue: missed reference; red: extra prediction\nArray view; not clinical orientation',fontsize=10)
    fig.tight_layout(rect=(0,0,1,.91));Path(path).parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=140);plt.close(fig)

def evaluate(model,root,ids,out,precision,step,visuals=False,save_predictions=False):
    import torch
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    old=model.training;old_cp=model.outside_block_checkpointing
    model.eval();model.outside_block_checkpointing=False
    tables={'prepared':[],'native':[]};lesion_tables={'prepared':[],'native':[]}
    try:
        warmup(model,precision)
        for index,cid in enumerate(ids,1):
            with np.load(Path(root)/'cases'/f'{cid}.npz',allow_pickle=False) as z:
                image=z['image'].copy();truth=z['mask'].copy();affine=z['affine'].copy()
                native_truth=z['original_mask'].copy();native_affine=z['original_mask_affine'].copy()
            margin,stats=infer_margin(model,image,precision);pred=margin>0
            native_pred=to_native(margin,affine,native_truth.shape,native_affine)
            for grid,p,t,a in [('prepared',pred,truth,affine),('native',native_pred,native_truth,native_affine)]:
                row,lesions=compute_metrics(p,t,a)
                row.update(case_id=cid,step=step,grid=grid,**stats)
                tables[grid].append(row)
                lesion_tables[grid].extend(dict(case_id=cid,step=step,grid=grid,**r) for r in lesions)
                if save_predictions:
                    import nibabel as nib
                    folder=out/'predictions';folder.mkdir(exist_ok=True)
                    ni=nib.Nifti1Image(p.astype(np.uint8),a);ni.header.set_xyzt_units('mm')
                    nib.save(ni,folder/f'{cid}_{grid}_prediction.nii.gz')
            if visuals:save_overlay(out/'overlays'/f'{cid}.png',image,truth,pred,cid,step,tables['prepared'][-1])
            print(f'Validation {index}/{len(ids)} {cid}: prepared Dice={tables["prepared"][-1]["dice"]:.4f}; native Dice={tables["native"][-1]["dice"]:.4f}',flush=True)
            del image,truth,margin,pred,native_pred,native_truth
        summary={}
        for grid in tables:
            write_csv(out/f'{grid}_per_case.csv',tables[grid]);write_csv(out/f'{grid}_per_lesion.csv',lesion_tables[grid])
            summary[grid]=aggregate(tables[grid])
        write_json(out/'summary.json',summary)
        return summary
    finally:
        model.outside_block_checkpointing=old_cp;model.train(old)
