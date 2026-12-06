"""Resumable whole-volume scoring for the starting model and four selected checkpoints."""
from pathlib import Path
import gc,time
import numpy as np
import torch
import nibabel as nib
from common import read_json,write_json,write_csv,aggregate,sha,digest
from finetune_utils import METHODS,ARMS,LABELS,checkpoint_path,receipt,existing_receipt
from finetune_model import load_inference,build_finetune
from finetune_protocol import check_completed
from engine import warmup,infer_margin,save_overlay,comparison_rgba
from probability_ops import native_margin
from metrics import compute_metrics

def zoom_overlay(path,image,truth,pred,cid,label):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if not truth.any():return
    z=int(np.argmax(truth.sum(axis=(0,1))))
    points=np.argwhere(truth[:,:,z]);lo=points.min(0);hi=points.max(0)+1
    center=(lo+hi)//2;radius=np.maximum((hi-lo)//2+12,24)
    lo=np.maximum(0,center-radius);hi=np.minimum(truth.shape[:2],center+radius)
    sl=(slice(int(lo[0]),int(hi[0])),slice(int(lo[1]),int(hi[1])),z)
    background=image[(0,)+sl].T;t=truth[sl].T.astype(bool);p=pred[sl].T.astype(bool)
    fig,axes=plt.subplots(1,3,figsize=(9,3))
    for ax,title in zip(axes,['DWI','Supplied mask','Prediction comparison']):
        ax.imshow(background,cmap='gray',origin='lower',vmin=-2,vmax=3);ax.axis('off');ax.set_title(title)
    rgba=np.zeros(t.shape+(4,));rgba[t]=[0,.4,1,.8]
    axes[1].imshow(rgba,origin='lower');axes[2].imshow(comparison_rgba(t,p),origin='lower')
    fig.suptitle(f'{label} | {cid} | prepared slice {z}\nGreen overlap; blue missed reference; red extra prediction. Array view.',fontsize=9)
    fig.tight_layout(rect=(0,0,1,.82));Path(path).parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,dpi=160);plt.close(fig)


def profile(out):
    from models import InferenceAdapter
    from arithmetic_profile import count_arithmetic
    path=Path(out)/'profiles/L_DWI_ADC.json'
    if path.exists():return read_json(path)
    model=InferenceAdapter(build_finetune(0.,False),'L_DWI_ADC').eval().to('meta')
    result=count_arithmetic(model,2,96)
    if result['arithmetic_unsupported_ops']:raise ValueError('Incomplete FLOP estimate.')
    result.update(parameters=sum(p.numel() for p in model.parameters()),input_shape=[1,2,96,96,96],
                  note='Inference Dropout3d is identity and adds no parameters; all five selected networks share this inference profile. FMA=2. Training dropout overhead excluded.')
    if result['parameters']!=2193675:raise ValueError('Unexpected parameter count.')
    write_json(path,result);return result


def evaluate_method(data,out,protocol,method,partition,record):
    out=Path(out);folder=out/'evaluations'/partition/method
    if method!='baseline':check_completed(out,protocol,method)
    checkpoint=checkpoint_path(out,method);checkpoint_sha=sha(checkpoint)
    ids=protocol[partition+'_ids']
    fingerprint=digest(dict(metadata_hashes=record['metadata_hashes'],cache_hashes={cid:record['cache_hashes'][cid] for cid in ids}))
    identity=dict(study_signature=protocol['signature'],method=method,partition=partition,ids=ids,
                  checkpoint_sha256=checkpoint_sha,data_fingerprint=fingerprint,smoke=protocol['smoke'])
    previous=existing_receipt(folder,folder/'COMPLETE.json',identity)
    if previous:
        for path in (folder/'case_records').glob('*.json'):
            saved=read_json(path);existing_receipt(folder,path,saved['identity'])
        print('Verified completed evaluation:',partition,method,flush=True);return previous['summary']
    efficient=profile(out);model=None;load_seconds=0.;warm_seconds=0.
    tables={'prepared':[],'native':[]};lesions={'prepared':[],'native':[]}
    try:
        for i,cid in enumerate(ids,1):
            case_identity=dict(identity=identity,case_id=cid);case_path=folder/'case_records'/(cid+'.json')
            saved=existing_receipt(folder,case_path,case_identity)
            if saved:
                for grid in tables:tables[grid].append(saved['rows'][grid]);lesions[grid].extend(saved['lesions'][grid])
                continue
            if model is None:
                tick=time.perf_counter();model=load_inference(checkpoint,protocol['arms'].get(method,{}).get('dropout',0.))
                torch.cuda.synchronize();load_seconds=time.perf_counter()-tick
                tick=time.perf_counter();warmup(model,protocol['config']['precision']);warm_seconds=time.perf_counter()-tick
            with np.load(Path(data)/'cases'/f'{cid}.npz',allow_pickle=False) as z:
                image=z['image'].copy();truth=z['mask'].copy();affine=z['affine'].copy()
                native_truth=z['original_mask'].copy();native_affine=z['original_mask_affine'].copy()
            margin,stats=infer_margin(model,image,protocol['config']['precision'])
            tick=time.perf_counter();pred=margin>0
            native_pred=native_margin(margin,affine,native_truth.shape,native_affine)>0
            mapping_seconds=time.perf_counter()-tick
            stats.update(network_inference_seconds=stats['inference_seconds'],postprocess_seconds=mapping_seconds,
                         inference_seconds=stats['inference_seconds']+mapping_seconds)
            rows={};case_lesions={};files=[]
            for grid,p,t,a in [('prepared',pred,truth,affine),('native',native_pred,native_truth,native_affine)]:
                row,ls=compute_metrics(p,t,a);row.update(case_id=cid,method=method,grid=grid,**stats)
                rows[grid]=row;tables[grid].append(row)
                case_lesions[grid]=[dict(case_id=cid,method=method,grid=grid,**l) for l in ls]
                lesions[grid].extend(case_lesions[grid])
                dest=folder/'predictions'/f'{cid}_{grid}_prediction.nii.gz';dest.parent.mkdir(parents=True,exist_ok=True)
                ni=nib.Nifti1Image(p.astype(np.uint8),a);ni.header.set_xyzt_units('mm');nib.save(ni,dest);files.append(dest)
            overlay=folder/'overlays'/(cid+'.png')
            save_overlay(overlay,image,truth,pred,cid,'fine-tuning',rows['prepared'],LABELS.get(method,method));files.append(overlay)
            if 0<rows['native']['reference_volume_ml']<=1 and truth.any():
                zoom=folder/'overlays'/(cid+'_zoom.png');zoom_overlay(zoom,image,truth,pred,cid,LABELS.get(method,method));files.append(zoom)
            receipt(folder,case_path,case_identity,files,rows=rows,lesions=case_lesions)
            print(f'{partition} {method} {i}/{len(ids)} {cid}: nativeDice={rows["native"]["dice"]:.4f},F1={rows["native"]["lesion_f1"]:.4f}',flush=True)
            del image,truth,native_truth,margin,pred,native_pred
        summary={};files=[]
        for grid in tables:
            pc=folder/(grid+'_per_case.csv');pl=folder/(grid+'_per_lesion.csv')
            write_csv(pc,tables[grid])
            if lesions[grid]:write_csv(pl,lesions[grid])
            else:pl.write_text('case_id,method,grid,component,volume_ml,detected,size_group\n',encoding='utf-8')
            summary[grid]=aggregate(tables[grid]);files.extend([pc,pl])
        write_json(folder/'summary.json',summary);files.append(folder/'summary.json')
        session=dict(checkpoint_sha256=checkpoint_sha,model_load_seconds_this_session=load_seconds,
                     warmup_seconds_this_session=warm_seconds,
                     timing='Mean steady-state whole-volume window inference + prepared/native decision/remapping. Excludes model/data I/O,warmup,metrics/plots. Resumed patients retain measurements.')
        write_json(folder/'efficiency_profile.json',dict(efficient,**session));files.append(folder/'efficiency_profile.json')
        files.extend((folder/'case_records').glob('*.json'))
        receipt(folder,folder/'COMPLETE.json',identity,files,summary=summary,efficiency=efficient)
        return summary
    finally:
        if model is not None:del model
        gc.collect();torch.cuda.empty_cache()

