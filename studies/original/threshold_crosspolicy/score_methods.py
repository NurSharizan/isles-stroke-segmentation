"""All ten fixed settings, native/prepared metrics and auditable per-case output."""
from pathlib import Path
import time
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi
from common import ROOT,read_json,write_json,write_csv,aggregate,sha
from study_utils import METHODS,RECIPES,BASELINE,existing,receipt
from inference_cache import probability_identity
from calibration_math import threshold
from metrics import compute_metrics
from engine import save_overlay,comparison_rgba

def profiles(out,p):
    from arithmetic_profile import count_arithmetic
    from finetune_model import build_finetune
    from models import InferenceAdapter
    out=Path(out);path=out/'profiles/recipe_efficiency.json'
    if path.exists():return read_json(path)
    by_role={}
    for role in ['N','C']:
        model=InferenceAdapter(build_finetune(p['models'][role]['dropout'],False),'L_DWI_ADC').eval().to('meta')
        counted=count_arithmetic(model,2,96);counted['parameters']=sum(x.numel()for x in model.parameters())
        if counted['arithmetic_unsupported_ops']or counted['parameters']!=2193675:raise ValueError('Incomplete or mismatched model profile.')
        write_json(out/'profiles'/(role+'.json'),counted);by_role[role]=counted
    result={}
    for name,r in RECIPES.items():
        result[name]=dict(parameters=sum(by_role[m]['parameters']for m in r['distinct_models']),
            network_gflops_fma2=sum(by_role[c.split('_')[0]]['arithmetic_gflops_fma2']for c in r['components']),
            network_passes_per_window=len(r['components']),distinct_models=len(r['distinct_models']),
            primary_single_model_budget_met=len(r['distinct_models'])==1,
            input_shape_per_pass=[1,2,96,96,96],inference_only=True)
    write_json(path,result);return result

def reference_cohorts(data,ids):
    rows=[]
    for cid in ids:
        with np.load(Path(data)/'cases'/f'{cid}.npz',allow_pickle=False)as z:t=z['original_mask'].astype(bool);a=z['original_mask_affine'].copy()
        _,n=ndi.label(t,np.ones((3,3,3),bool));volume=t.sum()*abs(np.linalg.det(a[:3,:3]))/1000
        rows.append(dict(case_id=cid,reference_volume_ml=float(volume),reference_lesions=n))
    small=[r for r in rows if 0<r['reference_volume_ml']<=1];multi=[r for r in rows if r['reference_lesions']>1];large=[r for r in rows if r['reference_volume_ml']>10]
    examples={}
    if small:examples['small']=min(small,key=lambda r:(r['reference_volume_ml'],r['case_id']))['case_id']
    if multi:examples['multifocal']=max(multi,key=lambda r:(r['reference_lesions'],r['case_id']))['case_id']
    if large:examples['large']=max(large,key=lambda r:(r['reference_volume_ml'],r['case_id']))['case_id']
    return dict(examples=examples,reference_cases=rows,selection='Reference-only examples, identical patients for every threshold/recipe. Small<=1mL total, large>10mL total.')

def zoom(path,image,truth,pred,cid,label):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if not truth.any():return
    z=int(np.argmax(truth.sum((0,1))));points=np.argwhere(truth[:,:,z]);lo=np.maximum(0,points.min(0)-16);hi=np.minimum(truth.shape[:2],points.max(0)+17)
    sl=(slice(int(lo[0]),int(hi[0])),slice(int(lo[1]),int(hi[1])),z)
    background=image[(0,)+sl].T;t=truth[sl].T.astype(bool);pr=pred[sl].T.astype(bool)
    fig,axes=plt.subplots(1,2,figsize=(7,3))
    for ax in axes:ax.imshow(background,cmap='gray',origin='lower',vmin=-2,vmax=3);ax.axis('off')
    rgba=np.zeros(t.shape+(4,));rgba[t]=[0,.4,1,.8];axes[0].imshow(rgba,origin='lower');axes[0].set_title('Supplied mask')
    axes[1].imshow(comparison_rgba(t,pr),origin='lower');axes[1].set_title('Prediction comparison')
    fig.suptitle(f'{label}: {cid}\nGreen overlap; blue missed reference; red extra prediction. Prepared array view.',fontsize=9)
    fig.tight_layout();Path(path).parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,dpi=160);plt.close(fig)

def score(data,out,p,record,partition):
    out=Path(out);work=out/'evaluations'/partition;ids=p[partition+'_ids'];work.mkdir(parents=True,exist_ok=True)
    efficiency=profiles(out,p);cohorts=reference_cohorts(data,ids);write_json(work/'reference_cohorts.json',cohorts)
    examples=set(cohorts['examples'].values());verified_probabilities={}
    for method,settings in METHODS.items():
        recipe=settings['recipe'];value=settings['threshold'];folder=work/method
        identity=dict(study_signature=p['signature'],method=method,settings=settings,ids=ids,partition=partition,data_fingerprint=record['fingerprint'],smoke=p['smoke'])
        old=existing(folder,folder/'COMPLETE.json',identity)
        if old:
            for path in (folder/'case_records').glob('*.json'):
                obj=read_json(path);existing(folder,path,obj['identity'])
            print('Verified completed scoring:',partition,method,flush=True);continue
        tables={'native':[],'prepared':[]};lesions={'native':[],'prepared':[]}
        for i,cid in enumerate(ids,1):
            pf=out/'cache'/partition/'probabilities'/cid
            if cid not in verified_probabilities:verified_probabilities[cid]=existing(pf,pf/'COMPLETE.json',probability_identity(p,record,partition,cid))
            saved=verified_probabilities[cid]
            if saved is None:raise FileNotFoundError('Finish cached probability generation: '+cid)
            case_identity=dict(evaluation=identity,case_id=cid,probability_receipt_sha256=sha(pf/'COMPLETE.json'))
            cp=folder/'case_records'/(cid+'.json');prior=existing(folder,cp,case_identity)
            if prior:
                for grid in tables:tables[grid].append(prior['rows'][grid]);lesions[grid].extend(prior['lesions'][grid])
                continue
            with np.load(Path(data)/'cases'/f'{cid}.npz',allow_pickle=False)as z:
                truth=z['mask'].copy();a=z['affine'].copy();native=z['original_mask'].copy();na=z['original_mask_affine'].copy()
                image=z['image'].copy()if cid in examples else None
            probability={g:np.load(pf/f'{recipe}_{g}.npy',allow_pickle=False)for g in ['prepared','native']}
            tick=time.perf_counter();pred={g:threshold(probability[g],value)for g in probability};decision_seconds=time.perf_counter()-tick
            measures=[saved['component_stats'][c]for c in RECIPES[recipe]['components']]
            stats=dict(window_inference_seconds=sum(x['window_inference_seconds']for x in measures),transform_seconds=sum(x['transform_seconds']for x in measures),
                postprocess_seconds=saved['recipe_postprocess_seconds'][recipe],threshold_seconds=decision_seconds,
                network_windows=sum(x['network_windows']for x in measures),inference_fp32_retry_windows=sum(x['inference_fp32_retry_windows']for x in measures),
                gpu_peak_allocated_gib=max(x['gpu_peak_allocated_gib']for x in measures),gpu_peak_reserved_gib=max(x['gpu_peak_reserved_gib']for x in measures))
            stats['inference_seconds']=stats['window_inference_seconds']+stats['transform_seconds']+stats['postprocess_seconds']+decision_seconds
            rows={};case_lesions={};files=[]
            for grid,t,affine in [('prepared',truth,a),('native',native,na)]:
                row,ls=compute_metrics(pred[grid],t,affine);row.update(case_id=cid,method=method,recipe=recipe,threshold=value,grid=grid,**stats)
                rows[grid]=row;tables[grid].append(row);case_lesions[grid]=[dict(case_id=cid,method=method,grid=grid,**x)for x in ls];lesions[grid].extend(case_lesions[grid])
                dest=folder/'predictions'/f'{cid}_{grid}_prediction.nii.gz';dest.parent.mkdir(parents=True,exist_ok=True)
                ni=nib.Nifti1Image(pred[grid],affine);ni.header.set_xyzt_units('mm');nib.save(ni,dest);files.append(dest)
            if cid in examples:
                overlay=folder/'overlays'/(cid+'.png');save_overlay(overlay,image,truth,pred['prepared'],cid,'inference-only',rows['prepared'],method);files.append(overlay)
                if cid==cohorts['examples'].get('small'):
                    f=folder/'overlays'/(cid+'_zoom.png');zoom(f,image,truth,pred['prepared'],cid,method);files.append(f)
            receipt(folder,cp,case_identity,files,rows=rows,lesions=case_lesions)
            print(f'{partition} {method} {i}/{len(ids)} {cid}: nativeDice={rows["native"]["dice"]:.4f},F1={rows["native"]["lesion_f1"]:.4f}',flush=True)
            del probability,pred,truth,native,image
        summary={};files=[]
        for grid in tables:
            casepath=folder/(grid+'_per_case.csv');lesionpath=folder/(grid+'_per_lesion.csv');write_csv(casepath,tables[grid])
            if lesions[grid]:write_csv(lesionpath,lesions[grid])
            else:lesionpath.write_text('case_id,method,grid,component,volume_ml,detected,size_group\n',encoding='utf-8')
            summary[grid]=aggregate(tables[grid]);files.extend([casepath,lesionpath])
        write_json(folder/'summary.json',summary);write_json(folder/'efficiency_profile.json',efficiency[recipe]);files.extend([folder/'summary.json',folder/'efficiency_profile.json'])
        files.extend((folder/'case_records').glob('*.json'));receipt(folder,folder/'COMPLETE.json',identity,files,summary=summary,efficiency=efficiency[recipe])
    write_json(work/'COMPLETE.json',dict(study_signature=p['signature'],partition=partition,ids=ids,methods=list(METHODS),smoke=p['smoke']))

def baseline_reproduction(out,p,partition):
    import pandas as pd
    comparisons=[]
    for grid in ['native','prepared']:
        old=pd.read_csv(ROOT/'baseline_reference'/partition/(grid+'_per_case.csv')).set_index('case_id').loc[p[partition+'_ids']]
        new=pd.read_csv(Path(out)/'evaluations'/partition/BASELINE/(grid+'_per_case.csv')).set_index('case_id').loc[p[partition+'_ids']]
        for metric in ['dice','lesion_f1','avd_ml','ald','hd95_mm']:
            delta=(new[metric]-old[metric]).dropna();comparisons.append(dict(grid=grid,metric=metric,n_pairs=len(delta),mean_delta=float(delta.mean()),max_absolute_delta=float(delta.abs().max())))
    review=any(abs(r['mean_delta'])>.001 for r in comparisons if r['metric']=='dice')
    write_json(Path(out)/'evaluations'/partition/'baseline_reproduction.json',dict(comparisons=comparisons,review_required=review,declared_mean_Dice_stop_threshold=.001))
    if review:raise ValueError('Control TTA Dice drift exceeds0.001. Inspect source/data/software before comparing recipes. No automatic precision change.')
