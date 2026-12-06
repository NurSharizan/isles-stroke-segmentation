"""Score all fixed recipes on native and prepared grids; save every patient."""
from pathlib import Path
import time
import numpy as np
import nibabel as nib
from common import read_json,write_json,write_csv,aggregate,ROOT
from metrics import compute_metrics
from engine import save_overlay,comparison_rgba
from probability_ops import combine_on_grids
from study_utils import METHODS,COMPONENTS,LABELS,receipt,existing_receipt,all_files

def save_nifti(path,array,affine):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    img=nib.Nifti1Image(array,affine);img.header.set_xyzt_units('mm');nib.save(img,path)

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

def profiles(out,protocol):
    from models import build_base,InferenceAdapter
    from arithmetic_profile import count_arithmetic
    out=Path(out);model_profiles={}
    for variant,reference in protocol['inputs'].items():
        path=out/'profiles'/(variant+'.json')
        if path.exists():model_profiles[variant]=read_json(path);continue
        model=InferenceAdapter(build_base(variant,checkpointing=False),variant).eval().to('meta')
        p=count_arithmetic(model,model.input_channels,96)
        if p['arithmetic_unsupported_ops']:raise ValueError('Incomplete arithmetic estimate: '+variant)
        parameters=sum(x.numel() for x in model.parameters())
        if parameters!=reference['parameters']:raise ValueError('Wrong parameter count: '+variant)
        p.update(model=variant,parameters=parameters,input_shape=[1,model.input_channels,96,96,96],
                 checkpoint_sha256=reference['checkpoint_sha256'])
        write_json(path,p);model_profiles[variant]=p;del model
    recipes={}
    for name,components in METHODS.items():
        variants=[COMPONENTS[c][0] for c in components]
        recipes[name]=dict(parameters=sum(model_profiles[m]['parameters'] for m in set(variants)),
            network_gflops_fma2=sum(model_profiles[m]['arithmetic_gflops_fma2'] for m in variants),
            network_passes_per_window=len(variants),distinct_models=len(set(variants)),
            primary_single_model_budget_met=len(set(variants))==1 and sum(model_profiles[m]['parameters'] for m in set(variants))<2200000,
            note='Parameters count DISTINCT models once. TTA doubles network work, not parameters. Ensemble networks execute sequentially; peak GPU memory is max, not sum. FLOPs cover networks only, excluding CPU resampling/probability combination.')
    write_json(out/'profiles/recipe_efficiency.json',recipes)
    return recipes

def evaluate_recipes(data,out,protocol,partition,ids,fingerprint,component_stats):
    out=Path(out);work=out/'evaluations'/partition;work.mkdir(parents=True,exist_ok=True)
    efficient=profiles(out,protocol)
    for method,components in METHODS.items():
        folder=work/method
        identity=dict(study_signature=protocol['signature'],method=method,components=components,partition=partition,
                      ids=ids,data_fingerprint=fingerprint,smoke=protocol['smoke'])
        if existing_receipt(folder,folder/'COMPLETE.json',identity):
            print('Verified and skipped completed method:',method,flush=True);continue
        tables={'prepared':[],'native':[]};lesions={'prepared':[],'native':[]}
        for index,cid in enumerate(ids,1):
            case_identity=dict(identity=identity,case_id=cid)
            record_path=folder/'case_records'/(cid+'.json')
            saved=existing_receipt(folder,record_path,case_identity)
            if saved:
                for grid in tables:tables[grid].append(saved['rows'][grid]);lesions[grid].extend(saved['lesions'][grid])
                continue
            with np.load(Path(data)/'cases'/f'{cid}.npz',allow_pickle=False) as z:
                image=z['image'].copy();truth=z['mask'].copy();affine=z['affine'].copy()
                native_truth=z['original_mask'].copy();native_affine=z['original_mask_affine'].copy()
            margins=[np.load(out/'cache'/partition/c/(cid+'.npy'),allow_pickle=False) for c in components]
            started=time.perf_counter();combined=combine_on_grids(margins,affine,native_truth.shape,native_affine)
            postprocess=time.perf_counter()-started
            measurements=[component_stats[c][cid] for c in components]
            def peak(key):
                values=[float(x[key]) for x in measurements if x.get(key) is not None]
                return max(values) if values else float('nan')
            stats=dict(inference_fp32_retry_windows=sum(x.get('inference_fp32_retry_windows',0) for x in measurements),network_windows=sum(x.get('network_windows',0) for x in measurements),window_inference_seconds=sum(x['window_inference_seconds'] for x in measurements),
                       transform_seconds=sum(x['transform_seconds'] for x in measurements),postprocess_seconds=postprocess,
                       inference_seconds=sum(x['inference_seconds'] for x in measurements)+postprocess,
                       gpu_peak_allocated_gib=peak('gpu_peak_allocated_gib'),gpu_peak_reserved_gib=peak('gpu_peak_reserved_gib'))
            rows={};case_lesions={};files=[]
            for grid,target,a in [('prepared',truth,affine),('native',native_truth,native_affine)]:
                probability,prediction=combined[grid]
                row,ls=compute_metrics(prediction,target,a)
                row.update(case_id=cid,method=method,grid=grid,**stats)
                case_lesions[grid]=[dict(case_id=cid,method=method,grid=grid,**l) for l in ls]
                rows[grid]=row;tables[grid].append(row);lesions[grid].extend(case_lesions[grid])
                dest=folder/'predictions'/f'{cid}_{grid}_prediction.nii.gz'
                save_nifti(dest,prediction.astype(np.uint8),a);files.append(dest)
                if protocol['save_probabilities']:
                    dest=folder/'probabilities'/f'{cid}_{grid}_probability.nii.gz'
                    save_nifti(dest,probability.astype(np.float32),a);files.append(dest)
            pred=combined['prepared'][1];overlay=folder/'overlays'/(cid+'.png')
            save_overlay(overlay,image,truth,pred,cid,'inference only',rows['prepared'],LABELS[method]);files.append(overlay)
            volume=rows['native']['reference_volume_ml']
            if 0<volume<=1 and truth.any():
                zoom=folder/'overlays'/(cid+'_zoom.png');zoom_overlay(zoom,image,truth,pred,cid,LABELS[method]);files.append(zoom)
            receipt(folder,record_path,case_identity,files,rows=rows,lesions=case_lesions)
            print(f'{partition} {method}: {index}/{len(ids)} {cid}; native Dice={rows["native"]["dice"]:.4f}; F1={rows["native"]["lesion_f1"]:.4f}',flush=True)
            del margins,combined,image,truth,native_truth
        summary={}
        for grid in tables:
            # Emit a valid header even if a smoke subset contains no positive lesions.
            write_csv(folder/(grid+'_per_case.csv'),tables[grid])
            if lesions[grid]:write_csv(folder/(grid+'_per_lesion.csv'),lesions[grid])
            else:
                p=folder/(grid+'_per_lesion.csv');p.parent.mkdir(parents=True,exist_ok=True)
                p.write_text('case_id,method,grid,component,volume_ml,detected,size_group\n',encoding='utf-8')
            summary[grid]=aggregate(tables[grid])
        write_json(folder/'summary.json',summary);write_json(folder/'efficiency_profile.json',efficient[method])
        receipt(folder,folder/'COMPLETE.json',identity,all_files(folder),summary=summary,efficiency=efficient[method])
    write_json(work/'protocol.json',dict(study_signature=protocol['signature'],partition=partition,ids=ids,
                methods=METHODS,precision=protocol['precision'],smoke=protocol['smoke']))
    write_json(work/'COMPLETE.json',dict(study_signature=protocol['signature'],ids=ids,methods=list(METHODS),
                partition=partition,smoke=protocol['smoke']))
    return work
