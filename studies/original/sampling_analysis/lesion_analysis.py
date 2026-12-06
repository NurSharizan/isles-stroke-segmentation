"""Native-space component analysis. Size-attributed F1 is an exploratory definition.

Overall ISLES metrics are unchanged. All matching occurs on FULL masks first.
TP/FN use reference component size; unmatched FP uses predicted component size.
Do not relabel large overlapping predictions as FP just by masking out large truth.
Also report ordinary case-wise F1 on small-total-volume patients (<=1mL), which
retains the original official-style counting convention with no size attribution.
"""
import sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0,str(Path(__file__).resolve().parent/'gpu_core'))
from metrics import compute_metrics,validate_affine

BINS=['very_small_lt_0.1ml','small_0.1_to_1ml','medium_gt1_to_5ml','large_gt5ml']

def size_bin(v):
    return BINS[0] if v<.1 else BINS[1] if v<=1 else BINS[2] if v<=5 else BINS[3]

def component_analysis(pred,truth,affine):
    pred=np.asarray(pred);truth=np.asarray(truth);affine=validate_affine(affine)
    if pred.shape!=truth.shape or pred.ndim!=3 or not np.isin(pred,[0,1]).all() or not np.isin(truth,[0,1]).all():
        raise ValueError('Aligned binary 3D masks required; no automatic mask interpolation.')
    pred=pred.astype(bool);truth=truth.astype(bool);structure=np.ones((3,3,3),bool)
    pl,npred=ndi.label(pred,structure);tl,nt=ndi.label(truth,structure)
    pv=np.bincount(pl.ravel(),minlength=npred+1);tv=np.bincount(tl.ravel(),minlength=nt+1)
    unit=abs(np.linalg.det(affine[:3,:3]))/1000
    overlap=pred&truth
    pairs=np.unique(np.stack([tl[overlap],pl[overlap]],1),axis=0) if overlap.any() else np.empty((0,2),int)
    matched_pred=set(pairs[:,1].tolist());detected=set(pairs[:,0].tolist())
    members={i:[] for i in range(1,nt+1)}
    for t,p in pairs:members[int(t)].append(int(p))
    intersections=np.bincount(tl[overlap],minlength=nt+1)
    rows=[]
    for i in range(1,nt+1):
        touches=members[i];union_n=int(pv[touches].sum()) if touches else 0
        # Whole touching-prediction union: merges can cover other lesions/background.
        # This is not one-to-one Dice and must not replace primary patient Dice.
        md=2*int(intersections[i])/(int(tv[i])+union_n) if touches else np.nan
        rows.append(dict(kind='reference',component=i,volume_ml=float(tv[i]*unit),size_bin=size_bin(tv[i]*unit),
                         detected=i in detected,matched_prediction_components=len(touches),
                         matched_union_dice=float(md),matched_union_volume_error_ml=abs(union_n-tv[i])*unit if touches else np.nan,
                         merged_prediction=any(np.count_nonzero(pairs[:,1]==p)>1 for p in touches)))
    for i in range(1,npred+1):
        if i not in matched_pred:rows.append(dict(kind='unmatched_prediction',component=i,volume_ml=float(pv[i]*unit),
            size_bin=size_bin(pv[i]*unit),detected=False,matched_prediction_components=0,matched_union_dice=np.nan,
            matched_union_volume_error_ml=np.nan,merged_prediction=False))
    counts=[]
    for name in BINS+['small_le1ml']:
        sub=[x for x in rows if (x['volume_ml']<=1 if name=='small_le1ml' else x['size_bin']==name)]
        refs=[x for x in sub if x['kind']=='reference'];tp=sum(x['detected'] for x in refs);fn=len(refs)-tp
        fp=sum(x['kind']=='unmatched_prediction' for x in sub)
        counts.append(dict(size_bin=name,tp=tp,fn=fn,fp=fp,reference_components=len(refs)))
    return rows,counts

def pool_counts(rows):
    tp=sum(x['tp'] for x in rows);fn=sum(x['fn'] for x in rows);fp=sum(x['fp'] for x in rows)
    return dict(tp=tp,fn=fn,fp=fp,reference_components=tp+fn,
                recall=tp/(tp+fn) if tp+fn else np.nan,
                size_attributed_precision=tp/(tp+fp) if tp+fp else np.nan,
                size_attributed_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan)
