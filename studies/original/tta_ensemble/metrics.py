"""ISLES22-compatible 26-connected overlap metrics plus physical-space HD95.

HD95 = max of the two directed 95th-percentile surface distances (MONAI convention).
Both-empty=0; one-empty=NaN and explicitly flagged. A separately named sensitivity
score substitutes the image-grid diagonal for one-empty masks. Never pool that
sensitivity score into standard HD95 without its label.
"""
import itertools
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

STRUCTURE=np.ones((3,3,3),dtype=bool)

def validate_affine(a):
    a=np.asarray(a,float)
    if a.shape!=(4,4) or not np.isfinite(a).all() or not np.allclose(a[3],[0,0,0,1]):
        raise ValueError('Invalid NIfTI affine.')
    if abs(np.linalg.det(a[:3,:3]))<1e-10: raise ValueError('Singular affine.')
    return a

def grid_diagonal(shape,affine):
    corners=np.array(list(itertools.product(*[(0,n-1) for n in shape])),float)
    world=corners@affine[:3,:3].T+affine[:3,3]
    return float(np.linalg.norm(world[:,None]-world[None,:],axis=-1).max())

def hausdorff95(pred,truth,affine):
    if not pred.any() and not truth.any(): return 0.,'both_empty'
    if not pred.any() or not truth.any(): return float('nan'),'one_empty'
    # Six-neighbour surface extraction; object counting elsewhere uses 26-connectivity.
    p=pred & ~ndi.binary_erosion(pred, border_value=0)
    t=truth & ~ndi.binary_erosion(truth, border_value=0)
    basis=affine[:3,:3]; spacing=np.linalg.norm(basis,axis=0)
    unit=basis/spacing
    if np.allclose(unit.T@unit,np.eye(3),atol=1e-5,rtol=0):
        dt=ndi.distance_transform_edt(~t,sampling=spacing); pt=np.percentile(dt[p],95);del dt
        dt=ndi.distance_transform_edt(~p,sampling=spacing); tp=np.percentile(dt[t],95);del dt
    else:
        # Full affine handles shear without pretending voxel spacings are sufficient.
        pw=np.argwhere(p)@basis.T+affine[:3,3];tw=np.argwhere(t)@basis.T+affine[:3,3]
        pt=np.percentile(cKDTree(tw).query(pw,k=1)[0],95)
        tp=np.percentile(cKDTree(pw).query(tw,k=1)[0],95)
    return float(max(pt,tp)),'both_nonempty'

def compute_metrics(pred,truth,affine):
    pred=np.asarray(pred);truth=np.asarray(truth)
    if pred.ndim!=3 or pred.shape!=truth.shape: raise ValueError('Masks must share a 3D grid.')
    if not np.isin(pred,[0,1]).all() or not np.isin(truth,[0,1]).all(): raise ValueError('Masks must be binary.')
    pred=pred.astype(bool);truth=truth.astype(bool);affine=validate_affine(affine)
    pl,npred=ndi.label(pred,STRUCTURE);tl,ntrue=ndi.label(truth,STRUCTURE)
    intersection=pred & truth;tpvox=int(intersection.sum());pv=int(pred.sum());tv=int(truth.sum())
    detected=np.unique(tl[intersection]); detected=detected[detected>0]
    matched_pred=np.unique(pl[intersection]);matched_pred=matched_pred[matched_pred>0]
    tp=len(detected);fn=ntrue-tp;fp=npred-len(matched_pred)
    volume=float(abs(np.linalg.det(affine[:3,:3]))/1000.)
    volumes=np.bincount(tl.ravel(),minlength=ntrue+1)[1:]*volume
    is_small=volumes<=1.0
    small_detected=int(is_small[detected-1].sum()) if len(detected) else 0
    hd,status=hausdorff95(pred,truth,affine)
    result=dict(dice=2*tpvox/(pv+tv) if pv+tv else 1.,
        lesion_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.,
        avd_ml=abs(pv-tv)*volume,ald=abs(npred-ntrue),hd95_mm=hd,hd95_status=status,
        hd95_penalized_mm=grid_diagonal(truth.shape,affine) if status=='one_empty' else hd,
        small_lesion_recall=small_detected/int(is_small.sum()) if is_small.any() else float('nan'),
        small_lesions=int(is_small.sum()),small_lesions_detected=small_detected,
        lesion_tp=tp,lesion_fp=fp,lesion_fn=fn,reference_lesions=ntrue,predicted_lesions=npred,
        voxel_precision=tpvox/pv if pv else (1. if not tv else 0.),
        voxel_recall=tpvox/tv if tv else (1. if not pv else 0.),
        iou=tpvox/(pv+tv-tpvox) if pv+tv-tpvox else 1.,
        empty_target=not bool(tv),target_voxels=tv,predicted_voxels=pv,
        reference_volume_ml=tv*volume,predicted_volume_ml=pv*volume)
    lesions=[dict(component=i+1,volume_ml=float(v),detected=bool(i+1 in detected),
        size_group='small_le_1ml' if v<=1 else ('medium_1to10ml' if v<=10 else 'large_gt10ml'))
        for i,v in enumerate(volumes)]
    return result,lesions
