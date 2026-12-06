"""Float64 probability decisions after member-wise native logit remapping."""
import numpy as np
from scipy.special import expit
from probability_ops import native_margin

def probability_mean(margins):
    if not margins:raise ValueError('No margins.')
    shape=margins[0].shape
    if any(m.shape!=shape or m.ndim!=3 or not np.isfinite(m).all()for m in margins):raise ValueError('Finite restored margins on one3D grid required.')
    result=np.zeros(shape,np.float64)
    for m in margins:result+=expit(np.asarray(m,np.float64))/len(margins)
    return result

def two_recipes(margins,prepared_affine,native_shape,native_affine):
    """Input flips already undone. Cross policy=(N_TTA+C_TTA)/2, fixed weights."""
    required=['N_original','N_flip','C_original','C_flip']
    if set(margins)!=set(required):raise ValueError('All four fixed component passes required.')
    shapes={m.shape for m in margins.values()}
    if len(shapes)!=1:raise ValueError('Prepared margin shapes differ.')
    mapped={k:native_margin(margins[k],prepared_affine,native_shape,native_affine)for k in required}
    result={}
    for grid,values in [('prepared',margins),('native',mapped)]:
        n=probability_mean([values['N_original'],values['N_flip']])
        c=probability_mean([values['C_original'],values['C_flip']])
        result[grid]={'N_TTA':n,'CrossPolicy_TTA':(n+c)/2}
    return result

def threshold(probability,value):
    p=np.asarray(probability)
    if p.ndim!=3 or not np.isfinite(p).all()or p.min()<0 or p.max()>1:raise ValueError('Finite3D probability map in[0,1] required.')
    if not 0<value<1:raise ValueError('Threshold must be in(0,1).')
    # Strict greater-than: ties are background, same as prior TTA evaluator.
    return (p>float(value)).astype(np.uint8)
