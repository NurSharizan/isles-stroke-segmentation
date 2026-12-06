"""Restore spatial coordinates before equal-weight SOFT probability averaging."""
import numpy as np
from scipy.special import expit
from scipy.ndimage import affine_transform
from metrics import validate_affine

def check_flip_geometry(affine):
    a=validate_affine(affine);basis=a[:3,:3]
    if not np.allclose(basis.T@basis,np.eye(3),atol=1e-3,rtol=0):
        raise ValueError('Expected the reviewed orthonormal 1 mm prepared grid.')
    if int(np.argmax(np.abs(basis[0])))!=0 or abs(basis[0,0])<.9:
        raise ValueError('Axis0 no longer approximates left-right. Review anatomy before applying the predefined flip.')

def flip_image(image):
    # Input is modality-first: (C,X,Y,Z). Both modalities are flipped together.
    return np.ascontiguousarray(np.flip(image,axis=1))

def unflip_margin(margin):
    # Margin has no channel axis: (X,Y,Z).
    return np.ascontiguousarray(np.flip(margin,axis=0))

def native_margin(margin,source_affine,target_shape,target_affine):
    transform=np.linalg.inv(validate_affine(source_affine))@validate_affine(target_affine)
    return affine_transform(margin,matrix=transform[:3,:3],offset=transform[:3,3],output_shape=tuple(target_shape),
                            output=np.float32,order=1,mode='constant',cval=-20,prefilter=False)

def combine_margins(margins):
    if not margins: raise ValueError('No components.')
    shape=margins[0].shape
    if any(x.shape!=shape or x.ndim!=3 or not np.isfinite(x).all() for x in margins):
        raise ValueError('Components must be finite and share a restored 3D grid.')
    # Float64 avoids rounding tiny nonzero margins onto exactly 0.5 while averaging.
    probability=np.zeros(shape,np.float64)
    for margin in margins:probability+=expit(np.asarray(margin,dtype=np.float64))/len(margins)
    # Preserve the original baseline decision EXACTLY, including ties -> background.
    prediction=(margins[0]>0) if len(margins)==1 else (probability>.5)
    return probability.astype(np.float32),prediction.astype(np.uint8)

def combine_on_grids(margins,source_affine,native_shape,native_affine):
    prepared=combine_margins(margins)
    # Each member is independently remapped BEFORE sigmoid/averaging on the native grid.
    # This preserves the old baseline native-grid convention; do not threshold then resample.
    mapped=[native_margin(x,source_affine,native_shape,native_affine) for x in margins]
    native=combine_margins(mapped)
    return {'prepared':prepared,'native':native}
