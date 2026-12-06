"""Deploy the already validation-frozen recipe on one prepared case; no metric tuning."""
import argparse,time
from pathlib import Path
import gc
import numpy as np
import nibabel as nib
from common import read_json,write_json,ROOT
from study_protocol import load,freeze
from runtime import configure
from study_utils import METHODS,RECIPES
from inference_cache import model_load
from engine import warmup,infer_margin
from probability_ops import check_flip_geometry,flip_image,unflip_margin,native_margin
from calibration_math import probability_mean,threshold

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--study',type=Path,required=True);a.add_argument('--case',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--single-model',action='store_true',help='Use the separately frozen size-compliant N_TTA selection.');args=a.parse_args()
    if args.out.resolve()==args.case.resolve()or ROOT==args.out.resolve()or ROOT in args.out.resolve().parents:raise ValueError('Use a new external prediction folder.')
    p=load(args.study);f=read_json(args.study/'FROZEN_TEST_PROTOCOL.json')
    if f['study_signature']!=p['signature']or freeze(args.study,p)!=f:raise ValueError('Frozen study/validation choice differs.')
    method=f['selected_single_model_method']if args.single_model else f['selected_method'];setting=METHODS[method];cfg=read_json(ROOT/'configs/common.json');cfg['precision']='bf16';cfg['numerical'].update(forward_fp32_retry=False,gpu_memory_cap_gib=p['memory_gib']);configure(cfg)
    with np.load(args.case,allow_pickle=False)as z:
        image=z['image'].copy();a=z['affine'].copy();na=z['original_mask_affine'].copy();shape=z['original_mask'].shape
    # Labels are not used for decisions. original_mask provides native grid metadata in this prepared format.
    check_flip_geometry(a);by_role={};stats=[]
    import torch
    for role in RECIPES[setting['recipe']]['distinct_models']:
        model=model_load(role,p);warmup(model,'bf16');m=[]
        for flip in [False,True]:
            source=flip_image(image)if flip else image;margin,s=infer_margin(model,source,'bf16');margin=unflip_margin(margin)if flip else margin
            m.append(native_margin(margin,a,shape,na));stats.append(s)
        by_role[role]=probability_mean(m);del model;gc.collect();torch.cuda.empty_cache()
    prob=sum(by_role.values())/len(by_role);prediction=threshold(prob,setting['threshold']);args.out.mkdir(parents=True,exist_ok=True)
    ni=nib.Nifti1Image(prediction,na);ni.header.set_xyzt_units('mm');nib.save(ni,args.out/'lesion_prediction_native.nii.gz')
    nib.save(nib.Nifti1Image(prob.astype(np.float32),na),args.out/'lesion_probability_native.nii.gz')
    write_json(args.out/'inference.json',dict(method=method,setting=setting,precision='bf16',network_component_stats=stats,threshold_decision_dtype='float64',saved_display_probability_dtype='float32',checkpoint_sha256=f['checkpoint_sha256']))
    print(args.out/'lesion_prediction_native.nii.gz')

if __name__=='__main__':main()
