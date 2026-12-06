"""Reproducible BF16 inference for one prepared case using a frozen screening winner."""
import argparse,sys,time
from pathlib import Path
import numpy as np
import nibabel as nib
from result_io import ROOT,read,write,sha

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--study-root',type=Path,required=True)
    ap.add_argument('--case-npz',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    frozen=read(a.study_root/'FROZEN_TEST_PROTOCOL.json')
    if frozen['mode']!='screen':raise ValueError('This deployment command uses the screening winner; factorial recipes remain separate.')
    method=frozen['validation_selected_condition'];seed=frozen['deployment_seed'];folder=a.study_root/f'seed_{seed}'
    cp=folder/('inputs/runs/L_DWI_ADC/best.pt'if method=='baseline'else f'runs/{method}/best.pt')
    if not cp.exists():cp=a.study_root.parent/'deployment/screen_selected.pt'
    expected=frozen['validation_records'][f'seed_{seed}']['items'][method]['checkpoint_sha256']
    if sha(cp)!=expected:raise ValueError('Frozen deployment checkpoint changed.')
    sys.path.insert(0,str(ROOT/'gpu_core'))
    from runtime import configure
    from finetune_model import load_inference
    from engine import warmup,infer_margin,to_native
    import torch
    p=read(folder/'STUDY_PROTOCOL.json');configure(p['config'])
    with np.load(a.case_npz,allow_pickle=False)as z:
        image=z['image'].copy();affine=z['affine'].copy();native_shape=z['original_mask'].shape;native_affine=z['original_mask_affine'].copy()
    # Reference labels are not read for decisions; this prepared format supplies native grid.
    model=load_inference(cp,0.);warmup(model,'bf16');margin,stats=infer_margin(model,image,'bf16')
    tick=time.perf_counter();pred=to_native(margin,affine,native_shape,native_affine);stats['native_mapping_seconds']=time.perf_counter()-tick
    a.out.mkdir(parents=True,exist_ok=True);ni=nib.Nifti1Image(pred.astype(np.uint8),native_affine);ni.header.set_xyzt_units('mm');nib.save(ni,a.out/'lesion_prediction_native.nii.gz')
    write(a.out/'inference.json',dict(method=method,seed=seed,checkpoint_sha256=expected,precision='bf16',threshold='native continuous logit margin>0',**stats))
    print(a.out/'lesion_prediction_native.nii.gz')

if __name__=='__main__':main()
