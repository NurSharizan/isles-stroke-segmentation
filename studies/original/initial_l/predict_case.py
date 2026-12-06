"""Export one prepared-case segmentation on prepared and native mask grids.
No official evaluation metrics. Default restricts inference to validation IDs.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import nibabel as nib
from nibabel.processing import resample_from_to
import torch
from monai.inferers import sliding_window_inference

COMMIT='803f7efed9b728ac93ae4e0d8a2602501135241f'

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--case',required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--allow-test',action='store_true')
    a=p.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('CUDA required.')
    split=json.loads((a.data/'split.json').read_text(encoding='utf-8-sig'))
    allowed=set(split['val']) | (set(split['test']) if a.allow_test else set())
    if a.case not in allowed:raise ValueError('Use a validation case; reserve --allow-test for final frozen evaluation.')
    actual=subprocess.check_output(['git','-C',str(a.repo),'rev-parse','HEAD'],text=True).strip()
    if actual!=COMMIT:raise ValueError('Wrong repository commit.')
    # Only trusted project-created checkpoints; state includes Python config objects.
    ckpt=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    sys.path.insert(0,str(a.repo.resolve()))
    from networks.MedNeXt.mednextv1.EfficientMedNext_Full import EfficientMedNeXt_L
    model=EfficientMedNeXt_L(in_channels=2,n_channels=32,n_classes=2,kernel_sizes=[1,3,5],
        strides=[1,1,1],uniform_dec_channels=32,deep_supervision=True,do_res=True,do_res_up_down=True,
        block_counts=[3,4,4,4,4,4,4,4,3],norm_type='group',dim='3d',grn=False,checkpoint_style='outside_block').cuda()
    model.load_state_dict(ckpt['model']);model.eval();model.outside_block_checkpointing=False
    with np.load(a.data/'cases'/(a.case+'.npz'),allow_pickle=False) as d:
        image=d['image'].copy();affine=d['affine'].copy()
        native_shape=d['original_mask'].shape;native_affine=d['original_mask_affine'].copy()
    @torch.no_grad()
    def predictor(patch):
        with torch.autocast('cuda',dtype=torch.float16):return model(patch)[0].float()
    with torch.no_grad():
        logits=sliding_window_inference(torch.from_numpy(image).float()[None],(96,96,96),1,
            predictor,overlap=.5,mode='gaussian',sw_device='cuda',device='cpu')
    if not torch.isfinite(logits).all():raise RuntimeError('Nonfinite prediction.')
    margin=(logits[0,1]-logits[0,0]).numpy().astype(np.float32)
    prepared=(margin>0).astype(np.uint8)
    native_margin=resample_from_to(nib.Nifti1Image(margin,affine),(native_shape,native_affine),order=1,mode='constant',cval=-20)
    native=(np.asanyarray(native_margin.dataobj)>0).astype(np.uint8)
    a.out.mkdir(parents=True,exist_ok=True)
    for tag,mask,grid in [('prepared',prepared,affine),('native',native,native_affine)]:
        target=a.out/f'{a.case}_{tag}_prediction.nii.gz'
        if target.exists():raise FileExistsError(f'Output exists: {target}')
        volume=nib.Nifti1Image(mask,grid);volume.header.set_xyzt_units('mm')
        nib.save(volume,target);print('Saved:',target)
    (a.out/f'{a.case}_prediction_info.json').write_text(json.dumps(dict(case_id=a.case,
        checkpoint=str(a.checkpoint.resolve()),checkpoint_step=ckpt.get('step'),repo_commit=COMMIT,
        native_method='Linearly resample foreground-minus-background logits, then threshold at zero.',
        metrics='Not computed; this export is not official ISLES evaluation.'),indent=2))
