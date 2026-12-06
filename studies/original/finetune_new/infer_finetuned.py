"""Reproducible inference on one prepared NPZ, without reading its lesion annotation."""
import argparse
from pathlib import Path
import numpy as np
import nibabel as nib
import torch
from common import read_json,torch_load,write_json
from finetune_model import load_inference
from runtime import configure
from engine import warmup,infer_margin
from probability_ops import native_margin


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--case',type=Path,required=True,help='Prepared cases/sub-strokecaseXXXX.npz')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--precision',choices=['bf16','fp16'],default='bf16')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    config=read_json(Path(__file__).with_name('configs')/'common.json');config['precision']=a.precision;configure(config)
    total=torch.cuda.get_device_properties(0).total_memory;torch.cuda.set_per_process_memory_fraction(min(12*1024**3/total,.9))
    payload=torch_load(a.checkpoint);dropout=payload.get('condition',{}).get('dropout',0.);del payload
    model=load_inference(a.checkpoint,dropout);warmup(model,a.precision)
    with np.load(a.case,allow_pickle=False) as z:
        image=z['image'].copy();affine=z['affine'].copy();native_affine=z['original_mask_affine'].copy()
        # Header shape is read from the NPY header only, without loading annotation voxel values.
        import zipfile
        with zipfile.ZipFile(a.case) as archive,archive.open('original_mask.npy') as f:
            version=np.lib.format.read_magic(f)
            shape,_,_=np.lib.format._read_array_header(f,version)
    margin,stats=infer_margin(model,image,a.precision)
    for grid,pred,aff in [('prepared',margin>0,affine),('native',native_margin(margin,affine,shape,native_affine)>0,native_affine)]:
        path=a.out/(a.case.stem+'_'+grid+'_prediction.nii.gz')
        img=nib.Nifti1Image(pred.astype(np.uint8),aff);img.header.set_xyzt_units('mm');nib.save(img,path)
    write_json(a.out/'inference_profile.json',stats)
    print('Predictions saved:',a.out)


if __name__=='__main__':main()
