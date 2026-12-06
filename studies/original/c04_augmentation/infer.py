"""Reproducible, label-free inference on prepared DWI/ADC inputs; no reference mask is needed."""
import argparse
from pathlib import Path
import numpy as np
import nibabel as nib
from common import read_json,write_json,torch_load,sha,settings,ROOT
from models import build_base,InferenceAdapter
from runtime import configure
from engine import warmup,infer_margin
from metrics import validate_affine

def infer(checkpoint,input_path,output):
    payload=torch_load(checkpoint);variant=payload['variant'];config=settings();configure(config)
    if variant!='L_DWI_ADC' or payload['config']['settings']['precision']!='bf16':raise ValueError('Only matched BF16 L DWI+ADC weights supported.')
    model=build_base(variant,checkpointing=False);model.load_state_dict(payload['model'],strict=True)
    model=InferenceAdapter(model,variant).cuda().eval()
    with np.load(input_path,allow_pickle=False) as z:
        image=z['image'].copy();affine=z['affine'].copy()
    if image.ndim!=4 or image.shape[0]<model.input_channels or not np.isfinite(image).all():raise ValueError('Expected finite normalized modality-first image and affine.')
    affine=validate_affine(affine)
    if not np.allclose(affine[:3,:3].T@affine[:3,:3],np.eye(3),atol=1e-3,rtol=0):raise ValueError('Inference input must be on the prepared orthonormal 1 mm DWI grid.')
    warmup(model,config['precision']);margin,stats=infer_margin(model,image,config['precision']);prediction=(margin>0).astype(np.uint8)
    output=Path(output).resolve()
    if output.exists()or output==Path(input_path).resolve()or ROOT in output.parents:raise ValueError('Use a NEW external prediction path.')
    output.parent.mkdir(parents=True,exist_ok=True)
    ni=nib.Nifti1Image(prediction,affine);ni.header.set_xyzt_units('mm');nib.save(ni,output)
    write_json(str(output)+'.json',dict(variant=variant,checkpoint_sha256=sha(checkpoint),input_sha256=sha(input_path),prediction_grid='prepared 1 mm DWI space',
        threshold='foreground-background margin > 0',precision=config['precision'],**stats))
    print('Saved prediction:',output)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();infer(a.checkpoint,a.input,a.output)
