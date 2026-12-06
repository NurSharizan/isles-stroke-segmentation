"""Preview unaugmented training patches only; fail if any transform is nonidentity."""
import argparse
from pathlib import Path
from common import settings,write_json,write_csv
from training_policy import TrainingSampler
from engine import save_overlay


def preview(data,out,count=12,precision=None):
    c=settings(precision);sampler=TrainingSampler(data,c['augmentation'],c['seed']);rows=[]
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    for i in range(count):
        x,y,meta=sampler.sample();save_overlay(out/f'patch_{i:03d}_{meta["case_id"]}.png',x,y,y.astype(bool),meta['case_id'],0)
        # This is a supplied-label overlay, not a model prediction/accuracy result.
        rows.append(dict(index=i,case_id=meta['case_id'],sampling_mode=meta['sampling_mode'],lesion_voxels=meta['lesion_voxels'],parameters=str(meta['parameters'])))
    write_csv(out/'patches.csv',rows);write_json(out/'POLICY.json',dict(augmentation=False,excluded=['sub-strokecase0090','sub-strokecase0169'],
        note='Reference mask shown as both operands solely to preview alignment; green is supplied mask, not a prediction. Random crop selection remains.'))
    print('Unaugmented patch previews:',out)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--count',type=int,default=12);p.add_argument('--precision',choices=['bf16','fp16']);a=p.parse_args();preview(a.data,a.out,a.count,a.precision)
