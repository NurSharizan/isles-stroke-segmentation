"""Read-only verification of the original prepared export, split and all 250 caches."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

EXPECTED_SPLIT_SHA='117e09d1f53bd33cd56d59c4770ebb26cdac1310bdec81c5985d07d3a777adfa'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def require(value,message):
    if not value:raise ValueError(message)

def verify(root,deep=True):
    root=Path(root)
    read=lambda name:json.loads((root/name).read_text(encoding='utf-8-sig'))
    complete=read('COMPLETE.json')
    require(complete['records']==250,'Expected 250 completed records.')
    for name,key in [('split.json','split_sha256'),('quality_summary.csv','quality_summary_sha256'),('summary.json','summary_sha256')]:
        require(sha(root/name)==complete[key],f'Checksum mismatch: {name}')
    require(sha(root/'split.json')==EXPECTED_SPLIT_SHA,'This is not the project frozen split.')
    split=read('split.json');weights=read('training_sampling_weights.json')
    ids=[]
    for key,size in [('train',175),('val',25),('test',50)]:
        require(len(split[key])==size,f'Unexpected {key} size.')
        ids+=split[key]
    require(len(set(ids))==250,'Repeated IDs across/within partitions.')
    require(set(weights)==set(split['train']),'Weights do not cover training IDs exactly.')
    for cid in split['train']:
        expected=.5 if cid in ('sub-strokecase0090','sub-strokecase0169') else 1.
        require(weights[cid]==expected,f'Unexpected weight for {cid}')
    require({'sub-strokecase0090','sub-strokecase0169','sub-strokecase0150','sub-strokecase0170'}<=set(split['train']),'Flagged training records moved.')
    require('sub-strokecase0151' in split['val'],'Empty validation record moved.')
    with (root/'quality_summary.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    require(len(rows)==250 and {r['id'] for r in rows}==set(ids),'Quality table coverage differs.')
    require({p.stem for p in (root/'cases').glob('*.npz')}==set(ids),'Missing or extra NPZ files.')
    empties=[]
    for i,row in enumerate(rows,1):
        cid=row['id'];path=root/'cases'/(cid+'.npz')
        require(cid in split[row['partition']],f'Partition mismatch: {cid}')
        require(sha(path)==row['cache_sha256'],f'Changed cache: {cid}')
        if deep:
            with np.load(path,allow_pickle=False) as d:
                image,mask,affine=d['image'],d['mask'],d['affine']
                require(image.shape==(2,)+mask.shape and mask.ndim==3,f'Invalid dimensions: {cid}')
                require(image.dtype==np.float32 and mask.dtype==np.uint8,f'Invalid dtype: {cid}')
                require(np.isfinite(image).all() and np.isin(mask,[0,1]).all(),f'Invalid values: {cid}')
                require(affine.shape==(4,4) and np.isfinite(affine).all(),f'Invalid affine: {cid}')
                require(np.allclose(affine[:3,:3].T@affine[:3,:3],np.eye(3),atol=1e-3,rtol=0),f'Expected 1 mm orthonormal grid: {cid}')
                require(int(mask.sum())==int(row['resampled_lesion_voxels']),f'Lesion count mismatch: {cid}')
                require(int(d['original_mask'].sum())==int(row['native_lesion_voxels']),f'Native count mismatch: {cid}')
                if not mask.any():empties.append(cid)
                if int(row['native_lesion_voxels'])>0:require(mask.any(),f'Lesion vanished: {cid}')
                for channel in image:
                    values=channel[channel!=0]
                    require(values.size>0,f'Empty modality: {cid}')
                    require(abs(float(values.mean()))<.01 and abs(float(values.std())-1)<.01,f'Unexpected normalization: {cid}')
        if i%25==0:print(f'Verified {i}/250',flush=True)
    if deep:require(set(empties)=={'sub-strokecase0150','sub-strokecase0151','sub-strokecase0170'},'Unexpected empty masks.')
    result=dict(status='PASS',cases_verified=250,split_counts={k:len(split[k]) for k in ('train','val','test')},
        split_sha256=sha(root/'split.json'),deep_array_checks=deep,training_weight_sum=sum(weights.values()))
    print(json.dumps(result,indent=2));return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True)
    p.add_argument('--hashes-only',action='store_true');p.add_argument('--report',type=Path)
    a=p.parse_args();result=verify(a.data,not a.hashes_only)
    if a.report:
        a.report.parent.mkdir(parents=True,exist_ok=True)
        a.report.write_text(json.dumps(result,indent=2),encoding='utf-8')
