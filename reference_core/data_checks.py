"""Verify the original prepared export or this package's reproducible raw-data export."""
import argparse
import csv
from pathlib import Path
import numpy as np
from common import ROOT,read_json,write_json,digest,sha,DUPLICATES
from metrics import validate_affine

def metadata(root):
    root=Path(root);split=read_json(root/'split.json');weights=read_json(root/'training_sampling_weights.json')
    if split!=read_json(ROOT/'reference_split.json'):raise ValueError('Use the frozen original 175/25/50 patient split.')
    if weights!=read_json(ROOT/'reference_weights.json'):raise ValueError('Original training weights required: duplicate pair 0.5 each, all others 1.')
    ids=split['train']+split['val']+split['test']
    if len(set(ids))!=250 or list(map(len,[split['train'],split['val'],split['test']]))!=[175,25,50]:raise ValueError('Patient leakage or wrong partition size.')
    if not set(DUPLICATES)<=set(split['train']):raise ValueError('Duplicate group must stay wholly in training.')
    names=['split.json','training_sampling_weights.json','quality_summary.csv','summary.json','COMPLETE.json']
    hashes={n:sha(root/n) for n in names};complete=read_json(root/'COMPLETE.json')
    for name,key in [('split.json','split_sha256'),('quality_summary.csv','quality_summary_sha256'),('summary.json','summary_sha256')]:
        if hashes[name]!=complete[key]:raise ValueError('Prepared export integrity mismatch: '+name)
    if complete.get('data_export_version')!='full45-prepared-v1' and hashes['quality_summary.csv']!='97bd8bb7bd147ff64ec0075a785cce4315bd982755fc09ee8ef8ac5ef18dd4aa':
        raise ValueError('Unknown prepared export. Use your original preprocessed_all folder or a complete prepare_data.py export.')
    with (root/'quality_summary.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    if len(rows)!=250 or {r['id'] for r in rows}!=set(ids):raise ValueError('Incomplete or duplicate quality manifest rows.')
    return hashes,split,{r['id']:r for r in rows}

def verify_case(path,row):
    if sha(path)!=row['cache_sha256']:raise ValueError('Changed prepared cache: '+row['id'])
    with np.load(path,allow_pickle=False) as z:
        image=z['image'];mask=z['mask'];native=z['original_mask'];a=validate_affine(z['affine']);na=validate_affine(z['original_mask_affine'])
        if image.shape!=(2,)+mask.shape or mask.ndim!=3 or native.ndim!=3:raise ValueError('Expected aligned 2-channel 3D arrays.')
        if not np.isfinite(image).all() or not np.isin(mask,[0,1]).all() or not np.isin(native,[0,1]).all():raise ValueError('Invalid intensities or binary labels.')
        if not np.allclose(a[:3,:3].T@a[:3,:3],np.eye(3),atol=1e-3,rtol=0):raise ValueError('Prepared grid is not orthonormal 1 mm.')
        if int(mask.sum())!=int(row['resampled_lesion_voxels']) or int(native.sum())!=int(row['native_lesion_voxels']):raise ValueError('Annotation count changed.')
        # Fingerprint excludes annotation: this detects the retained identical MRI pair.
        h=__import__('hashlib').sha256(np.ascontiguousarray(image).tobytes());h.update(a.tobytes())
        return dict(empty=not bool(mask.any()),image_geometry_sha256=h.hexdigest())

def verify_data(root,partitions=('train','val')):
    root=Path(root);hashes,split,quality=metadata(root);checked={};info={}
    if not set(partitions)<=set(['train','val','test']):raise ValueError('Unknown partition.')
    ids=sum((split[p] for p in partitions),[])
    for i,cid in enumerate(ids,1):
        info[cid]=verify_case(root/'cases'/f'{cid}.npz',quality[cid]);checked[cid]=quality[cid]['cache_sha256']
        if i%25==0 or i==len(ids):print(f'Verified {i}/{len(ids)} selected input records',flush=True)
    if 'train' in partitions:
        if info[DUPLICATES[0]]['image_geometry_sha256']!=info[DUPLICATES[1]]['image_geometry_sha256']:raise ValueError('The known duplicate MRI pair no longer matches; investigate changed preprocessing.')
        empties={cid for cid in split['train'] if info[cid]['empty']}
        if empties!={'sub-strokecase0150','sub-strokecase0170'}:raise ValueError('Unexpected empty training annotations; do not silently change the policy.')
    if 'val' in partitions and {cid for cid in split['val'] if info[cid]['empty']}!={'sub-strokecase0151'}:raise ValueError('Unexpected empty validation annotations.')
    record=dict(metadata_hashes=hashes,partitions=list(partitions),ids=ids,cache_hashes=checked,test_arrays_opened='test' in partitions)
    record['fingerprint']=digest(record);return record

def check_record(root,record):
    r=read_json(record) if isinstance(record,(str,Path)) else record
    rest={k:v for k,v in r.items() if k!='fingerprint'}
    if digest(rest)!=r['fingerprint'] or metadata(root)[0]!=r['metadata_hashes']:raise ValueError('Changed verification manifest or metadata. Rerun the launcher.')
    return r

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();write_json(a.out,verify_data(a.data))
