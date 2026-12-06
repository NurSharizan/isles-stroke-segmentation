"""Optional raw ISLES audit and complete cache export. Existing preprocessed_all can be used directly."""
import argparse
import csv
import shutil
from pathlib import Path
import numpy as np
from common import ROOT,read_json,write_json,write_csv,sha
from raw_audit import audit_dataset,preprocess,plot_views,load_volume,volume_info

POLICY=dict(duplicate_records='Archive all original inputs/masks unchanged. This experiment excludes 0090/0169 from the training sampler, leaving 173 active training records; original 175/25/50 metadata and old archival weights remain untouched.',
    empty_masks='Retain original supplied masks, including 0150/0170 in training and 0151 in validation; no inferred medical absence of stroke.',
    qform_sform='Use the supplied coded sform when present (nibabel best-affine precedence), else qform. Apply it consistently to each original image and retain original headers/affines. Small qform/sform disagreements are recorded, not erased.',
    raw_data_changed=False)

def prepare(raw,out,centers=None):
    raw=Path(raw).resolve();out=Path(out).resolve()
    if out==raw or raw in out.parents:raise ValueError('Output must be outside raw data.')
    if out.exists():raise FileExistsError('Choose a new output folder; original raw/cache files are never overwritten.')
    out.mkdir(parents=True);audit=out/'audit';summary=audit_dataset(raw,audit,centers)
    records=read_json(audit/'manifest.json');split=read_json(ROOT/'reference_split.json');expected=set(split['train']+split['val']+split['test'])
    if len(records)!=250 or {r['id'] for r in records}!=expected or summary['complete_triplets']!=250:raise ValueError('Need all 250 complete original cases.')
    # Only the documented original exceptions are automatically carried forward.
    with (audit/'issues.csv').open(encoding='utf-8-sig',newline='') as f:issues=list(csv.DictReader(f))
    for issue in issues:
        cid=issue['id'];message=issue['message'];kind=issue['kind']
        known_dup=issue['severity']=='ERROR' and {s.strip() for s in cid.split(',')}=={'sub-strokecase0090','sub-strokecase0169'} and kind in ['dwi','adc'] and message.startswith('Exactly identical image')
        known_header=issue['severity']=='REVIEW' and cid in ['sub-strokecase0149','sub-strokecase0228'] and message.startswith('qform and sform disagree')
        known_empty=issue['severity']=='REVIEW' and cid in ['sub-strokecase0150','sub-strokecase0151','sub-strokecase0170'] and message.startswith('Empty lesion mask')
        if issue['severity'] in ['ERROR','REVIEW'] and not (known_dup or known_header or known_empty):
            raise ValueError('Unexpected unresolved raw-data issue. Inspect '+str(audit/'issues.csv'))
    # A disagreement >0.5 mm anywhere at volume corners is outside this reviewed policy.
    import nibabel as nib
    import itertools
    for record in records:
        for kind,path in record['images'].items():
            original=load_volume(path)[2];q,qcode=original.header.get_qform(coded=True);s,scode=original.header.get_sform(coded=True)
            if qcode and scode:
                corners=np.array(list(itertools.product(*[(0,n-1) for n in original.shape[:3]])))
                displacement=np.linalg.norm(nib.affines.apply_affine(q,corners)-nib.affines.apply_affine(s,corners),axis=1).max()
                if displacement>.5:raise ValueError(f'Unexpected >0.5 mm header disagreement: {record["id"]} {kind}; obtain spatial review.')
    cases=out/'cases';cases.mkdir();(out/'inspection').mkdir();rows=[]
    for number,record in enumerate(records,1):
        image,mask,affine,native,na,meta=preprocess(record);cid=record['id']
        dest=cases/f'{cid}.npz';np.savez_compressed(dest,image=image.astype(np.float32),mask=mask,affine=affine,
            original_mask=native,original_mask_affine=na)
        write_json(cases/f'{cid}.json',dict(meta,source_files=record['images'],source_metadata=record['metadata'],cache_sha256=sha(dest),policy=POLICY))
        rows.append(dict(id=cid,cache_sha256=sha(dest),resampled_lesion_voxels=int(mask.sum()),native_lesion_voxels=int(native.sum())))
        if cid in split['train'][:3]+['sub-strokecase0090','sub-strokecase0169','sub-strokecase0149','sub-strokecase0228','sub-strokecase0150','sub-strokecase0170']:
            plot_views(image,mask,affine,cid+': prepared 1 mm images and supplied annotation',out/'inspection'/f'{cid}.png')
        print(f'Prepared {number}/250 {cid}',flush=True)
    shutil.copyfile(ROOT/'reference_split.json',out/'split.json');shutil.copyfile(ROOT/'reference_weights.json',out/'training_sampling_weights.json')
    write_csv(out/'quality_summary.csv',rows);write_json(out/'summary.json',dict(case_records=250,partitions={k:len(split[k]) for k in ['train','val','test']},policy=POLICY,
        preprocessing='Original DWI directions/origin, 1 mm; image linear / mask nearest; independent nonzero z-score',
        source_audit_summary=summary,split_fixed=True,raw_data_changed=False))
    write_json(out/'COMPLETE.json',dict(data_export_version='full45-prepared-v1',split_sha256=sha(out/'split.json'),quality_summary_sha256=sha(out/'quality_summary.csv'),summary_sha256=sha(out/'summary.json')))
    print('Prepared export:',out,'Inspect the training-only inspection folder before full training.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--centers',type=Path)
    a=p.parse_args();prepare(a.raw,a.out,a.centers)
