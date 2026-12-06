"""Frozen study design and read-only prepared-data checks."""
import csv
import hashlib
import itertools
import json
import platform
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
COMMIT = '803f7efed9b728ac93ae4e0d8a2602501135241f'
DUPLICATES = ['sub-strokecase0090', 'sub-strokecase0169']
EMPTY_TRAIN = ['sub-strokecase0150', 'sub-strokecase0170']
EMPTY_VAL = 'sub-strokecase0151'
METRICS = ['dice', 'lesion_f1', 'avd_ml', 'ald', 'hd95_mm',
           'hd95_penalized_mm', 'small_lesion_recall', 'voxel_precision', 'voxel_recall', 'iou']
LOWER_BETTER = {'avd_ml', 'ald', 'hd95_mm', 'hd95_penalized_mm'}

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def clean_json(x):
    if isinstance(x, dict): return {str(k): clean_json(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)): return [clean_json(v) for v in x]
    if isinstance(x, np.generic): return clean_json(x.item())
    if isinstance(x, float) and not np.isfinite(x): return None
    return x

def write_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(clean_json(obj), indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)

def write_csv(path, rows):
    if not rows: return
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    tmp.replace(path)

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()

def code_hashes():
    paths = list(ROOT.glob('*.py')) + list((ROOT/'third_party/efficientmednext').rglob('*.py'))
    paths += [ROOT/name for name in ['augmentation_config.json','reference_split.json','reference_weights.json']]
    return {str(p.relative_to(ROOT)).replace('\\', '/'): sha(p) for p in sorted(paths)}

def conditions():
    # C01/C02 keep all, C03/C04 exclude duplicates, C05/C06 exclude empty,
    # C07/C08 exclude both. Every pair is augmentation off/on.
    rows = []
    for d, e in [(False, False), (True, False), (False, True), (True, True)]:
        for aug in [False, True]:
            rows.append(dict(condition=f'C{len(rows)+1:02}', remove_duplicates=d,
                remove_empty=e, augmentation=aug,
                exclude=(DUPLICATES if d else []) + (EMPTY_TRAIN if e else []),
                n_train=175-2*int(d)-2*int(e)))
    return rows

def metadata(root):
    root = Path(root)
    split = read_json(root/'split.json'); expected = read_json(ROOT/'reference_split.json')
    if split != expected: raise ValueError('The split differs from the supplied frozen project split.')
    flat = sum((split[k] for k in ['train', 'val', 'test']), [])
    if len(set(flat)) != 250 or [len(split[k]) for k in ['train', 'val', 'test']] != [175,25,50]:
        raise ValueError('Invalid patient-level split.')
    weights = read_json(root/'training_sampling_weights.json')
    if weights != read_json(ROOT/'reference_weights.json'): raise ValueError('Training weights changed.')
    names = ['split.json','training_sampling_weights.json','quality_summary.csv','summary.json','COMPLETE.json']
    result = {name: sha(root/name) for name in names}
    if result['quality_summary.csv']!='97bd8bb7bd147ff64ec0075a785cce4315bd982755fc09ee8ef8ac5ef18dd4aa':
        raise ValueError('Quality manifest differs from the frozen original prepared export.')
    complete = read_json(root/'COMPLETE.json')
    for name, key in [('split.json','split_sha256'),('quality_summary.csv','quality_summary_sha256'),('summary.json','summary_sha256')]:
        if result[name] != complete[key]: raise ValueError(f'Prepared-export checksum mismatch: {name}')
    return result

def verify_data(root):
    """Hash every train/val cache; load arrays only in train/val. Never open test arrays."""
    root=Path(root); result=metadata(root); split=read_json(root/'split.json')
    with (root/'quality_summary.csv').open(encoding='utf-8-sig', newline='') as f:
        rows={r['id']:r for r in csv.DictReader(f)}
    if set(rows)!=set(split['train']+split['val']+split['test']):raise ValueError('Quality table patient coverage changed.')
    hashes={}; empty=[]
    for i,cid in enumerate(split['train']+split['val'],1):
        p=root/'cases'/f'{cid}.npz'; actual=sha(p)
        if actual != rows[cid]['cache_sha256']: raise ValueError(f'Cache changed: {cid}')
        with np.load(p, allow_pickle=False) as z:
            image=z['image']; mask=z['mask']; affine=z['affine']; native=z['original_mask']; na=z['original_mask_affine']
            if image.shape != (2,)+mask.shape or mask.ndim != 3: raise ValueError(f'Bad shape: {cid}')
            if not np.isfinite(image).all() or not np.isin(mask,[0,1]).all(): raise ValueError(f'Invalid array: {cid}')
            if not np.isin(native,[0,1]).all(): raise ValueError(f'Nonbinary native mask: {cid}')
            if affine.shape!=(4,4) or na.shape!=(4,4) or not np.isfinite(affine).all() or not np.isfinite(na).all():
                raise ValueError(f'Bad affine: {cid}')
            if not np.allclose(affine[:3,:3].T@affine[:3,:3], np.eye(3), atol=1e-3, rtol=0):
                raise ValueError(f'Prepared grid must be orthonormal 1 mm: {cid}')
            if int(mask.sum()) != int(rows[cid]['resampled_lesion_voxels']): raise ValueError(f'Mask count changed: {cid}')
            if int(native.sum()) != int(rows[cid]['native_lesion_voxels']): raise ValueError(f'Native mask count changed: {cid}')
            if not mask.any(): empty.append(cid)
        hashes[cid]=actual
        if i%25==0: print(f'Verified {i}/200 training/validation cases', flush=True)
    if set(empty) != set(EMPTY_TRAIN+[EMPTY_VAL]): raise ValueError('Unexpected empty masks.')
    result.update(cache_hashes=hashes, evaluation_partition='val', test_arrays_opened=False)
    result['fingerprint']=digest(result)
    return result

def validate_manifest(root, manifest):
    record=read_json(manifest); expected=record.copy(); fingerprint=expected.pop('fingerprint')
    if digest(expected)!=fingerprint or metadata(root)!={k:record[k] for k in metadata(root)}:
        raise ValueError('Verification manifest or data metadata changed. Relaunch the study.')
    return fingerprint

def finite_mean(values):
    a=np.asarray(values, dtype=float); a=a[np.isfinite(a)]
    return float(a.mean()) if len(a) else float('nan')

def aggregate(rows):
    out={'n_cases':len(rows)}
    for key in METRICS:
        values=np.array([r[key] for r in rows],float); finite=values[np.isfinite(values)]
        out[key]=finite_mean(values)
        out[key+'_n_defined']=len(finite)
        out[key+'_median']=float(np.median(finite)) if len(finite) else float('nan')
    nonempty=[r['dice'] for r in rows if not r['empty_target']]
    out['dice_nonempty']=finite_mean(nonempty)
    out['both_empty_cases']=sum(r['hd95_status']=='both_empty' for r in rows)
    out['one_empty_cases']=sum(r['hd95_status']=='one_empty' for r in rows)
    out['missed_entire_positive_cases']=sum(not r['empty_target'] and r['predicted_voxels']==0 for r in rows)
    for key in ['inference_seconds','gpu_peak_allocated_gib','gpu_peak_reserved_gib']:
        out[key]=finite_mean([r.get(key,float('nan')) for r in rows])
    return out
