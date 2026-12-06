"""Shared configuration, atomic files, provenance and summary conventions."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
VARIANTS=['L_DWI_ADC','M_DWI_ADC','L_DWI','SegResNet_DWI_ADC']
METRICS=['dice','lesion_f1','avd_ml','ald','hd95_mm','hd95_penalized_mm','small_lesion_recall','voxel_precision','voxel_recall','iou']
LOWER_BETTER={'avd_ml','ald','hd95_mm','hd95_penalized_mm'}
DUPLICATES=['sub-strokecase0090','sub-strokecase0169']

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()

def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def clean_json(x):
    if isinstance(x,dict):return {str(k):clean_json(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean_json(v) for v in x]
    if isinstance(x,np.generic):return clean_json(x.item())
    if isinstance(x,float) and not np.isfinite(x):return None
    return x

def write_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(clean_json(obj),indent=2,allow_nan=False)+'\n',encoding='utf-8');temp.replace(path)

def digest(obj):return hashlib.sha256(json.dumps(clean_json(obj),sort_keys=True).encode()).hexdigest()

def write_csv(path,rows):
    if not rows:return
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+'.tmp')
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with temp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
    temp.replace(path)

def append_csv(path,row):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    exists=path.exists() and path.stat().st_size>0
    if exists:
        with path.open(newline='',encoding='utf-8') as f:fields=next(csv.reader(f))
        if set(fields)!=set(row):
            raise ValueError('CSV schema changed; refuse a mislabeled row: '+str(path))
    else:fields=list(row)
    with path.open('a',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fields)
        if not exists:w.writeheader()
        w.writerow(row);f.flush()

def code_hashes():
    paths=list(ROOT.glob('*.py'))+list((ROOT/'third_party').rglob('*.py'))+list((ROOT/'configs').glob('*.json'))
    paths += [ROOT/n for n in ['augmentation_config.json','reference_split.json','reference_weights.json','architecture_reference.json','requirements.txt','colab_requirements.txt','environment.yml']]
    paths+=list((ROOT/'tests').glob('*.py'))
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(set(paths))}

def settings(precision=None):
    if precision not in [None,'bf16']:raise ValueError('This package fixes BF16; no precision switching.')
    c=read_json(ROOT/'configs/common.json')
    if precision:c['precision']=precision
    if c['optimizer_steps']!=45000 or c['effective_batch_size']!=2 or c['microbatch_size']!=1:raise ValueError('Full-budget protocol changed.')
    if c['precision'] not in ['bf16','fp16']:raise ValueError('Project training requires mixed precision; no hidden FP32 fallback.')
    if c['data_policy']['keep_duplicates'] is not False or c['data_policy']['keep_empty_masks'] is not True:raise ValueError('This experiment excludes both duplicates and retains the supplied empty masks.')
    if c['learning_rate_schedule']!='constant' or c['optimizer']['name']!='AdamW':raise ValueError('Only the declared constant-LR AdamW protocol is implemented.')
    if c['loss']['foreground_class']!=1 or c['loss']['batch_reduction']!='mean of per-sample foreground Dice':raise ValueError('Unsupported loss convention.')
    if c['spatial']['spacing_mm']!=[1,1,1] or c['spatial']['patch_size']!=[96,96,96] or c['sampling']['excluded_ids']!=DUPLICATES:raise ValueError('This experiment uses 173 training records and excludes exactly 0090/0169 on 1-mm 96-cubed patches.')
    if c['sampling']['augmentation_enabled'] is not False:raise ValueError('Augmentation must be disabled for this experiment.')
    if c['evaluation']['window']!=[96,96,96] or c['evaluation']['threshold']!='foreground minus background logit > 0' or c['evaluation']['test_time_augmentation'] or c['evaluation']['remove_components']:raise ValueError('Unsupported evaluation geometry/threshold/postprocessing change.')
    if c['evaluation']['primary_grid']!='native' or c['evaluation']['secondary_grid']!='prepared':raise ValueError('This final protocol predeclares native as primary and prepared as supplementary.')
    if c['evaluation']['small_case_total_volume_ml']!=[0,1] or c['evaluation']['medium_case_total_volume_ml']!=[1,10] or c['evaluation']['large_case_total_volume_ml_gt']!=10 or c['evaluation']['small_component_volume_ml_le']!=1:raise ValueError('Cohort thresholds must match the implemented declared analysis.')
    if c['data_policy']['duplicate_sampling_weight_each'] is not None or c['data_policy']['n_train']!=173 or c['data_policy']['n_val']!=25 or c['data_policy']['n_test']!=50:raise ValueError('Expected active 173/25/50 with no duplicate sampling.')
    if c['data_policy']['excluded_training_ids']!=DUPLICATES or c['data_policy']['original_n_train']!=175:raise ValueError('Original split provenance must be preserved.')
    c['augmentation']=read_json(ROOT/'augmentation_config.json')
    for k in ['flip_probability','rotation_probability','spatial_scale_probability','intensity_probability','noise_probability','noise_std']:
        if c['augmentation'][k]!=0:raise ValueError('No-augmentation setting changed: '+k)
    if c['augmentation']['rotation_degrees_per_axis']!=[0.,0.] or c['augmentation']['spatial_scale_range']!=[1.,1.] or c['augmentation']['intensity_multiplier_range']!=[1.,1.] or c['augmentation']['intensity_offset_range']!=[0.,0.]:raise ValueError('Nonidentity augmentation ranges are forbidden.')
    return c

def finite_mean(values):
    a=np.asarray(values,float);a=a[np.isfinite(a)];return float(a.mean()) if len(a) else float('nan')

def aggregate(rows):
    out={'n_cases':len(rows)}
    for key in METRICS:
        a=np.array([r[key] for r in rows],float);v=a[np.isfinite(a)]
        out[key]=finite_mean(v);out[key+'_n_defined']=len(v);out[key+'_median']=float(np.median(v)) if len(v) else float('nan')
    out['dice_nonempty']=finite_mean([r['dice'] for r in rows if not r['empty_target']])
    out['both_empty_cases']=sum(r['hd95_status']=='both_empty' for r in rows)
    out['one_empty_cases']=sum(r['hd95_status']=='one_empty' for r in rows)
    out['missed_entire_positive_cases']=sum(not r['empty_target'] and r['predicted_voxels']==0 for r in rows)
    for key in ['inference_seconds','gpu_peak_allocated_gib','gpu_peak_reserved_gib']:
        out[key]=finite_mean([r.get(key,float('nan')) for r in rows])
    return out

def torch_load(path):
    import torch
    # New checkpoints contain only tensors and basic Python containers.
    return torch.load(path,map_location='cpu',weights_only=True)

def save_checkpoint(path,obj):
    import torch
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=Path(str(path)+'.tmp')
    torch.save(obj,temp);temp.replace(path)

def artifact_hashes(folder):
    return {p.relative_to(folder).as_posix():sha(p) for p in sorted(Path(folder).rglob('*')) if p.is_file() and p.name not in ['COMPLETE.json','STARTED.json']}

def verify_artifacts(folder,hashes):
    for name,expected in hashes.items():
        if not (Path(folder)/name).is_file() or sha(Path(folder)/name)!=expected:raise ValueError('Missing/changed completed result: '+str(Path(folder)/name))
