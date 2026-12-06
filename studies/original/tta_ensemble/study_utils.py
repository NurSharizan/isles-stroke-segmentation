"""Atomic resumable inference-study files. No training or raw-data edits."""
from pathlib import Path
import json
import numpy as np
from common import ROOT, sha, read_json, write_json, digest

COMPONENTS = {
    'L_ADC': ('L_DWI_ADC', False),
    'L_ADC_FLIP': ('L_DWI_ADC', True),
    'L_DWI': ('L_DWI', False),
    'SEG': ('SegResNet_DWI_ADC', False),
}
METHODS = {
    'baseline_L_ADC': ['L_ADC'],
    'flip_TTA_L_ADC': ['L_ADC', 'L_ADC_FLIP'],
    'ensemble_L_ADC_L_DWI': ['L_ADC', 'L_DWI'],
    'ensemble_L_ADC_SegResNet': ['L_ADC', 'SEG'],
}
LABELS = {
    'baseline_L_ADC': 'L DWI+ADC baseline',
    'flip_TTA_L_ADC': 'L DWI+ADC + flip TTA',
    'ensemble_L_ADC_L_DWI': 'L DWI+ADC + L DWI',
    'ensemble_L_ADC_SegResNet': 'L DWI+ADC + SegResNet',
}

def source_hashes():
    paths = list(ROOT.glob('*.py')) + list(ROOT.glob('*.json'))
    paths += list((ROOT/'configs').glob('*.json')) + list((ROOT/'third_party').rglob('*.py'))
    paths += list((ROOT/'tests').glob('*.py')) + [ROOT/'requirements.txt']
    paths += list((ROOT/'baseline_reference').rglob('*.csv'))
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(set(paths))
            if p.name != 'MANIFEST_SHA256.json'}

def atomic_array(path, array):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=Path(str(path)+'.tmp')
    with temp.open('wb') as f: np.save(f,array,allow_pickle=False)
    temp.replace(path)

def receipt(root, path, identity, files, **extra):
    root=Path(root)
    obj=dict(identity=identity,signature=digest(identity),
             files={Path(p).relative_to(root).as_posix():sha(p) for p in files},**extra)
    write_json(path,obj)
    return obj

def existing_receipt(root, path, identity):
    path=Path(path)
    if not path.exists(): return None
    obj=read_json(path)
    if obj['signature'] != digest(identity) or obj['identity'] != identity:
        raise ValueError('Different protocol in existing output: '+str(path))
    for name,expected in obj['files'].items():
        p=Path(root)/name
        if not p.is_file() or sha(p)!=expected:
            raise ValueError('Missing/changed saved result: '+str(p)+'. Restore it or use a NEW output folder.')
    return obj

def guard_paths(data, trained, out):
    data,trained,out=map(lambda p:Path(p).resolve(),(data,trained,out))
    for source in [data,trained,ROOT]:
        if out==source or source in out.parents or out in source.parents:
            raise ValueError('Choose a NEW results folder outside the code, prepared data and trained-results folders.')
    if data==ROOT or ROOT in data.parents:
        raise ValueError('Keep prepared data outside this code folder.')
    return data,trained,out

def all_files(root):
    return [p for p in Path(root).rglob('*') if p.is_file() and p.name not in ['COMPLETE.json','STARTED.json']]
