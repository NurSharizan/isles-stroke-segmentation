"""Fixed recipes, immutable receipts, source/model/data identity."""
from pathlib import Path
import numpy as np
from common import ROOT,sha,read_json,write_json,digest

THRESHOLDS=[.40,.45,.50,.55,.60]
RECIPES={
    'N_TTA':dict(components=['N_original','N_flip'],distinct_models=['N']),
    'CrossPolicy_TTA':dict(components=['N_original','N_flip','C_original','C_flip'],distinct_models=['N','C']),
}
COMPONENTS={name:(role,flip)for role in ['N','C']for name,flip in [(role+'_original',False),(role+'_flip',True)]}
METHODS={f'{recipe}_p{int(round(t*100)):03d}':dict(recipe=recipe,threshold=t)for recipe in RECIPES for t in THRESHOLDS}
BASELINE='N_TTA_p050'

def source_hashes():
    paths=list(ROOT.glob('*.py'))+list(ROOT.glob('*.json'))+list((ROOT/'configs').glob('*.json'))+list((ROOT/'third_party').rglob('*.py'))+list((ROOT/'tests').glob('*.py'))+list((ROOT/'baseline_reference').rglob('*.csv'))+[ROOT/'requirements.txt']
    return {p.relative_to(ROOT).as_posix():sha(p)for p in sorted(set(paths))if p.name not in ['paths.json','MANIFEST_SHA256.json','TEST_STATUS.json']}

def receipt(root,path,identity,files,**extra):
    root=Path(root);obj=dict(identity=identity,signature=digest(identity),files={Path(p).relative_to(root).as_posix():sha(p)for p in files},**extra)
    write_json(path,obj);return obj

def existing(root,path,identity):
    path=Path(path)
    if not path.exists():return None
    obj=read_json(path)
    if obj['identity']!=identity or obj['signature']!=digest(identity):raise ValueError('Different identity in saved artifact: '+str(path))
    for name,h in obj['files'].items():
        f=Path(root)/name
        if not f.is_file()or sha(f)!=h:raise ValueError('Missing/changed saved artifact: '+str(f))
    return obj

def atomic_array(path,array):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=Path(str(path)+'.tmp')
    with temp.open('wb')as f:np.save(f,array,allow_pickle=False)
    temp.replace(path)

def guard_paths(data,out):
    data,out=Path(data).resolve(),Path(out).resolve()
    for source in [data,ROOT]:
        if out==source or source in out.parents or out in source.parents:raise ValueError('Use a new output folder OUTSIDE code and prepared data.')
    return data,out
