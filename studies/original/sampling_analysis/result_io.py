"""Read extracted result folders or dedicated ZIP directories without executing them."""
from pathlib import Path, PurePosixPath
import hashlib, json, zipfile, shutil

ROOT = Path(__file__).resolve().parent

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def write(path, obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    def clean(v):
        import numpy as np
        if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
        if isinstance(v,(tuple,list)):return [clean(x) for x in v]
        if isinstance(v,np.generic):return clean(v.item())
        if isinstance(v,float) and not np.isfinite(v):return None
        return v
    temp=Path(str(path)+'.tmp');temp.write_text(json.dumps(clean(obj),indent=2,allow_nan=False)+'\n');temp.replace(path)

def external_output(out, sources=()):
    out=Path(out).resolve()
    for src in [ROOT,*[Path(s).resolve() for s in sources if s]]:
        if out==src or src in out.parents or out in src.parents:
            raise ValueError('Output must be outside code and input folders: '+str(out))
    return out

def materialize(source, cache):
    """Only results, profiles, config and training tables. No checkpoint/model loading here."""
    source=Path(source).resolve();cache=Path(cache)
    if source.is_dir():
        if (source/'evaluations').is_dir() or (source/'runs').is_dir():return source
        archives=sorted(source.glob('*.zip'))
        candidates=[] if archives else [p for p in source.glob('*') if p.is_dir() and ((p/'evaluations').is_dir() or (p/'runs').is_dir())]
        if len(candidates)==1:return candidates[0]
        if len(candidates)>1:raise ValueError('Several result roots; give the exact experiment folder.')
        archives=sorted(source.glob('*.zip'))
    else:archives=[source] if source.suffix.lower()=='.zip' else []
    if not archives:raise FileNotFoundError('No extracted results or ZIP files: '+str(source))
    cache.mkdir(parents=True,exist_ok=True);seen={}
    for archive in archives:
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                parts=PurePosixPath(info.filename).parts
                if info.is_dir() or '..' in parts or any('\\'in x or ':'in x for x in parts) or PurePosixPath(info.filename).is_absolute():continue
                if any(p in ['smoke','source_snapshot','__pycache__'] for p in parts):continue
                starts=[i for i,p in enumerate(parts) if p in ['evaluations','runs','profiles','preflight_profiles']]
                if not starts:continue
                rel=Path(*parts[min(starts):])
                if not str(rel).endswith(('.csv','.json','.nii.gz','.png','.txt')):continue
                target=cache/rel;target.parent.mkdir(parents=True,exist_ok=True)
                temp=Path(str(target)+'.copying')
                with z.open(info) as a,temp.open('wb') as b:shutil.copyfileobj(a,b)
                checksum=sha(temp)
                if rel.as_posix() in seen and seen[rel.as_posix()]!=checksum:
                    temp.unlink();raise ValueError('Conflicting archive entries: '+str(rel))
                if target.exists() and sha(target)!=checksum:
                    temp.unlink();raise ValueError('Changed cached result: '+str(target))
                temp.replace(target);seen[rel.as_posix()]=checksum
    if not seen:raise ValueError('No recognized result files in '+str(source))
    return cache

def verify_evaluation(folder):
    """Verify available receipt-listed tables/predictions; absent archive-only files listed."""
    folder=Path(folder);checked=0;unavailable=[]
    for receipt in [folder/'COMPLETE.json',*sorted((folder/'case_records').glob('*.json'))]:
        if not receipt.is_file():continue
        for rel,expected in read(receipt).get('files',read(receipt).get('artifact_hashes',{})).items():
            path=folder/rel
            if not path.exists():unavailable.append(str(path));continue
            if sha(path)!=expected:raise ValueError('Artifact checksum mismatch: '+str(path))
            checked+=1
    return dict(checked_hashes=checked,receipt_files_unavailable=unavailable)

def frame(path, ids):
    import pandas as pd
    df=pd.read_csv(path)
    if 'case_id' not in df or not df.case_id.is_unique or set(df.case_id)!=set(ids):
        raise ValueError('Wrong or duplicate patient coverage: '+str(path))
    return df.set_index('case_id').loc[ids]
