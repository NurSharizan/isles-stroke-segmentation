"""Read the exact uploaded L DWI+ADC best checkpoints, from an extracted folder or ZIP directory."""
from pathlib import Path
from zipfile import ZipFile
import hashlib
import shutil
from common import ROOT,read_json,write_json,sha,torch_load

MODELS=['L_DWI_ADC']

def _extracted_root(source):
    candidates=[source,source/'full45k_keep_duplicates']
    candidates += [p for p in source.glob('*/*') if p.is_dir()] if source.is_dir() else []
    found=[]
    for p in candidates:
        if (p/'runs/L_DWI_ADC/best.pt').is_file() and p not in found: found.append(p)
    if len(found)>1: raise ValueError('Several training folders found. Point --trained directly to the intended full45k_keep_duplicates folder.')
    return found[0] if found else None

def provision(source, out):
    source,out=Path(source),Path(out);target=out/'inputs'
    needed=[f'runs/{m}/{n}' for m in MODELS for n in ['best.pt','config.json','completed.json']]
    root=_extracted_root(source)
    if root:
        for name in needed:
            src=root/name;dest=target/name
            if not src.is_file(): raise FileNotFoundError(src)
            dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists():
                if sha(dest)!=sha(src): raise ValueError('Different checkpoint input at '+str(dest))
            else: shutil.copyfile(src,dest)
    else:
        zips=sorted(source.glob('*.zip')) if source.is_dir() else ([source] if source.suffix.lower()=='.zip' else [])
        found={}
        for archive in zips:
            with ZipFile(archive) as z:
                for info in z.infolist():
                    if info.is_dir() or '/smoke/' in '/'+info.filename: continue
                    matches=[n for n in needed if info.filename==n or info.filename.endswith('/'+n)]
                    for name in matches:
                        dest=target/name;dest.parent.mkdir(parents=True,exist_ok=True)
                        temp=Path(str(dest)+'.extracting');h=hashlib.sha256()
                        with z.open(info) as src,temp.open('wb') as dst:
                            for block in iter(lambda:src.read(4*1024*1024),b''):h.update(block);dst.write(block)
                        checksum=h.hexdigest()
                        if name in found and found[name]!=checksum:
                            temp.unlink();raise ValueError('Conflicting copies of '+name+' in ZIPs.')
                        found[name]=checksum
                        if dest.exists():
                            if sha(dest)!=checksum: temp.unlink();raise ValueError('Changed copied checkpoint: '+name)
                            temp.unlink()
                        else: temp.replace(dest)
        missing=set(needed)-set(found)
        if missing: raise FileNotFoundError('Could not find '+', '.join(sorted(missing))+'. Use your extracted training folder or the folder holding all eight result ZIPs.')
    return verify_inputs(target)

def verify_inputs(target):
    reference=read_json(ROOT/'checkpoint_reference.json');resolved={};settings=[];metadata=[];sources=[]
    for m in MODELS:
        folder=Path(target)/'runs'/m
        cfg=read_json(folder/'config.json');done=read_json(folder/'completed.json');ref=reference[m]
        checksum=sha(folder/'best.pt')
        if done['smoke'] or done['successful_optimizer_steps']!=45000:
            raise ValueError('Expected the completed full45k model: '+m)
        if checksum!=ref['checkpoint_sha256'] or checksum!=done['best_checkpoint_sha256']:
            raise ValueError('Wrong/changed checkpoint: '+m+'. This release is for the uploaded augmentation-on, keep-duplicates experiment.')
        if cfg['signature']!=ref['training_signature'] or done['signature']!=cfg['signature']:
            raise ValueError('Changed training provenance: '+m)
        for key in ['settings','metadata_hashes','source_hashes']:
            if cfg[key]!=ref[key]:raise ValueError('Unexpected training '+key+': '+m)
        payload=torch_load(folder/'best.pt')
        if payload['variant']!=m or payload['step']!=ref['selected_step'] or payload['signature']!=cfg['signature'] or payload['config']['smoke']:
            raise ValueError('Checkpoint contents disagree with training metadata: '+m)
        del payload
        resolved[m]=dict(checkpoint_sha256=checksum,selected_step=ref['selected_step'],parameters=ref['parameters'],training_signature=cfg['signature'])
        settings.append(cfg['settings']);metadata.append(cfg['metadata_hashes']);sources.append(cfg['source_hashes'])
    if any(x!=settings[0] for x in settings) or any(x!=metadata[0] for x in metadata) or any(x!=sources[0] for x in sources):
        raise ValueError('The input models must share the same data policy and training protocol.')
    return dict(models=resolved,training_settings=settings[0],metadata_hashes=metadata[0])
