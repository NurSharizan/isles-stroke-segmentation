"""Collect delivered study sources without weights, outputs or machine paths.

Run explicitly with the directory containing the original delivered packages.
Never modifies the originals. The catalogue records exclusions and byte hashes.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

PACKAGES = {
    'controlled_pilots': 'Project1_Controlled_Pilots',
    'augmentation_study': 'Project1_Augmentation_GPU',
    'initial_l': 'Masters/Deep Learning/EfficientMedNeXt_Local_GPU',
    'remaining_three': 'Masters/Deep Learning/EfficientMedNeXt_Local_GPU/stroke/Stroke_Remaining_Models_Local',
    'full45k_noaug': 'ISLES_NoAug_NoDup_45k_16GB_GPU',
    'c04_augmentation': 'ISLES_C04_Aug_NoDup_L_45k_BF16',
    'finetune_original': 'ISLES_Finetune_4Conditions_GPU',
    'finetune_noaug': 'ISLES_NoAug_NoDup_Finetune_GPU',
    'finetune_new': 'ISLES_New_NoAug_NoDup_AD_Finetune_GPU',
    'tta_ensemble': 'ISLES_New_NoAug_NoDup_TTA_Ensemble_GPU',
    'threshold_crosspolicy': 'ISLES_TTA_Threshold_CrossPolicy_BF16',
    'sampling_analysis': 'ISLES_Final_Analysis_Sampling_Study_BF16',
}

def collect(desktop, destination, extra_roots=()):
    catalogue = {}
    for label, folder in PACKAGES.items():
        package=next((base/folder for base in [desktop,*extra_roots] if (base/folder).is_dir()),desktop/folder)
        if (package/'file_checksums.json').is_file():
            candidates=[package/'file_checksums.json']
        else:
            candidates = sorted(package.rglob('MANIFEST_SHA256.json'), key=lambda p: len(p.parts))
        if not candidates:
            catalogue[label] = {'status': 'source not available'}
            continue
        root = candidates[0].parent
        manifest = json.loads(candidates[0].read_text(encoding='utf-8-sig'))
        files = {}; omitted = []; changed = []
        for name in manifest:
            rel = Path(name)
            if rel.is_absolute() or '..' in rel.parts: raise ValueError('Unsafe manifest path')
            source = root / rel
            if ((rel.suffix.lower() not in {'.py','.json','.md','.txt','.yml','.yaml','.cmd','.sh'} and not rel.name.startswith(('LICENSE','NOTICE')))
                or rel.name in {'paths.json','team.json','TEST_STATUS.json'}
                or 'verification' in rel.parts or 'results' in rel.parts):
                omitted.append(name); continue
            if not source.is_file(): omitted.append(name); continue
            data = source.read_bytes()
            # Delivered templates may contain personal machine paths; do not publish these.
            if b'C:\\Users\\' in data or b'C:/Users/' in data or b'/Users/' in data:
                omitted.append(name); continue
            target = destination / label / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            digest = hashlib.sha256(data).hexdigest()
            files[name] = digest
            expected = manifest[name]
            if isinstance(expected, dict): expected = expected.get('sha256')
            if digest != expected: changed.append(name)
        catalogue[label] = dict(source_package=Path(folder).name, status='source archive; original CUDA assumptions retained',
                                files=files, omitted=omitted, differs_from_delivered_manifest=changed)
    destination.mkdir(parents=True, exist_ok=True)
    (destination/'CATALOG.json').write_text(json.dumps(catalogue,indent=2)+'\n',encoding='utf-8')
    return catalogue

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('packages',type=Path)
    p.add_argument('--zip',action='append',default=[],type=Path)
    a=p.parse_args()
    with tempfile.TemporaryDirectory() as temporary:
        temporary=Path(temporary)
        for archive in a.zip:
            with zipfile.ZipFile(archive) as z:
                for info in z.infolist():
                    rel=Path(info.filename)
                    if rel.is_absolute() or '..' in rel.parts:raise ValueError('Unsafe ZIP entry')
                    if info.is_dir() or rel.suffix.lower() in {'.pt','.pth','.npz','.gz','.png','.pdf','.zip'}:continue
                    target=(temporary/rel).resolve()
                    if temporary.resolve() not in target.parents:raise ValueError('Unsafe ZIP entry')
                    target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(info))
        result=collect(a.packages,Path(__file__).resolve().parents[1]/'studies'/'original',[temporary])
    for name,record in result.items(): print(name,len(record.get('files',{})),'source files')
