"""Create the final hand-in ZIP only after every machine-checkable requirement passes."""
import argparse
from pathlib import Path
import shutil
import zipfile
from common import ROOT,VARIANTS,sha,write_json
from audit_submission import audit

def package(out):
    out=Path(out).resolve();audit(out,strict=True);files=[]
    for parent in ['source_snapshot','evaluations','training_summary','submission_materials','verification']:
        files.extend(p for p in (out/parent).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    for variant in VARIANTS:
        folder=out/'runs'/variant
        files.extend(p for p in folder.iterdir() if p.is_file() and p.name not in ['last.pt','RUNNING.lock'] and p.suffix!='.tmp')
    files.extend(out/name for name in ['FROZEN_TEST_PROTOCOL.json','GPU_PREFLIGHT.json','SUBMISSION_AUDIT.json','ACTIVE_DATA_POLICY.json','effective_split.json'])
    # Author names are editable document metadata, not a change to model training.
    shutil.copyfile(ROOT/'team.json',out/'source_snapshot/team.json')
    destination=out.parent/(out.name+'_SUBMISSION.zip');manifest={p.relative_to(out).as_posix():sha(p) for p in sorted(set(files))}
    with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in sorted(set(files)):z.write(p,p.relative_to(out).as_posix())
        import json
        z.writestr('SUBMISSION_SHA256.json',json.dumps(manifest,indent=2))
    with zipfile.ZipFile(destination) as z:
        if z.testzip():raise RuntimeError('Submission ZIP integrity failed.')
    print('READY PACKAGE:',destination);return destination

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);package(p.parse_args().out)
