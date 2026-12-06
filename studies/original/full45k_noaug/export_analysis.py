"""Small real-output analysis ZIP; checkpoints and prediction volumes stay on disk."""
import argparse
from pathlib import Path
import zipfile
from common import VARIANTS


def export(out):
    out=Path(out).resolve();items=[]
    for name in ['verification','training_summary','preflight_profiles','evaluations']:
        items.extend(p for p in (out/name).rglob('*') if p.is_file() and p.suffix.lower() not in ['.gz','.pt','.tmp'])
    for variant in VARIANTS:
        items.extend(p for p in (out/'runs'/variant).glob('*') if p.is_file() and p.suffix in ['.json','.csv','.txt'])
    items.extend(p for p in out.glob('*.json') if p.is_file())
    destination=out/'analysis_results.zip';temp=destination.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(set(items)):z.write(p,p.relative_to(out))
    with zipfile.ZipFile(temp) as z:
        if z.testzip():raise ValueError('ZIP integrity failed.')
    temp.replace(destination);print('Share:',destination);return destination

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);export(p.parse_args().out)
