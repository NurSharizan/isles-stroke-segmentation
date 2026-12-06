"""Delivery integrity,including both exact trained checkpoints; editable paths excluded."""
from pathlib import Path
import json,hashlib
ROOT=Path(__file__).resolve().parent
def sha(path):
    h=hashlib.sha256()
    with path.open('rb')as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()
if __name__=='__main__':
    manifest=json.loads((ROOT/'MANIFEST_SHA256.json').read_text())
    bad=[name for name,h in manifest.items()if not(ROOT/name).is_file()or sha(ROOT/name)!=h]
    if bad:raise SystemExit('Changed/missing delivered files: '+', '.join(bad))
    print(f'PASS: {len(manifest)} file checksums match,including both trained checkpoints.')
