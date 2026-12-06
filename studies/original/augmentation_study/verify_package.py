"""Check the distributed file checksums; no Python packages or GPU required."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
manifest=json.loads((root/'MANIFEST_SHA256.json').read_text(encoding='utf-8'))
for name,expected in manifest.items():
    p=root/name
    if not p.is_file():raise SystemExit('MISSING: '+name)
    h=hashlib.sha256()
    with p.open('rb') as f:
        for part in iter(lambda:f.read(4*1024*1024),b''):h.update(part)
    if h.hexdigest()!=expected:raise SystemExit('CHANGED: '+name)
print('PASS:',len(manifest),'distributed files match. This does not test GPU execution.')
