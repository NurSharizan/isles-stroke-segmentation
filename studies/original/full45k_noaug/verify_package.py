"""Verify all distributed source files. team.json is deliberately editable author metadata."""
import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parent
manifest=json.loads((root/'MANIFEST_SHA256.json').read_text(encoding='utf-8'));count=0
for name,expected in manifest.items():
    if name=='team.json':continue
    file=root/name
    if not file.is_file():raise SystemExit('MISSING distributed file: '+name)
    h=hashlib.sha256()
    with file.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    if h.hexdigest()!=expected:raise SystemExit('CHANGED distributed file: '+name+'. Extract a clean package or document your intentional source changes before a NEW study.')
    count+=1
print('PASS:',count,'distributed files match. Editable team.json is excluded. This checks source integrity, not GPU completion.')
