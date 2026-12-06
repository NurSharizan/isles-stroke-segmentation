"""Verify release file checksums without importing PyTorch."""
from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parent
if __name__=='__main__':
    manifest=json.loads((root/'MANIFEST_SHA256.json').read_text())
    for name,expected in manifest.items():
        path=root/name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise SystemExit('Missing/changed release file: '+name)
    print('Package checksums verified:',len(manifest),'files.')
