"""Check delivery integrity without importing GPU libraries."""
from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if __name__=='__main__':
    manifest=json.loads((root/'MANIFEST_SHA256.json').read_text())
    bad=[name for name,h in manifest.items()if not(root/name).is_file()or sha(root/name)!=h]
    if bad:raise SystemExit('Changed/missing files: '+', '.join(bad))
    print(f'PASS: {len(manifest)} delivered file checksums match.')
