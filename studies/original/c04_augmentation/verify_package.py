from pathlib import Path
import json,hashlib
root=Path(__file__).resolve().parent
manifest=json.loads((root/'MANIFEST_SHA256.json').read_text())
bad=[n for n,h in manifest.items() if not(root/n).is_file() or hashlib.sha256((root/n).read_bytes()).hexdigest()!=h]
if bad:raise SystemExit('Changed/missing delivered files: '+str(bad))
print('PASS:',len(manifest),'delivered file hashes,including exact control weights.')
