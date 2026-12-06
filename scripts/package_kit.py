"""Export only public source, never local datasets, environments or test output."""
import hashlib
import json
from pathlib import Path
import zipfile

root = Path(__file__).resolve().parents[1]
allowed_dirs = {'reference_core', 'docs', 'tests', 'scripts', '.github', 'studies'}
allowed_files = {'README.md', 'LICENSE', 'THIRD_PARTY_NOTICES.md', '.gitignore', '.gitattributes',
                 'requirements.txt', 'device_check.py', 'launcher.py', 'portable.py', 'workbench.py',
                 'study_options.py', 'study.py'}
destination = root.parent / 'ISLES_Workbench_Update.zip'
manifest = {}
with zipfile.ZipFile(destination, 'w', zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(root.rglob('*')):
        rel = path.relative_to(root)
        if not path.is_file() or '__pycache__' in rel.parts or path.suffix == '.pyc':
            continue
        if not (rel.parts[0] in allowed_dirs or rel.as_posix() in allowed_files):
            continue
        data = path.read_bytes()
        name = 'isles-stroke-segmentation/' + rel.as_posix()
        archive.writestr(name, data)
        manifest[rel.as_posix()] = {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
    archive.writestr('isles-stroke-segmentation/MANIFEST_SHA256.json', json.dumps(manifest, indent=2))
print(destination)
print('Files:', len(manifest), 'Bytes:', destination.stat().st_size)
