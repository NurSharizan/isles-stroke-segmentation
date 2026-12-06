"""Fixed study, atomic receipts, complete provenance, and resumable RNG state."""
from pathlib import Path
import random
import numpy as np
import torch
from common import ROOT, read_json, write_json, sha, digest

ARMS = {
    'S0_control': dict(learning_rate=1e-5, weight_decay=.08, dropout=0., component_first=False, loss='dice_ce', augmentation=False, keep_duplicates=False),
    'S1_components': dict(learning_rate=1e-5, weight_decay=.08, dropout=0., component_first=True, loss='dice_ce', augmentation=False, keep_duplicates=False),
    'S2_tversky': dict(learning_rate=1e-5, weight_decay=.08, dropout=0., component_first=False, loss='tversky_ce', augmentation=False, keep_duplicates=False),
    'S3_combination': dict(learning_rate=1e-5, weight_decay=.08, dropout=0., component_first=True, loss='tversky_ce', augmentation=False, keep_duplicates=False),
}
LABELS={'baseline':'Starting L DWI+ADC', **{k:k.replace('_',' ') for k in ARMS}}
METHODS=['baseline']+list(ARMS)
COMPARISONS=[('S1_components','S0_control','Sampling'),('S2_tversky','S0_control','Loss'),('S3_combination','S2_tversky','Sampling with Tversky'),('S3_combination','S1_components','Loss with component sampling')]


def source_hashes():
    paths = [p for p in ROOT.rglob('*') if p.is_file()
             and '__pycache__' not in p.parts and p.suffix in ['.py', '.json', '.csv', '.txt', '.yml', '.md']
             and p.name not in ['MANIFEST_SHA256.json', 'TEST_STATUS.json']]
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(paths)}


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def rng_state():
    n = np.random.get_state()
    return dict(python=random.getstate(), numpy=[n[0], n[1].tolist(), n[2], n[3], n[4]],
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def set_rng(r):
    random.setstate(r['python']); n = r['numpy']
    np.random.set_state((n[0], np.asarray(n[1], np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(r['torch'])
    if r['cuda']: torch.cuda.set_rng_state_all(r['cuda'])


def receipt(root, path, identity, files, **extra):
    root = Path(root)
    obj = dict(identity=identity, signature=digest(identity),
               files={Path(p).relative_to(root).as_posix(): sha(p) for p in files}, **extra)
    write_json(path, obj)
    return obj


def existing_receipt(root, path, identity):
    path = Path(path)
    if not path.exists(): return None
    obj = read_json(path)
    if obj['signature'] != digest(identity) or obj['identity'] != identity:
        raise ValueError('Different protocol in existing result: ' + str(path))
    for name, expected in obj['files'].items():
        f = Path(root) / name
        if not f.is_file() or sha(f) != expected:
            raise ValueError('Missing or changed saved result: ' + str(f))
    return obj


def guard_paths(data, trained, out):
    data, trained, out = [Path(x).resolve() for x in (data, trained, out)]
    for source in (data, trained, ROOT):
        if out == source or source in out.parents or out in source.parents:
            raise ValueError('Choose results outside code, prepared data and trained-input folders.')
    return data, trained, out


def checkpoint_path(out, method):
    return Path(out) / ('inputs/runs/L_DWI_ADC/best.pt' if method == 'baseline' else f'runs/{method}/best.pt')


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
