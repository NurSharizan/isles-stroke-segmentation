"""Local multi-model trainer; never evaluates test cases.
Resume only trusted checkpoints produced by this script. Final official metrics
and native-space test evaluation are a separate, not-yet-included stage.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import monai
from monai.inferers import sliding_window_inference
from augment import PatchSampler
from models import build_model, channels, VARIANTS
from engine import loss_fn, validate

COMMIT = '803f7efed9b728ac93ae4e0d8a2602501135241f'
DS = np.array([1, .5, .25, .125, .0625], dtype=float)
DS = (DS / DS.sum()).tolist()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def atomic_json(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)


def atomic_save(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(data, tmp)
    os.replace(tmp, path)


def write_csv(path, rows):
    if not rows: return
    tmp = path.with_suffix('.csv.tmp')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--variant', choices=VARIANTS, required=True)
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--repo', type=Path, required=True)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--config', type=Path, default=Path(__file__).with_name('augmentation_config.json'))
    ap.add_argument('--mode', choices=['smoke', 'full'], default='smoke')
    ap.add_argument('--augmentation', choices=['on', 'off'], default='off')
    ap.add_argument('--exclude', nargs='*', default=[])
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--steps', type=int, default=None)
    ap.add_argument('--validate-every', type=int, default=None)
    ap.add_argument('--save-every', type=int, default=None)
    ap.add_argument('--precision', choices=['fp16','fp32'], default='fp16')
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError('CUDA GPU required.')
    steps = a.steps if a.steps is not None else (10 if a.mode == 'smoke' else 45000)
    val_every = a.validate_every if a.validate_every is not None else (steps if a.mode == 'smoke' else 500)
    save_every = a.save_every if a.save_every is not None else (5 if a.mode == 'smoke' else 100)
    if min(steps, val_every, save_every) < 1: raise ValueError('Step intervals must be positive.')
    repo = a.repo.resolve(); root = a.data.resolve(); run = a.run.resolve()
    actual = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != COMMIT: raise ValueError('Unexpected model repository commit.')
    if subprocess.check_output(['git', '-C', str(repo), 'diff', 'HEAD', '--', 'networks'], text=True).strip():
        raise ValueError('Model source has tracked modifications.')
    config = json.loads(a.config.read_text(encoding='utf-8-sig'))
    config['seed'] = a.seed
    split = json.loads((root / 'split.json').read_text(encoding='utf-8-sig'))
    sampler = PatchSampler(root, config, a.seed, a.augmentation == 'on', a.exclude)
    val_ids = split['val'][:2] if a.mode == 'smoke' else split['val']
    if len(split['val']) != 25 or len(split['test']) != 50: raise ValueError('Unexpected evaluation split.')
    protocol = dict(precision=a.precision, variant=a.variant, mode=a.mode, augmentation=a.augmentation, config=config, exclude=sorted(a.exclude),
        seed=a.seed, effective_batch_size=2, microbatch_size=1, learning_rate=.001, weight_decay=.08,
        deep_supervision_weights_rule='normalized [0.5**i for native output heads]; SegResNet one head', validation_ids=val_ids, validate_every=val_every,
        repo_commit=COMMIT, empty_mask_dice='both empty: 1; otherwise ordinary Dice',
        evaluation_space='prepared 1 mm grid; pilot validation only',
        files={n:sha(root / n) for n in ['split.json','training_sampling_weights.json','quality_summary.csv']},
        code={n:sha(Path(__file__).with_name(n)) for n in ['train.py','augment.py','models.py','m_adapter.py','engine.py','metrics.py']},
        versions=dict(torch=torch.__version__, monai=monai.__version__, numpy=np.__version__))
    signature = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    latest = run / 'last.pt'
    if a.resume:
        if not latest.is_file(): raise FileNotFoundError('No last.pt to resume.')
    elif run.exists() and any(run.iterdir()):
        raise FileExistsError('Run directory is not empty: use --resume or a new run name.')
    run.mkdir(parents=True, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    sys.path.insert(0, str(repo))
    model, model_info = build_model(a.variant, repo)
    model = model.cuda()
    model.inference_precision = a.precision
    count = model_info['parameters']
    protocol['model_info'] = model_info
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.08)
    scaler = torch.amp.GradScaler('cuda', enabled=(a.precision=='fp16'))
    step, attempted, best, history, val_history, sample_log = 0, 0, -1., [], [], []
    if a.resume:
        # Only load this project's own, trusted checkpoint.
        state = torch.load(latest, map_location='cpu', weights_only=False)
        if state['signature'] != signature: raise ValueError('Config/code/environment changed; start a new run.')
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        step, attempted, best = state['step'], state['attempted'], state['best']
        history, val_history, sample_log = state['history'], state['validation_history'], state['sample_log']
        sampler.counter = state['sampler_counter']
        random.setstate(state['python_rng']); np.random.set_state(state['numpy_rng'])
        torch.set_rng_state(state['torch_rng']); torch.cuda.set_rng_state_all(state['cuda_rng'])
        del state
    atomic_json(run / 'config.json', {**protocol, 'requested_steps':steps, 'parameters':count,
                                     'gpu':torch.cuda.get_device_name(0)})
    subprocess.run([sys.executable, '-m', 'pip', 'freeze'], stdout=(run / 'environment.txt').open('w'), check=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    print(f'Variant={a.variant}, mode={a.mode}, augmentation={a.augmentation}, train={len(sampler.ids)}, val={len(val_ids)}; starting at step {step}', flush=True)
    def checkpoint():
        return dict(signature=signature, model=model.state_dict(), optimizer=optimizer.state_dict(),
            scaler=scaler.state_dict(), step=step, attempted=attempted, best=best, history=history,
            validation_history=val_history, sample_log=sample_log, sampler_counter=sampler.counter,
            python_rng=random.getstate(), numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all())
    consecutive_skips = 0
    while step < steps:
        model.train(); optimizer.zero_grad(set_to_none=True)
        attempted += 1
        step_loss, draws = 0., []
        tick = time.perf_counter()
        for _ in range(2):
            image, target, meta = sampler.sample()
            x = torch.from_numpy(np.ascontiguousarray(image[:channels(a.variant)]))[None].cuda()
            y = torch.from_numpy(target.astype(np.int64))[None].cuda()
            if not torch.isfinite(x).all():
                atomic_json(run / 'numerical_failure.json', dict(step=step, attempted=attempted, sample=meta, reason='nonfinite input'))
                raise RuntimeError('Nonfinite input; inspect numerical_failure.json.')
            with torch.autocast('cuda', dtype=torch.float16, enabled=(a.precision=='fp16')):
                outputs = model(x)
                loss = loss_fn(outputs, y)
            if not torch.isfinite(loss):
                atomic_json(run / 'numerical_failure.json', dict(step=step, attempted=attempted, sample=meta, precision=a.precision, reason='nonfinite loss'))
                raise RuntimeError('Nonfinite loss; inspect numerical_failure.json. No update performed.')
            scaler.scale(loss / 2).backward()
            step_loss += loss.item() / 2
            draws.append(meta)
            del x, y, outputs, loss
        scaler.unscale_(optimizer)
        if not any(p.grad is not None and torch.count_nonzero(p.grad).item() for p in model.parameters()):
            raise RuntimeError('No nonzero parameter gradients.')
        if a.precision=='fp32' and any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            atomic_json(run / 'numerical_failure.json', dict(step=step, attempted=attempted, reason='nonfinite FP32 gradients'))
            raise RuntimeError('Nonfinite FP32 gradients; optimizer update prevented.')
        scale_before = scaler.get_scale()
        scaler.step(optimizer); scaler.update()
        if scaler.get_scale() < scale_before:
            consecutive_skips += 1
            print('AMP overflow: update skipped; reducing scale.', flush=True)
            if consecutive_skips > 20: raise RuntimeError('Repeated AMP overflow.')
            continue
        consecutive_skips = 0
        step += 1
        torch.cuda.synchronize()
        history.append(dict(step=step, loss=step_loss, seconds=time.perf_counter()-tick))
        for meta in draws:
            sample_log.append(dict(step=step, case_id=meta['case_id'], mode=meta['sampling_mode'],
                draw=meta['draw_index'], attempts=meta['attempts'], fallback=meta['fallback'],
                lesion_voxels=meta['lesion_voxels'], foreground_fraction=meta['foreground_fraction'],
                parameters=json.dumps(meta['parameters'])))
        print(f'Step {step}/{steps}: loss={step_loss:.4f}', flush=True) if step % 10 == 0 or step == 1 or step == steps else None
        if step % val_every == 0 or step == steps:
            score, rows = validate(model, root, val_ids, a.variant)
            val_history.append(dict(step=step, dice=score))
            write_csv(run / f'validation_step_{step}.csv', rows)
            if score > best:
                best = score
                atomic_save(run / 'best.pt', dict(model=model.state_dict(), step=step, dice=best,
                                                signature=signature, config=protocol))
            print(f'Mean validation Dice={score:.4f}', flush=True)
        if step % save_every == 0 or step % val_every == 0 or step == steps:
            atomic_save(latest, checkpoint())
            write_csv(run / 'training_loss.csv', history)
            write_csv(run / 'validation_history.csv', val_history)
            write_csv(run / 'sample_log.csv', sample_log)
    atomic_json(run / 'completed.json', dict(mode=a.mode, successful_optimizer_steps=step,
        attempted_updates=attempted, best_validation_dice=best,
        session_seconds=time.perf_counter()-start,
        session_peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
        session_peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3,
        note='Smoke scores are diagnostic only; full mode validation uses all 25 cases. No test evaluation.'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(10,4))
    axes[0].plot([r['step'] for r in history], [r['loss'] for r in history])
    axes[0].set(xlabel='Optimizer step',ylabel='Dice + CE loss')
    axes[1].plot([r['step'] for r in val_history], [r['dice'] for r in val_history], marker='o')
    axes[1].set(xlabel='Optimizer step',ylabel='Validation Dice',ylim=(0,1))
    fig.suptitle(f'{a.mode}: augmentation {a.augmentation}')
    fig.tight_layout(); fig.savefig(run / 'learning_curves.png', dpi=160); plt.close(fig)
    print(f'PASS: {step} optimizer steps completed. Peak allocated: {torch.cuda.max_memory_allocated()/1024**3:.2f} GiB', flush=True)
    print(f'Checkpoints and logs: {run}', flush=True)

if __name__ == '__main__': main()
