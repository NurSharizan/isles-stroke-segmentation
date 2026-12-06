"""Fixed successful-update budgets, matched patient streams and atomic RNG recovery."""
from pathlib import Path
import copy
import csv
import gc
import json
import time
import numpy as np
import torch
from study_sampler import StudySampler
from common import read_json, write_json, write_csv, append_csv, torch_load, save_checkpoint, sha, digest
from models import InferenceAdapter
from objective import loss_fn
from numerics import safe_loss
from runtime import autocast, synchronize, peaks
from engine import evaluate
from finetune_model import load_base
from finetune_utils import ARMS, cpu_state, seed_all, rng_state, set_rng, checkpoint_path
from finetune_protocol import check_completed


def optimizer_for(model, condition, config):
    o = config['optimizer']
    return torch.optim.AdamW(model.parameters(), lr=condition['learning_rate'], weight_decay=condition['weight_decay'],
                            betas=tuple(o['betas']), eps=o['eps'], amsgrad=o['amsgrad'])


def update(model, optimizer, scaler, sampler, config, device='cuda'):
    """Overflow retries reuse the same crops/augmentation; do not count skipped steps."""
    if config['precision']!='bf16':raise ValueError('Fixed BF16 protocol required.')
    start_counter = sampler.counter; start_rng = rng_state()
    expected_batch = config['effective_batch_size']
    if expected_batch != 2 or config['microbatch_size'] != 1: raise ValueError('Effective batch2 via two microbatches1 required.')
    optimizer.zero_grad(set_to_none=True); model.train()
    if device == 'cuda': torch.cuda.reset_peak_memory_stats()
    synchronize(device); started = time.perf_counter(); total_loss = 0.; draws = []; retries=0
    for _ in range(2):
        image, mask, meta = sampler.sample(); draws.append(meta)
        x = torch.from_numpy(image)[None].to(device); y = torch.from_numpy(mask.astype(np.int64))[None].to(device)
        try:loss,event=safe_loss(model,x,y,'L_DWI_ADC',config,device)
        except RuntimeError:
            sampler.counter=start_counter;set_rng(start_rng);optimizer.zero_grad(set_to_none=True);raise
        retries+=int(event['fp32_retry'])
        if not bool(torch.isfinite(loss)): raise RuntimeError('Nonfinite loss: update blocked.')
        scaler.scale(loss/2).backward(); total_loss += float(loss.detach())/2
        del x, y, loss
    scaler.unscale_(optimizer)
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    finite = bool(gradients) and all(bool(torch.isfinite(g).all()) for g in gradients)
    if finite and not any(bool(torch.count_nonzero(g)) for g in gradients): raise RuntimeError('All gradients zero.')
    if not finite:
        raise RuntimeError('Nonfinite gradients: no update performed.')
    before = scaler.get_scale(); scaler.step(optimizer); scaler.update(); synchronize(device)
    success = scaler.get_scale() >= before
    if not success:
        sampler.counter = start_counter; set_rng(start_rng)
    return dict(fp32_retry_microbatches=retries,success=success, loss=total_loss, seconds=time.perf_counter()-started,
                scale_before=before, scale_after=scaler.get_scale(), **peaks(device)), draws


def validation(base, data, ids, destination, config, step, device='cuda'):
    old = base.training; checkpointing = base.outside_block_checkpointing
    try:
        return evaluate(InferenceAdapter(base, 'L_DWI_ADC'), data, ids, destination, config['precision'], step, device=device)
    finally:
        base.outside_block_checkpointing = checkpointing; base.train(old)


def restore_logs(folder, state):
    for name, key, limit in [('training_loss.csv', 'step', state['step']), ('sample_log.csv', 'step', state['step']),
                             ('validation_history.csv', 'step', state['step']), ('skipped_updates.csv', 'attempt', state['attempts'])]:
        path = folder/name
        if path.exists():
            with path.open(newline='', encoding='utf-8') as f: rows = list(csv.DictReader(f))
            rows = [r for r in rows if int(r[key]) <= limit]
            if rows: write_csv(path, rows)
            else: path.unlink()
    for path in (folder/'validation').glob('step_*'):
        if int(path.name.split('_')[-1]) > state['step']:
            # Ignore uncommitted future validation files; later evaluation overwrites them.
            continue


def run_arm(data, out, protocol, arm, initial_summary, device='cuda', step_limit=None):
    """step_limit is internal test support, never a public budget override."""
    folder = Path(out)/'runs'/arm; folder.mkdir(parents=True, exist_ok=True)
    if (folder/'completed.json').exists():
        check_completed(out, protocol, arm); print('Verified completed arm:', arm, flush=True); return
    config = copy.deepcopy(protocol['config']); condition = protocol['arms'][arm]; steps = config['optimizer_steps']
    config['loss']['kind']=condition['loss']
    identity = dict(study_signature=protocol['signature'], arm=arm, condition=condition, start=protocol['baseline'])
    signature = digest(identity); seed_all(protocol['seed'])
    base = load_base(checkpoint_path(out, 'baseline'), condition['dropout'], True, device)
    if protocol.get('training_rng_after_initialization') is not None:set_rng(protocol['training_rng_after_initialization'])
    optimizer = optimizer_for(base, condition, config)
    if optimizer.state: raise ValueError('Optimizer must start with empty state.')
    scaler = torch.amp.GradScaler('cuda', enabled=False,
                                init_scale=config['numerical']['initial_grad_scaler'])
    sampler = StudySampler(data, config['augmentation'], protocol['seed'], condition['augmentation'], exclude=protocol['excluded_train_ids'],component_first=condition['component_first'])
    if sampler.ids != protocol['train_ids']: raise ValueError('Active training records differ from frozen protocol.')
    sampler.counter = protocol['sampler_start_counter']
    state = dict(step=0, attempts=0, skipped=0, best_step=0, best_score=float(initial_summary['prepared']['dice']),
                 successful_update_seconds=0., active_seconds=0., peak_allocated_gib=0., peak_reserved_gib=0.)
    best_model = cpu_state(base)
    if (folder/'last.pt').exists():
        previous = torch_load(folder/'last.pt')
        if previous['signature'] != signature: raise ValueError('Resume provenance changed: '+arm)
        base.load_state_dict(previous['model'], strict=True); optimizer.load_state_dict(previous['optimizer'])
        scaler.load_state_dict(previous['scaler']); sampler.counter = previous['sampler_counter']
        state = previous['state']; best_model = previous['best_model']; set_rng(previous['rng'])
        restore_logs(folder, state); del previous
    write_json(folder/'config.json', dict(identity, signature=signature, protocol=protocol))
    segment = time.perf_counter()

    def best_payload():
        return dict(format_version=1, variant='L_DWI_ADC', model=best_model, step=state['best_step'],
                    validation_prepared_dice=state['best_score'], signature=signature, study_signature=protocol['signature'],
                    condition=condition, source_checkpoint_sha256=protocol['baseline']['checkpoint_sha256'],
                    original_selected_step=protocol['baseline']['selected_step'], step_is_additional=protocol.get('study_mode')!='factorial45k')

    def persist():
        nonlocal segment
        now = time.perf_counter(); state['active_seconds'] += now-segment; segment = now
        save_checkpoint(folder/'last.pt', dict(format_version=1, signature=signature, model=base.state_dict(),
            optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), sampler_counter=sampler.counter,
            state=copy.deepcopy(state), best_model=best_model, rng=rng_state(), identity=identity))
        # last.pt is the commit record; repair a possibly newer/older best.pt on resume.
        save_checkpoint(folder/'best.pt', best_payload())

    save_checkpoint(folder/'best.pt', best_payload())
    if not (folder/'last.pt').exists():
        row = dict(step=0)
        for grid, values in initial_summary.items(): row.update({grid+'_'+k:v for k,v in values.items()})
        append_csv(folder/'validation_history.csv', row); persist()
    consecutive = 0
    try:
        while state['step'] < steps:
            state['attempts'] += 1
            stats, draws = update(base, optimizer, scaler, sampler, config, device)
            state['peak_allocated_gib'] = max(state['peak_allocated_gib'], stats['allocated_gib'])
            state['peak_reserved_gib'] = max(state['peak_reserved_gib'], stats['reserved_gib'])
            if not stats['success']:
                state['skipped'] += 1; consecutive += 1
                append_csv(folder/'skipped_updates.csv', dict(attempt=state['attempts'], step=state['step'],
                           scale_before=stats['scale_before'], scale_after=stats['scale_after']))
                if consecutive > config['numerical']['max_consecutive_overflows']:
                    raise RuntimeError('Unexpected disabled-scaler overflow. No precision change allowed.')
                continue
            consecutive = 0; state['step'] += 1; step = state['step']
            expected_counter = protocol['sampler_start_counter'] + 2*step
            if sampler.counter != expected_counter: raise ValueError('Matched sample stream changed.')
            state['successful_update_seconds'] += stats['seconds']
            append_csv(folder/'training_loss.csv', dict(step=step, attempt=state['attempts'], loss=stats['loss'],
                       learning_rate=condition['learning_rate'], weight_decay=condition['weight_decay'], dropout=condition['dropout'],
                       seconds=stats['seconds'], peak_allocated_gib=stats['allocated_gib'], peak_reserved_gib=stats['reserved_gib'],
                       amp_scale=stats['scale_after'],fp32_retry_microbatches=stats['fp32_retry_microbatches']))
            for meta in draws:
                append_csv(folder/'sample_log.csv', dict(step=step, draw_index=meta['draw_index'], case_id=meta['case_id'],
                    sampling_mode=meta['sampling_mode'], lesion_voxels=meta['lesion_voxels'], fallback=meta['fallback'],
                    center_input_voxels=json.dumps(meta['center_input_voxels']), augmentation_parameters=json.dumps(meta['parameters']),component_id=meta.get('component_id',0),component_voxels=meta.get('component_voxels',0),attempts=meta.get('attempts',1)))
            if step==1 or step%50==0:
                mean = state['successful_update_seconds']/step; remain = (steps-step)*mean/3600
                print(f'{arm}: {step}/{steps}; loss={stats["loss"]:.4f}; {mean:.2f}s/update; training-only ETA{remain:.2f}h', flush=True)
            if step%config['validation_interval']==0 or step==steps:
                summary = validation(base, data, protocol['val_ids'], folder/'validation'/f'step_{step}', config, step, device)
                row = dict(step=step)
                for grid, values in summary.items(): row.update({grid+'_'+k:v for k,v in values.items()})
                append_csv(folder/'validation_history.csv', row)
                score = summary['prepared']['dice']
                if score > state['best_score']:
                    state['best_score'] = float(score); state['best_step'] = step; best_model = cpu_state(base)
                print(f'{arm}: validation preparedDice={score:.4f}; selected additional step={state["best_step"]}', flush=True)
            if step%config['checkpoint_interval']==0 or step%config['validation_interval']==0 or step==steps: persist()
            if step_limit is not None and step>=step_limit:
                persist(); return
        persist()
        done = dict(status='complete', study_signature=protocol['signature'], arm=arm, condition=condition,
            fp32_retry_microbatches_successful_updates=int(__import__('pandas').read_csv(folder/'training_loss.csv').fp32_retry_microbatches.sum()),steps=state['step'], attempted_updates=state['attempts'], skipped_updates=state['skipped'],
            best_additional_step=state['best_step'], best_prepared_dice=state['best_score'],
            improved_over_start=state['best_step']>0, best_sha256=sha(folder/'best.pt'), last_sha256=sha(folder/'last.pt'),
            sample_log_sha256=sha(folder/'sample_log.csv'), successful_patch_draws=2*state['step'],
            sampling_start=protocol['sampler_start_counter'], sampler_counter=sampler.counter,
            training_peak_allocated_gib=state['peak_allocated_gib'], training_peak_reserved_gib=state['peak_reserved_gib'],
            successful_update_seconds=state['successful_update_seconds'], active_wall_seconds=state['active_seconds'],
            validation_artifact_hashes={p.relative_to(folder).as_posix():sha(p) for p in sorted((folder/'validation').rglob('*')) if p.is_file()},
            test_arrays_opened=False, smoke=protocol['smoke'])
        write_json(folder/'completed.json', done); print('Completed:', arm, flush=True)
    except BaseException as error:
        write_json(folder/'INTERRUPTION.json',dict(error_type=type(error).__name__,error=str(error),last_saved_checkpoint=str(folder/'last.pt'),completed_successful_updates=state['step'],note='Resume SAME command; up to checkpoint_interval unsaved updates replay. Never repair a nonfinite loss by changing labels or precision.'))
        raise
    finally:
        del base, optimizer, sampler, scaler, best_model; gc.collect()
        if device=='cuda': torch.cuda.empty_cache()
