"""Portable FP32 baseline: prepared data, training, prediction and dual-grid evaluation.

This is a new declared configuration, not a reproduction of CUDA/BF16 experiments.
"""
import argparse
import contextlib
import copy
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'reference_core'))
import numpy as np
from common import (read_json, write_json, write_csv, sha, digest, save_checkpoint,
                    torch_load, aggregate, DUPLICATES, VARIANTS)
from augment import PatchSampler
from data_checks import verify_data, metadata
from metrics import compute_metrics, validate_affine


class PortableSampler(PatchSampler):
    """Original synchronous draw schedule, explicitly permitting smaller patches."""
    def validate_config(self):
        patch = self.config['patch_size']
        if patch not in [[n]*3 for n in (32,48,64,96)]:
            raise ValueError('Patch must be 32, 48, 64 or 96 cubed.')
        try:
            self.config['patch_size'] = [96]*3
            super().validate_config()
        finally:
            self.config['patch_size'] = patch


def runtime(requested):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1':
        raise ValueError('Unset PYTORCH_ENABLE_MPS_FALLBACK; device changes must be explicit.')
    import torch
    from device_check import choose_device
    device = choose_device(requested, torch)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return device


def capture_rng(device):
    import torch
    n = np.random.get_state()
    r = dict(python=random.getstate(), numpy=[n[0],n[1].tolist(),n[2],n[3],n[4]],
             torch=torch.get_rng_state())
    if device == 'cuda': r['device'] = torch.cuda.get_rng_state()
    if device == 'mps': r['device'] = torch.mps.get_rng_state()
    return r


def restore_rng(r, device):
    import torch
    random.setstate(r['python'])
    n=r['numpy']; np.random.set_state((n[0],np.array(n[1],dtype=np.uint32),n[2],n[3],n[4]))
    torch.set_rng_state(r['torch'].cpu())
    if device == 'cuda': torch.cuda.set_rng_state(r['device'].cpu())
    if device == 'mps': torch.mps.set_rng_state(r['device'].cpu())


def source_identity():
    files=[ROOT/'portable.py', ROOT/'device_check.py']
    files += [ROOT/'study_options.py',ROOT/'study.py']
    files += [f for f in (ROOT/'studies'/'original').rglob('*') if f.is_file() and f.suffix in ('.py','.json')]
    files += [p for p in (ROOT/'reference_core').rglob('*') if p.is_file() and p.suffix in ('.py','.json')]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(files)}


def output_outside_inputs(out, data=None):
    out=Path(out).resolve()
    protected=[ROOT/'reference_core',ROOT/'studies']
    if data is not None: protected.append(Path(data).resolve())
    for path in protected:
        if out==path or path in out.parents or out in path.parents:
            raise ValueError('Output must be separate from data and reference source folders.')
    return out


@contextlib.contextmanager
def claim_output(out, resume=False):
    from run_lock import claim_lock
    out.mkdir(parents=True, exist_ok=True)
    lock=claim_lock(out,resume)
    try: yield
    finally: lock.unlink(missing_ok=True)


class StopRequested(Exception):
    """Cooperative stop at a boundary where no partial result is committed."""


def check_stop(stop_path):
    if stop_path is not None and Path(stop_path).exists():
        raise StopRequested()


def window_count(shape, patch):
    # Matches MONAI's padded spatial grid at overlap=.5 and sw_batch_size=1.
    stride=max(int(patch * .5),1)
    return math.prod(math.ceil((max(int(n),patch)-patch)/stride)+1 for n in shape)


def margin(model, image, device, patch, stop_path=None, label='Inference'):
    import torch
    from monai.inferers import sliding_window_inference
    from device_check import sync
    check_stop(stop_path)
    total=window_count(image.shape[1:],patch)
    started=time.perf_counter();last_report=started;done=0
    print(f'{label}: 0/{total} windows (0.0%); starting inference.',flush=True)
    def predict_window(window):
        nonlocal done,last_report
        check_stop(stop_path)
        logits=model(window)[0]
        sync(torch,device)  # A reported window has actually completed on the device.
        done+=int(window.shape[0]);now=time.perf_counter()
        if done==1 or done==total or now-last_report>=5:
            elapsed=now-started;eta=elapsed/done*max(total-done,0)
            print(f'{label}: {done}/{total} windows ({100*done/total:.1f}%); '
                  f'elapsed {elapsed:.0f}s; estimated remaining {eta:.0f}s.',flush=True)
            last_report=now
        check_stop(stop_path)
        return logits
    x=torch.from_numpy(np.ascontiguousarray(image,dtype=np.float32))[None]
    with torch.inference_mode():
        result=sliding_window_inference(x,(patch,)*3,1,predict_window,
            overlap=.5,mode='gaussian',sw_device=device,device='cpu')
    check_stop(stop_path)
    if not torch.isfinite(result).all(): raise RuntimeError('Nonfinite prediction; no hidden fallback.')
    return (result[0,1]-result[0,0]).numpy()


def to_native(values, affine, shape, native_affine):
    from scipy.ndimage import affine_transform
    transform=np.linalg.inv(validate_affine(affine))@validate_affine(native_affine)
    return affine_transform(values, transform[:3,:3], transform[:3,3], output_shape=shape,
        output=np.float32,order=1,mode='constant',cval=-20,prefilter=False)>0


def save_mask(path, mask, affine):
    import nibabel as nib
    image=nib.Nifti1Image(mask.astype(np.uint8),affine); image.header.set_xyzt_units('mm')
    nib.save(image,path)


def evaluate_model(base, variant, data, ids, device, patch, out=None, predictions=False, stop_path=None, recipe=None):
    from models import InferenceAdapter
    old=base.training if base is not None else False; cp=getattr(base,'outside_block_checkpointing',None)
    model=InferenceAdapter(base,variant).eval() if base is not None else None
    tables={'prepared':[], 'native':[]}; lesions={'prepared':[], 'native':[]}
    try:
        for i,cid in enumerate(ids,1):
            check_stop(stop_path)
            print(f'Case {i}/{len(ids)} {cid}: loading volume.',flush=True)
            with np.load(Path(data)/'cases'/f'{cid}.npz',allow_pickle=False) as z:
                image=z['image']; truth=z['mask']; affine=z['affine']
                native=z['original_mask']; native_affine=z['original_mask_affine']
            if recipe is not None:
                from study_options import recipe_masks
                masks=recipe_masks(recipe,image,affine,device,patch,stop_path,native.shape,native_affine)
            else:
                values=margin(model,image,device,patch,stop_path,label=f'Case {i}/{len(ids)} {cid}')
                check_stop(stop_path)
                print(f'Case {i}/{len(ids)} {cid}: mapping prediction to native space.',flush=True)
                masks={'prepared':values>0,'native':to_native(values,affine,native.shape,native_affine)}
            for grid,target,a in [('prepared',truth,affine),('native',native,native_affine)]:
                check_stop(stop_path)
                print(f'Case {i}/{len(ids)} {cid}: computing {grid} metrics.',flush=True)
                row,components=compute_metrics(masks[grid],target,a)
                check_stop(stop_path)
                tables[grid].append(dict(case_id=cid,**row))
                lesions[grid].extend(dict(case_id=cid,**r) for r in components)
                if predictions and out:
                    save_mask(out/f'{cid}_{grid}.nii.gz',masks[grid],a)
            print(f'{i}/{len(ids)} {cid}: native Dice={tables["native"][-1]["dice"]:.4f}',flush=True)
        check_stop(stop_path)
        summary={g:aggregate(rows) for g,rows in tables.items()}
        if out:
            for grid in tables:
                write_csv(out/f'{grid}_per_case.csv',tables[grid])
                write_csv(out/f'{grid}_per_lesion.csv',lesions[grid])
            write_json(out/'summary.json',summary)
        return summary
    finally:
        if cp is not None: base.outside_block_checkpointing=cp
        if base is not None: base.train(old)


def train(a):
    import torch
    from models import build_base, channels
    from study_options import training_options,add_dropout,component_sampler,loss_fn,augmentation_config
    study=training_options(getattr(a,'study_config',None),a.variant)
    device=runtime(a.device); out=output_outside_inputs(a.out,a.data)
    if not a.resume and out.exists() and any(out.iterdir()):
        raise ValueError('Use a new empty run folder, or explicitly resume.')
    record=verify_data(a.data,('train','val'))
    split=read_json(a.data/'split.json')
    cfg=read_json(ROOT/'reference_core/configs/common.json')
    cfg['optimizer'].update(learning_rate=study['learning_rate'],weight_decay=study['weight_decay'])
    cfg['loss'].update(kind=study['loss'],alpha_fp=study['alpha_fp'],beta_fn=study['beta_fn'])
    aug=augmentation_config(study,a.patch)
    excluded=[] if study['keep_duplicates'] else list(DUPLICATES)
    if study['remove_empty']: excluded+=['sub-strokecase0150','sub-strokecase0170']
    train_ids=[cid for cid in split['train'] if cid not in excluded]
    public_study=copy.deepcopy(study)
    public_study['initial_checkpoint']=sha(study['initial_checkpoint']) if study['initial_checkpoint'] else None
    val_ids=split['val'][:1] if a.smoke else split['val']
    protocol=dict(format='isles-portable-v1',variant=a.variant,precision='fp32',device=device,
        patch=a.patch,steps=a.steps,seed=a.seed,validation_interval=a.validation_interval,
        checkpoint_interval=a.checkpoint_interval,smoke=a.smoke,augmentation=study['augmentation'],study=public_study,
        excluded_ids=excluded,train_ids=train_ids,validation_ids=val_ids,
        optimizer=cfg['optimizer'],loss=cfg['loss'],sampling=aug,effective_batch_size=2,
        data_fingerprint=record['fingerprint'],sources=source_identity(),
        runtime=dict(torch=str(torch.__version__),python=platform.python_version(),os=platform.system(),
                     machine=platform.machine(),gpu=torch.cuda.get_device_name() if device=='cuda' else device),
        original_experiment_reproduction=False,selection='maximum prepared validation Dice; first tie')
    signature=digest(protocol)
    with claim_output(out,a.resume):
        random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
        sampler_class=component_sampler(PortableSampler) if study['component_first'] else PortableSampler
        sampler=sampler_class(a.data,aug,a.seed,study['augmentation'],excluded,
            **({'component_first':True} if study['component_first'] else {}))
        sampler.counter=study['sampler_start_counter']
        model=add_dropout(build_base(a.variant,checkpointing=True),study['dropout']).to(device)
        if study['initial_checkpoint'] and not a.resume:
            initial=torch_load(study['initial_checkpoint'])
            if initial.get('variant',a.variant)!=a.variant: raise ValueError('Initial checkpoint variant differs.')
            model.load_state_dict(initial['model'],strict=True)
            del initial
        o=cfg['optimizer']
        optimizer=torch.optim.AdamW(model.parameters(),lr=o['learning_rate'],weight_decay=o['weight_decay'],
            betas=tuple(o['betas']),eps=o['eps'],amsgrad=o['amsgrad'])
        state=dict(step=0,best=-1.,best_file=None,losses=[],validation=[],samples=[],
                   pending_validation=0 if study['initial_checkpoint'] else None)
        if a.resume:
            payload=torch_load(out/'last.pt')
            if payload['signature']!=signature: raise ValueError('Resume configuration/data/software/source changed. Use a new run.')
            model.load_state_dict(payload['model'],strict=True); optimizer.load_state_dict(payload['optimizer'])
            state=payload['state']; sampler.counter=payload['sampler_counter']; restore_rng(payload['rng'],device)
            if sampler.counter!=study['sampler_start_counter']+state['step']*2: raise ValueError('Invalid sampler counter in checkpoint.')
            if state['best_file']:
                if sha(out/state['best_file']) != state['best_sha256']: raise ValueError('Best checkpoint changed.')
                shutil.copyfile(out/state['best_file'],out/'best.pt')
            del payload
        write_json(out/'config.json',dict(protocol,signature=signature))
        write_json(out/'verified_data.json',record)
        def persist():
            save_checkpoint(out/'last.pt',dict(format='isles-portable-v1',variant=a.variant,signature=signature,
                config=protocol,model=model.state_dict(),optimizer=optimizer.state_dict(),
                state=state,sampler_counter=sampler.counter,rng=capture_rng(device)))
            for name,key in [('training_loss','losses'),('validation_history','validation'),('sample_log','samples')]:
                write_csv(out/f'{name}.csv',state[key])
        stop_path=out/'STOP_REQUESTED'
        def paused():
            persist()
            stop_path.unlink(missing_ok=True)
            write_json(out/'run_status.json',dict(status='paused',step=state['step'],
                pending_validation=state.get('pending_validation'),resumable=True))
            print(f'Paused safely at update {state["step"]}/{a.steps}. '
                  'Saved last.pt; resume with identical settings. '
                  + ('Pending validation will restart before further training.' if state.get('pending_validation') else ''),flush=True)

        def finish_validation():
            step=state['pending_validation']
            if step is None: return True
            print(f'Validation at update {step}: training progress is saved in last.pt.',flush=True)
            write_json(out/'run_status.json',dict(status='validating',step=step,pending_validation=step))
            try:
                summary=evaluate_model(model,a.variant,a.data,val_ids,device,a.patch,stop_path=stop_path)
                check_stop(stop_path)
            except StopRequested:
                paused();return False
            score=summary['prepared']['dice']
            state['validation'].append(dict(step=step,prepared_dice=score,native_dice=summary['native']['dice']))
            if score>state['best']:
                filename=f'checkpoints/best_step_{step}.pt'
                save_checkpoint(out/filename,dict(format='isles-portable-v1',variant=a.variant,model=model.state_dict(),
                    config=protocol,step=step,score=score,signature=signature))
                state.update(best=score,best_file=filename,best_sha256=sha(out/filename))
            state['pending_validation']=None
            persist()
            if state['best_file']: shutil.copyfile(out/state['best_file'],out/'best.pt')
            return True
        if not a.resume: persist()
        else:
            for name,key in [('training_loss','losses'),('validation_history','validation'),('sample_log','samples')]:
                write_csv(out/f'{name}.csv',state[key])
        print(f'Starting at {state["step"]}/{a.steps}; {device}; FP32; patch {a.patch}',flush=True)
        # Even at the final requested step, interrupted validation must run before
        # completion is recorded or best.pt is selected.
        state.setdefault('pending_validation',None)
        if stop_path.exists(): paused();return
        if not finish_validation(): return
        while state['step'] < a.steps:
            if stop_path.exists(): paused();return
            write_json(out/'run_status.json',dict(status='training',step=state['step'],pending_validation=None))
            model.train(); optimizer.zero_grad(set_to_none=True); tick=time.perf_counter(); total=0.; samples=[]
            for _ in range(2):
                image,mask,meta=sampler.sample(); samples.append(meta)
                x=torch.from_numpy(image[:channels(a.variant)])[None].to(device)
                y=torch.from_numpy(mask.astype(np.int64))[None].to(device)
                loss=loss_fn(model(x),y,a.variant,cfg)/2
                if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss. Resume from the previous committed last.pt.')
                loss.backward(); total+=float(loss.detach().cpu())
                del x,y,loss
            grads=[p.grad for p in model.parameters() if p.grad is not None]
            if not grads or not all(bool(torch.isfinite(g).all()) for g in grads):
                raise RuntimeError('Invalid gradients; no optimizer update. Previous last.pt preserved.')
            optimizer.step()
            if not all(bool(torch.isfinite(p).all()) for p in model.parameters()):
                raise RuntimeError('Nonfinite weights; previous last.pt preserved.')
            state['step']+=1; step=state['step']
            state['losses'].append(dict(step=step,loss=total,seconds=time.perf_counter()-tick))
            state['samples'].extend(dict(step=step,case_id=m['case_id'],draw_index=m['draw_index'],
                sampling_mode=m['sampling_mode'],center=json.dumps(m['center_input_voxels'])) for m in samples)
            if step==1 or step%10==0: print(f'Step {step}/{a.steps}: loss={total:.4f}',flush=True)
            validate=step%a.validation_interval==0 or step==a.steps
            if validate:
                state['pending_validation']=step
                persist()  # Preserve the successful update BEFORE expensive validation.
                print(f'Checkpoint saved at update {step}; validation is pending.',flush=True)
            if stop_path.exists(): paused();return
            if validate:
                if not finish_validation(): return
            elif step%a.checkpoint_interval==0:
                persist()
        if state.get('pending_validation') is not None or not state['best_file']:
            raise RuntimeError('Validation is unfinished; refusing to mark this run complete.')
        write_json(out/'completed.json',dict(status='complete',successful_optimizer_steps=state['step'],smoke=a.smoke,
            signature=signature,best_prepared_dice=state['best'],last_sha256=sha(out/'last.pt'),best_sha256=sha(out/'best.pt')))
        print('Training complete:',out,flush=True)
        write_json(out/'run_status.json',dict(status='complete',step=state['step'],pending_validation=None))


def load_model(checkpoint,device,variant_hint=None):
    from models import build_base
    payload=torch_load(checkpoint)
    if variant_hint and payload.get('variant',variant_hint)!=variant_hint:
        raise ValueError('Checkpoint variant disagrees with the explicitly supplied variant.')
    if 'variant' not in payload and variant_hint: payload['variant']=variant_hint
    if payload.get('variant') not in VARIANTS or 'model' not in payload:
        raise ValueError('Expected checkpoint with variant and model state. No architecture guessing.')
    model=build_base(payload['variant'],checkpointing=False)
    model.load_state_dict(payload['model'],strict=True)
    return model.to(device).eval(),payload['variant']


def inference_identity(a,device):
    from study_options import recipe,recipe_identity
    chosen=recipe(getattr(a,'recipe',None),a.checkpoint)
    identity=dict(checkpoint_sha256=sha(a.checkpoint),device=device,precision='fp32',patch=a.patch,
        overlap=.5,blend='gaussian',threshold='foreground minus background logit > 0',
        sources=source_identity(),torch=__import__('torch').__version__,os=platform.system(),
        original_experiment_reproduction=False)
    if chosen is not None:
        identity['recipe']=recipe_identity(chosen)
        identity['threshold']='mean foreground probability > '+str(chosen['threshold'])
    return identity


@contextlib.contextmanager
def inference_output(out):
    """Stopped inference is never labelled as a completed prediction/evaluation."""
    with claim_output(out):
        stop_path=out/'STOP_REQUESTED'
        write_json(out/'run_status.json',dict(status='running'))
        try:
            yield stop_path
        except StopRequested:
            stop_path.unlink(missing_ok=True)
            write_json(out/'run_status.json',dict(status='stopped',resumable=False))
            print('Inference stopped safely. Partial output is not a completed result. '
                  'Rerun using a new output folder.',flush=True)
        else:
            write_json(out/'run_status.json',dict(status='complete'))


def predict(a):
    from models import InferenceAdapter
    from study_options import recipe,recipe_masks
    device=runtime(a.device); out=output_outside_inputs(a.out,a.input)
    if out.exists() and any(out.iterdir()): raise ValueError('Prediction output must be new or empty.')
    identity=inference_identity(a,device)
    with inference_output(out) as stop_path:
        chosen=recipe(getattr(a,'recipe',None),a.checkpoint)
        if chosen is None: model,variant=load_model(a.checkpoint,device)
        else: variant='recipe'
        with np.load(a.input,allow_pickle=False) as z: image=z['image']; affine=validate_affine(z['affine'])
        if image.ndim!=4 or image.shape[0]!=2 or not np.isfinite(image).all():
            raise ValueError('Expected normalized prepared DWI+ADC image shaped (2,X,Y,Z).')
        if not np.allclose(affine[:3,:3].T@affine[:3,:3],np.eye(3),atol=1e-3,rtol=0):
            raise ValueError('Input must use the prepared orthonormal 1 mm grid.')
        if chosen is None:
            values=margin(InferenceAdapter(model,variant).eval(),image,device,a.patch,stop_path)
            mask=values>0
        else: mask=recipe_masks(chosen,image,affine,device,a.patch,stop_path)['prepared']
        check_stop(stop_path)
        if inference_identity(a,device)!=identity: raise ValueError('Inference source, recipe or checkpoint changed during prediction.')
        print('Inference finished; saving prepared prediction.',flush=True)
        save_mask(out/'prepared_prediction.nii.gz',mask,affine)
        write_json(out/'prediction.json',dict(identity,variant=variant,input_sha256=sha(a.input),
            grid='prepared',labels_read=False,prediction_sha256=sha(out/'prepared_prediction.nii.gz')))
        print('Prediction saved:',out,flush=True)


def freeze(a):
    device=runtime(a.device); out=output_outside_inputs(a.out,a.data)
    hashes,split,quality=metadata(a.data)  # Metadata only; never opens test arrays.
    identity=inference_identity(a,device)
    identity.update(metadata=hashes,test_ids=split['test'],test_cache_hashes={cid:quality[cid]['cache_sha256'] for cid in split['test']})
    out.mkdir(parents=True,exist_ok=True)
    path=out/'frozen_test_protocol.json'
    if path.exists(): raise ValueError('Freeze already exists; do not overwrite it.')
    write_json(path,identity)
    print('Frozen checkpoint and inference settings; no test arrays opened.',flush=True)


def evaluate(a):
    device=runtime(a.device); out=output_outside_inputs(a.out,a.data)
    identity=inference_identity(a,device)
    if a.split=='test':
        if not a.freeze: raise ValueError('Test evaluation requires --freeze pointing to a frozen_test_protocol.json.')
        frozen=read_json(a.freeze)
        if any(frozen.get(k)!=v for k,v in identity.items()): raise ValueError('Frozen checkpoint/settings changed.')
        hashes,split,quality=metadata(a.data)
        if frozen['metadata']!=hashes or frozen['test_ids']!=split['test'] or frozen['test_cache_hashes']!={cid:quality[cid]['cache_sha256'] for cid in split['test']}:
            raise ValueError('Frozen test data metadata changed.')
    if out.exists() and any(out.iterdir()): raise ValueError('Evaluation output must be new or empty.')
    record=verify_data(a.data,(a.split,))
    with inference_output(out) as stop_path:
        from study_options import recipe
        chosen=recipe(getattr(a,'recipe',None),a.checkpoint)
        if chosen is None: model,variant=load_model(a.checkpoint,device)
        else: model,variant=None,'recipe'
        summary=evaluate_model(model,variant,a.data,record['ids'],device,a.patch,out,a.save_predictions,
                               stop_path=stop_path,**({'recipe':chosen} if chosen is not None else {}))
        if inference_identity(a,device)!=identity: raise ValueError('Inference source, recipe or checkpoint changed during evaluation.')
        artifacts={f.name:sha(f) for f in sorted(out.iterdir()) if f.suffix=='.csv' or f.name=='summary.json'}
        write_json(out/'evaluation.json',dict(identity,variant=variant,split=a.split,data_fingerprint=record['fingerprint'],status='complete',artifacts=artifacts))
        rows=['# Portable evaluation','',f'Model: {variant}; split: {a.split}; FP32; patch: {a.patch}.',
              '','This is a separately declared portable inference configuration.','',
              '| Grid | Mean Dice | Mean lesion F1 | Cases |','|---|---:|---:|---:|']
        for grid,s in summary.items(): rows.append(f'| {grid} | {s["dice"]:.4f} | {s["lesion_f1"]:.4f} | {s["n_cases"]} |')
        (out/'REPORT.md').write_text('\n'.join(rows)+'\n',encoding='utf-8')
        print('Evaluation complete:',out,flush=True)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    for action in ('train','predict','evaluate','freeze'):
        s=sub.add_parser(action)
        s.add_argument('--device',choices=['auto','cpu','cuda','mps'],default='auto')
        s.add_argument('--patch',type=int,choices=[32,48,64,96],default=32)
        s.add_argument('--out',type=Path,required=True)
        if action!='predict': s.add_argument('--data',type=Path,required=True)
        if action!='train':
            s.add_argument('--checkpoint',type=Path,required=True)
            s.add_argument('--recipe',type=Path,help='Optional TTA/ensemble/threshold recipe JSON.')
        if action=='predict': s.add_argument('--input',type=Path,required=True)
        if action=='train':
            s.add_argument('--study-config',type=Path,help='Optional portable training-study JSON.')
            s.add_argument('--variant',choices=VARIANTS,default='L_DWI_ADC')
            s.add_argument('--steps',type=int,default=10); s.add_argument('--seed',type=int,default=2026)
            s.add_argument('--validation-interval',type=int,default=500)
            s.add_argument('--checkpoint-interval',type=int,default=100)
            s.add_argument('--resume',action='store_true'); s.add_argument('--smoke',action='store_true')
        if action=='evaluate':
            s.add_argument('--split',choices=['val','test'],default='val')
            s.add_argument('--freeze',type=Path); s.add_argument('--save-predictions',action='store_true')
    return p


def main():
    a=parser().parse_args()
    if a.action=='train' and min(a.steps,a.validation_interval,a.checkpoint_interval)<1:
        raise ValueError('Step counts and intervals must be positive.')
    globals()[a.action](a)


if __name__=='__main__': main()
