"""Isolated best-checkpoint inference, native/prepared metrics, predictions and overlays."""
import argparse
from pathlib import Path
import torch
from common import read_json,write_json,torch_load,sha,digest,code_hashes,artifact_hashes,verify_artifacts
from runtime import configure,environment,numerical_contract
from models import build_base,InferenceAdapter
from engine import evaluate

def evaluate_job(job):
    out=Path(job['out']);checkpoint=Path(job['checkpoint']);payload=torch_load(checkpoint);variant=job['variant']
    if payload['variant']!=variant:raise ValueError('Checkpoint variant mismatch.')
    if payload['config']['smoke']!=job['smoke']:raise ValueError('Cannot mix smoke and real checkpoints.')
    if payload['signature']!=job['training_signature']:raise ValueError('Training signature differs.')
    config=payload['config']['settings'];configure(config)
    identity=dict(variant=variant,checkpoint_sha256=sha(checkpoint),training_signature=payload['signature'],data_fingerprint=job['data_fingerprint'],
        ids=job['ids'],split=job['split'],smoke=job['smoke'],precision=config['precision'],environment=numerical_contract(environment()),source_hashes=code_hashes(),
        evaluation=config['evaluation'],predictions_saved=True,overlays_saved=True)
    signature=digest(identity)
    if (out/'COMPLETE.json').exists():
        old=read_json(out/'COMPLETE.json')
        if old['signature']!=signature:raise ValueError('Evaluation settings changed. Use a new output folder.')
        verify_artifacts(out,old['artifact_hashes']);print('Skipping unchanged completed evaluation:',variant,flush=True);return old
    if (out/'STARTED.json').exists() and read_json(out/'STARTED.json')['signature']!=signature:raise ValueError('Incomplete evaluation has different settings.')
    out.mkdir(parents=True,exist_ok=True);write_json(out/'STARTED.json',dict(signature=signature,**identity))
    base=build_base(variant,checkpointing=False);base.load_state_dict(payload['model'],strict=True)
    selected_step=int(payload['step']);selected_score=float(payload['dice']);del payload
    model=InferenceAdapter(base,variant).cuda().eval()
    summary=evaluate(model,job['data'],job['ids'],out,config['precision'],selected_step,visuals=True,save_predictions=True)
    delta=summary['prepared']['dice']-selected_score
    comparison=dict(original_checkpoint_validation_dice=selected_score,directly_comparable=job['split']=='val' and not job['smoke'])
    if comparison['directly_comparable']:comparison.update(difference_from_original_validation_dice=delta,review_numerical_drift=abs(delta)>.001)
    result=dict(signature=signature,**identity,checkpoint_step=selected_step,parameters=sum(p.numel() for p in model.parameters()),summary=summary,
        checkpoint_comparison=comparison,output_hashes={p.name:sha(p) for p in out.glob('*.csv')})
    result['artifact_hashes']=artifact_hashes(out);write_json(out/'COMPLETE.json',result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--job',type=Path,required=True);evaluate_job(read_json(p.parse_args().job))
