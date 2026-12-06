"""Fresh-process, same-evaluator control and C04 evaluation with per-case recovery."""
import argparse,gc
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from common import ROOT,read_json,write_json,torch_load,sha,artifact_hashes,verify_artifacts,settings
from experiment import VARIANT,BASELINE_SHA,load,freeze
from data_checks import verify_data
from runtime import configure,environment,numerical_contract
from models import build_base,InferenceAdapter
from engine import evaluate

def control_reproduction(out,partition):
    rows=[]
    for grid in ['prepared','native']:
        a=pd.read_csv(ROOT/'baseline_reference'/partition/f'{grid}_per_case.csv').set_index('case_id')
        b=pd.read_csv(Path(out)/'evaluations'/partition/'C03_noaug'/f'{grid}_per_case.csv').set_index('case_id').loc[a.index]
        for metric in ['dice','lesion_f1','avd_ml','ald','hd95_mm']:
            d=(b[metric]-a[metric]).dropna();rows.append(dict(grid=grid,metric=metric,n_pairs=len(d),mean_delta=float(d.mean()),max_absolute_delta=float(d.abs().max())))
    review=any(abs(r['mean_delta'])>.001 for r in rows if r['metric']=='dice')
    write_json(Path(out)/'evaluations'/partition/'control_reproduction.json',dict(review_required=review,comparisons=rows,mean_Dice_stop_threshold=.001))
    if review:raise ValueError('Control Dice drift exceeds0.001. Investigate data/runtime before interpreting augmentation.')

def evaluate_partition(data,out,partition):
    data=Path(data);out=Path(out);p=load(out);c=settings();configure(c)
    if numerical_contract(environment())!=p['environment']:raise ValueError('Use the matching scientific runtime.')
    if partition=='test':freeze(out)  # Validate choices BEFORE touching test arrays.
    if partition not in ['val','test']:raise ValueError(partition)
    r=verify_data(data,(partition,))
    if r['metadata_hashes']!=p['metadata_hashes']:raise ValueError('Data metadata changed.')
    write_json(out/'verification'/(partition+'.json'),r)
    ids=p['split'][partition][:2]if p['smoke']else p['split'][partition]
    run=out/'runs'/VARIANT;done=read_json(run/'completed.json')
    if done['smoke']!=p['smoke']or(done['successful_optimizer_steps']!=45000 and not p['smoke']):raise ValueError('Full study requires45k completion.')
    checkpoints={'C03_noaug':ROOT/'baseline_reference/best.pt','C04_aug':run/'best.pt'}
    for label,path in checkpoints.items():
        expected=BASELINE_SHA if label=='C03_noaug'else done['best_checkpoint_sha256']
        if sha(path)!=expected:raise ValueError('Checkpoint changed: '+label)
        folder=out/'evaluations'/partition/label;receipt=folder/'COMPLETE.json'
        if receipt.exists():
            saved=read_json(receipt)
            if saved['study_signature']!=p['signature']or saved['checkpoint_sha256']!=expected or saved['ids']!=ids:raise ValueError('Different completed evaluation.')
            verify_artifacts(folder,saved['files']);print('Verified completed evaluation:',partition,label,flush=True);continue
        payload=torch_load(path)
        if payload['variant']!=VARIANT:raise ValueError('Wrong architecture.')
        base=build_base(VARIANT,False);base.load_state_dict(payload['model'],strict=True);model=InferenceAdapter(base,VARIANT).cuda().eval()
        summary=evaluate(model,data,ids,folder,'bf16',payload['step'],visuals=True,save_predictions=True)
        if any(summary[g]['inference_fp32_retry_windows']for g in summary):raise ValueError('Undeclared precision fallback.')
        write_json(receipt,dict(study_signature=p['signature'],checkpoint_sha256=expected,ids=ids,summary=summary,
            selected_training_step=payload['step'],precision='bf16',files=artifact_hashes(folder)))
        del payload,base,model;gc.collect();torch.cuda.empty_cache()
    if not p['smoke']:control_reproduction(out,partition)
    write_json(out/'evaluations'/partition/'COMPLETE.json',dict(study_signature=p['signature'],ids=ids,methods=list(checkpoints),smoke=p['smoke']))

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--data',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--partition',choices=['val','test'],required=True)
    args=a.parse_args();evaluate_partition(args.data,args.out,args.partition)
