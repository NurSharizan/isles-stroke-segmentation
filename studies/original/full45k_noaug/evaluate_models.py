"""Evaluate new full-budget checkpoints. Test requires a prior frozen protocol file."""
import argparse
import subprocess
import sys
from pathlib import Path
from common import ROOT,VARIANTS,settings,read_json,write_json,sha,digest,code_hashes,verify_artifacts
from data_checks import verify_data,metadata
from runtime import configure,environment,numerical_contract

def freeze(data,out):
    out=Path(out);meta,split,_=metadata(data);checkpoints={};training_settings=[]
    for variant in VARIANTS:
        folder=out/'runs'/variant;done=read_json(folder/'completed.json');cfg=read_json(folder/'config.json')
        if done['smoke'] or done['successful_optimizer_steps']!=45000:raise ValueError('Freeze requires four complete real 45k runs.')
        if done['signature']!=cfg['signature'] or sha(folder/'best.pt')!=done['best_checkpoint_sha256']:raise ValueError('Changed training artifacts.')
        valfolder=out/'evaluations/val'/variant;val=read_json(valfolder/'COMPLETE.json')
        if val['ids']!=split['val'] or val['smoke'] or val['checkpoint_sha256']!=done['best_checkpoint_sha256']:raise ValueError('Complete the matching25-patient selected-checkpoint validation before test freeze.')
        verify_artifacts(valfolder,val['artifact_hashes'])
        if cfg['metadata_hashes']!=meta or cfg['source_hashes']!=code_hashes():raise ValueError('Data/source differs from completed training. Do not evaluate a mixed protocol.')
        if cfg['settings']!=settings(cfg['settings']['precision']):raise ValueError('Current configuration differs from the trained protocol.')
        training_settings.append(cfg['settings']);checkpoints[variant]=dict(sha256=sha(folder/'best.pt'),training_signature=cfg['signature'],selected_step=done['best_step'])
    if any(c!=training_settings[0] for c in training_settings):raise ValueError('All four must use the same resolved training/evaluation settings.')
    configure(training_settings[0])
    if any(cfg['environment']!=numerical_contract(environment()) for cfg in [read_json(out/'runs'/v/'config.json') for v in VARIANTS]):raise ValueError('Freeze/evaluate on the same GPU type/software used for training.')
    protocol=dict(split='test',ids=split['test'],checkpoints=checkpoints,metadata_hashes=meta,source_hashes=code_hashes(),
        evaluation=training_settings[0]['evaluation'],precision=training_settings[0]['precision'],environment=numerical_contract(environment()),
        prior_test_exposure='These same50 subjects were examined in earlier project experiments; this is follow-up test evaluation, not a pristine first test.',
        note='All checkpoint choices and evaluation settings fixed before test inference. No test-based tuning.')
    protocol['signature']=digest(protocol);path=out/'FROZEN_TEST_PROTOCOL.json'
    if path.exists() and read_json(path)!=protocol:raise ValueError('Existing frozen protocol differs; do not overwrite a prior test experiment.')
    write_json(path,protocol);print('Frozen test protocol saved. Test arrays were not opened.');return protocol

def evaluate_all(data,out,split='val',variants=None,smoke=False):
    data=Path(data).resolve();out=Path(out).resolve();variants=variants or VARIANTS
    if split=='test' and smoke:raise ValueError('Smoke never uses test patients.')
    if split=='test':
        previous=read_json(out/'FROZEN_TEST_PROTOCOL.json');current=freeze(data,out)
        if previous!=current:raise ValueError('Frozen protocol changed.')
    checked=verify_data(data,(split,));write_json(out/'verification'/f'{split}.json',checked)
    ids=read_json(data/'split.json')[split][:2] if smoke else read_json(data/'split.json')[split]
    cfg=read_json(out/'runs'/variants[0]/'config.json');precision=cfg['settings']['precision'];work=out/'evaluations'/split
    protocol=dict(split=split,ids=ids,precision=precision,smoke=smoke,primary_grid=cfg['settings']['evaluation']['primary_grid'],
        evaluation=cfg['settings']['evaluation'],test_protocol_signature=current['signature'] if split=='test' else None)
    if (work/'protocol.json').exists() and read_json(work/'protocol.json')!=protocol:raise ValueError('Evaluation protocol changed.')
    write_json(work/'protocol.json',protocol)
    for variant in variants:
        folder=out/'runs'/variant;done=read_json(folder/'completed.json');training=read_json(folder/'config.json')
        if training['settings']!=cfg['settings'] or training['source_hashes']!=code_hashes():raise ValueError('Incompatible configuration/source across model runs.')
        if done['smoke']!=smoke or (not smoke and done['successful_optimizer_steps']!=45000):raise ValueError('Checkpoint is not a complete matching run.')
        if sha(folder/'best.pt')!=done['best_checkpoint_sha256']:raise ValueError('Changed best checkpoint.')
        if checked['metadata_hashes']!=training['metadata_hashes']:raise ValueError('Different data export than used in training.')
        job=work/f'job_{variant}.json';write_json(job,dict(variant=variant,data=str(data),out=str(work/variant),checkpoint=str(folder/'best.pt'),
            training_signature=training['signature'],data_fingerprint=checked['fingerprint'],ids=ids,split=split,smoke=smoke))
        subprocess.run([sys.executable,str(ROOT/'evaluate_one.py'),'--job',str(job)],check=True)
        if not smoke:subprocess.run([sys.executable,str(ROOT/'profile_models.py'),'--variant',variant,'--out',str(work/variant/'efficiency_profile.json')],check=True)
    if all((work/v/'COMPLETE.json').exists() for v in VARIANTS):
        subprocess.run([sys.executable,str(ROOT/'compare_models.py'),'--results',str(work)],check=True)
        subprocess.run([sys.executable,str(ROOT/'cohorts.py'),'--results',str(work)],check=True)
        subprocess.run([sys.executable,str(ROOT/'learning_curves.py'),'--out',str(out)],check=True)
    print('Evaluation complete:',work)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--split',choices=['val','test'],default='val');p.add_argument('--variant',choices=['all']+VARIANTS,default='all');p.add_argument('--smoke',action='store_true')
    a=p.parse_args();evaluate_all(a.data,a.out,a.split,None if a.variant=='all' else [a.variant],a.smoke)
