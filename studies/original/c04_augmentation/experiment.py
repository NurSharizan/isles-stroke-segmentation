"""Scientific matching, immutable source/data identities and validation/test gate."""
from pathlib import Path
import copy,hashlib,shutil
import numpy as np
from common import ROOT,settings,read_json,write_json,sha,digest,code_hashes,torch_load,artifact_hashes,verify_artifacts
from runtime import environment,numerical_contract
from data_checks import metadata,verify_data
from training_policy import effective_partition

BASELINE_SHA='efb23aebc321b2c2144e1e46a97aee348d75d157244d053e053c6f286333bc5d'
VARIANT='L_DWI_ADC'

def state_fingerprint(model):
    h=hashlib.sha256()
    for name,tensor in sorted(model.state_dict().items()):
        a=tensor.detach().cpu().contiguous().numpy();h.update(name.encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()

def compare_configuration(c):
    ref=read_json(ROOT/'baseline_reference/config.json');old=copy.deepcopy(ref['settings']);new=copy.deepcopy(c)
    # Explicit intervention and bookkeeping/guard changes; all effective training arithmetic remains BF16.
    expected_changes=['sampling.augmentation_enabled','augmentation','experiment','assignment_deviations',
        'numerical.forward_fp32_retry','numerical.arithmetic_policy']
    for obj in [old,new]:
        obj.pop('augmentation',None);obj.pop('experiment',None);obj.pop('assignment_deviations',None)
        obj['sampling'].pop('augmentation_enabled',None)
        obj['numerical'].pop('forward_fp32_retry',None);obj['numerical'].pop('arithmetic_policy',None)
    if old!=new:raise ValueError('A matched setting other than augmentation or declared guard/bookkeeping changed.')
    core=['augment.py','models.py','objective.py','engine.py','metrics.py','m_adapter.py','arithmetic_profile.py']
    core+=list(n for n in ref['source_hashes']if n.startswith('third_party/')and n.endswith('.py'))
    mismatched=[n for n in core if sha(ROOT/n)!=ref['source_hashes'][n]]
    if mismatched:raise ValueError('Baseline architecture/loss/evaluation/sampler implementation changed: '+str(mismatched))
    if sha(ROOT/'baseline_reference/best.pt')!=BASELINE_SHA:raise ValueError('Wrong noaug/nodup control checkpoint.')
    done=read_json(ROOT/'baseline_reference/completed.json')
    if done['successful_optimizer_steps']!=45000 or done['fp32_retry_microbatches']or done['skipped_updates']:raise ValueError('Control was not a finite45k BF16 run.')
    return dict(intervention='Original augmentation ON instead of OFF; duplicates excluded and empties retained in both.',
        matched_settings=True,matching_core_hashes=True,explicit_changes=expected_changes,
        numerical_guard='Control permitted counted FP32 retry but used ZERO; C04 stops instead of retrying. No actual FP16 or FP32-forward training is introduced.',
        checkpoint_selection='Same maximum prepared-grid mean validation Dice every500 successful updates; earliest tie wins.',
        primary_reporting_grid='native',independent_training_seeds=1,seed=c['seed'])

def runtime_comparison(allow=False):
    current=numerical_contract(environment());old=read_json(ROOT/'baseline_reference/config.json')['environment']
    keys=['python','torch','monai','numpy','cuda','cudnn','device','torch_num_threads','gpu','compute_capability','nvidia_driver']
    differences={k:dict(baseline=old.get(k),current=current.get(k))for k in keys if old.get(k)!=current.get(k)}
    for k,v in old.get('dependencies',{}).items():
        if current.get('dependencies',{}).get(k)!=v:differences['dependency:'+k]=dict(baseline=v,current=current.get('dependencies',{}).get(k))
    if differences and not allow:raise ValueError('Runtime differs from the control. Use the same working RTX5060Ti environment. See runtime_comparison.json; allow_runtime_difference=true explicitly records a confounded supplementary comparison.')
    return dict(matches=not differences,differences=differences,allow_runtime_difference=bool(allow),environment=current)

def create(data,out,allow_runtime_difference=False,smoke=False):
    data=Path(data).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    c=settings();matching=compare_configuration(c)
    # Metadata and train/val arrays only. Test annotations are not opened here.
    hashes,split,_=metadata(data)
    if hashes!=read_json(ROOT/'baseline_reference/config.json')['metadata_hashes']:raise ValueError('Use the exact original prepared export; do not regenerate inputs for this comparison.')
    current=numerical_contract(environment());old=read_json(ROOT/'baseline_reference/config.json')['environment']
    write_json(out/'runtime_comparison.json',dict(baseline=old,current=current))
    runtime=runtime_comparison(allow_runtime_difference);write_json(out/'runtime_comparison.json',runtime)
    p=dict(version=1,settings=c,matching=matching,environment=current,metadata_hashes=hashes,source_hashes=code_hashes(),
        baseline_checkpoint_sha256=BASELINE_SHA,split=split,active_data_policy=effective_partition(data),smoke=bool(smoke),
        runtime_difference_allowed=bool(allow_runtime_difference),test_history='Same50 test patients previously examined. Exploratory follow-up, not pristine external confirmation.',
        evaluation_choices_frozen=True)
    p['signature']=digest(p);path=out/'STUDY_PROTOCOL.json'
    if path.exists()and read_json(path)!=p:raise ValueError('Study source/data/settings/runtime changed. Restore matching setup or use a new output.')
    write_json(path,p)
    for f in ROOT.rglob('*'):
        if not f.is_file()or '__pycache__'in f.parts or f.suffix=='.pyc'or f.name=='paths.json':continue
        dest=out/'source_snapshot'/f.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copyfile(f,dest)
    return p

def load(out):
    p=read_json(Path(out)/'STUDY_PROTOCOL.json')
    if p['signature']!=digest({k:v for k,v in p.items()if k!='signature'})or p['source_hashes']!=code_hashes():raise ValueError('Study protocol/source changed.')
    compare_configuration(settings())
    return p

def freeze(out):
    out=Path(out);p=load(out)
    if p['smoke']:raise ValueError('Technical smoke cannot unlock test.')
    run=out/'runs'/VARIANT;done=read_json(run/'completed.json')
    if done['smoke']or done['successful_optimizer_steps']!=45000 or done['skipped_updates']or done['fp32_retry_microbatches']:raise ValueError('Complete finite45k BF16 run required.')
    from audit import training_audit
    training_audit(out)
    if sha(run/'best.pt')!=done['best_checkpoint_sha256']:raise ValueError('Selected training checkpoint changed.')
    weights=torch_load(run/'best.pt')
    if weights['step']!=done['best_step']or weights['config']['validation_ids']!=p['split']['val']:raise ValueError('Wrong validation-selected weights.')
    candidates={};receipts={}
    for name in ['C03_noaug','C04_aug']:
        folder=out/'evaluations/val'/name;r=read_json(folder/'COMPLETE.json');verify_artifacts(folder,r['files'])
        if r['study_signature']!=p['signature']or r['ids']!=p['split']['val']:raise ValueError('Complete same25-patient validation required.')
        candidates[name]=r['summary']['prepared']['dice'];receipts[name]=sha(folder/'COMPLETE.json')
    if read_json(out/'evaluations/val/control_reproduction.json')['review_required']:raise ValueError('Resolve control drift first.')
    selected='C04_aug'if candidates['C04_aug']>candidates['C03_noaug']else'C03_noaug'
    f=dict(study_signature=p['signature'],checkpoints={'C03_noaug':BASELINE_SHA,'C04_aug':sha(run/'best.pt')},
        methods=['C03_noaug','C04_aug'],ids=p['split']['test'],selection_rule='Maximum prepared validation Dice; control wins ties. Both prespecified methods are tested.',
        selected_method=selected,validation_prepared_dice=candidates,validation_receipts=receipts,precision='bf16',
        threshold='foreground-background logit margin >0',tta=False,component_removal=False,test_history=p['test_history'])
    path=out/'FROZEN_TEST_PROTOCOL.json'
    if path.exists()and read_json(path)!=f:raise ValueError('Frozen checkpoint/evaluation choices changed.')
    write_json(path,f);return f
