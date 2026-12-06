"""Validation first; no test data access until selection/provenance freeze."""
from pathlib import Path
import copy,shutil
from common import ROOT,read_json,write_json,sha,digest,torch_load,clean_json
from runtime import configure,environment,numerical_contract
from data_checks import metadata,verify_data
from study_utils import METHODS,RECIPES,COMPONENTS,BASELINE,source_hashes,guard_paths,existing

def validate_models(load_tensors=True):
    reference=read_json(ROOT/'checkpoint_reference.json');result={}
    for role in ['N','C']:
        ref=reference[role];path=ROOT/ref['filename']
        if sha(path)!=ref['sha256']:raise ValueError('Wrong/changed bundled checkpoint: '+role)
        if load_tensors:
            import torch
            p=torch_load(path)
            if p['variant']!='L_DWI_ADC':raise ValueError('Expected L DWI+ADC.')
            if role=='N'and p['step']!=33500:raise ValueError('Wrong N training step.')
            if role=='C'and(p['step']!=1000 or p['original_selected_step']!=28000 or p['condition']['dropout']!=.1):raise ValueError('Wrong augmented fine-tuned C checkpoint.')
            if not all(bool(torch.isfinite(t).all())for t in p['model'].values()):raise ValueError('Nonfinite model weights.')
            del p
        result[role]=copy.deepcopy(ref)
    return result

def create(data,out,memory_gib=8.,smoke=False):
    data,out=guard_paths(data,out);out.mkdir(parents=True,exist_ok=True)
    models=validate_models();hashes,split,_=metadata(data)
    if hashes!=read_json(ROOT/'checkpoint_reference.json')['metadata_hashes']:raise ValueError('Use the exact original prepared export for these checkpoints.')
    cfg=read_json(ROOT/'configs/common.json');cfg['precision']='bf16';cfg['numerical'].update(forward_fp32_retry=False,gpu_memory_cap_gib=float(memory_gib))
    cfg['evaluation']['test_time_augmentation']=True;cfg['evaluation']['threshold']='recipe foreground probability > fixed candidate threshold'
    configure(cfg);env=environment()
    p=dict(version=1,methods=METHODS,recipes=RECIPES,components=COMPONENTS,baseline=BASELINE,models=models,metadata_hashes=hashes,
        precision='bf16',loss_optimizer='No training; FP32 stored parameters. BF16 forward, FP32 blended logits, float64 probability decisions.',
        evaluation=cfg['evaluation'],val_ids=split['val'][:1]if smoke else split['val'],test_ids=split['test'],
        smoke=bool(smoke),memory_gib=float(memory_gib),environment=numerical_contract(env),source_hashes=source_hashes(),training_performed=False,
        aggregation='Restore flip, independently map each member continuous logit margin to native, then sigmoid and probability averaging. N_TTA=mean2; cross policy=mean(N_TTA,C_TTA).',
        threshold='Probability strictly greater than0.40,0.45,0.50,0.55,0.60; ties background; no component removal.',
        selection='Highest native validation Dice among candidates that do not worsen baseline lesionF1,HD95,HD95coverage,AVD,ALD,small-component micro recall, positive-patient Dice or empty-reference FP volume. Baseline wins ties; declared method order breaks remaining ties. Dice-only leader is secondary, not deployment selection.',
        test_history='These50 test patients have been examined previously. Follow-up exploratory testing; no test-based threshold/weight selection.',
        efficiency='Each recipe charged full standalone component inference, flip restoration and both-grid probability/remapping/threshold cost. Excludes disk/model I/O, warmup, metrics/plots. Components run sequentially; memory=max, network FLOPs=sum.')
    p=clean_json(p);p['signature']=digest(p)
    path=out/'STUDY_PROTOCOL.json'
    if path.exists()and read_json(path)!=p:raise ValueError('Source/data/model/GPU/software/config changed. Restore exact setup or use a new output.')
    write_json(path,p);write_json(out/'environment.json',env)
    for f in ROOT.rglob('*'):
        rel=f.relative_to(ROOT)
        if not f.is_file()or any(k in rel.parts for k in ['models','__pycache__'])or f.suffix=='.pyc':continue
        if f.name in ['paths.json']:continue
        dst=out/'source_snapshot'/rel;dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():shutil.copyfile(f,dst)
    return p,cfg

def load(out):
    p=read_json(Path(out)/'STUDY_PROTOCOL.json')
    if p['signature']!=digest({k:v for k,v in p.items()if k!='signature'}):raise ValueError('Study protocol contents/signature changed.')
    if p['source_hashes']!=source_hashes():raise ValueError('Source changed. Use matching source snapshot and bundled checkpoints.')
    validate_models(False)
    if p['precision']!='bf16':raise ValueError('BF16 protocol required.')
    return p

def verify_partition(data,out,p,partition):
    r=verify_data(data,(partition,))
    if r['metadata_hashes']!=p['metadata_hashes']:raise ValueError('Prepared metadata changed.')
    expected=read_json(ROOT/'reference_split.json')[partition]
    if r['ids']!=expected:raise ValueError('Wrong partition membership.')
    write_json(Path(out)/'verification'/f'{partition}.json',r);return r

def freeze(out,p):
    from selection import choose
    out=Path(out)
    if p['smoke']:raise ValueError('Technical smoke cannot unlock test.')
    reproduction=read_json(out/'evaluations/val/baseline_reproduction.json')
    if reproduction['review_required']:raise ValueError('Resolve control drift before freeze.')
    r=read_json(out/'evaluations/val/COMPLETE.json')
    if r['study_signature']!=p['signature']or len(r['ids'])!=25 or r['methods']!=list(METHODS):raise ValueError('All ten matching25-patient validation evaluations required.')
    identities={}
    for method in METHODS:
        folder=out/'evaluations/val'/method;complete=read_json(folder/'COMPLETE.json')
        existing(folder,folder/'COMPLETE.json',complete['identity'])
        if complete['identity']['study_signature']!=p['signature']or complete['identity']['ids']!=p['val_ids']:raise ValueError('Wrong validation provenance.')
        for file in (folder/'case_records').glob('*.json'):
            saved=read_json(file);existing(folder,file,saved['identity'])
        identities[method]=sha(folder/'COMPLETE.json')
    selection=choose(out/'evaluations/val',p['val_ids'])
    obj=dict(study_signature=p['signature'],selected_method=selection['selected_method'],selected_single_model_method=selection['selected_single_model_method'],dice_only_validation_leader=selection['dice_only_leader'],
        selection_rule=p['selection'],validation_records=selection['rows'],validation_artifact_sha256=identities,
        checkpoint_sha256={r:p['models'][r]['sha256']for r in ['N','C']},ids=p['test_ids'],methods=METHODS,precision='bf16',
        note='All10 fixed methods may be reported on test, but deployment recipe and threshold already selected on validation. Prior test exposure disclosed.')
    path=out/'FROZEN_TEST_PROTOCOL.json'
    if path.exists()and read_json(path)!=obj:raise ValueError('Frozen validation selection changed.')
    write_json(path,obj);return obj
