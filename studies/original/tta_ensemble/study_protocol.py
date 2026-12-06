"""Predeclare all four methods. Validation is default; test needs a frozen protocol."""
from pathlib import Path
import copy
from common import ROOT,read_json,write_json,digest,sha,clean_json
from inputs import provision,verify_inputs
from data_checks import metadata,verify_data
from runtime import configure,environment
from study_utils import METHODS,COMPONENTS,source_hashes,guard_paths

def create(data,trained,out,precision='bf16',device='cuda',save_probabilities=False,smoke=False,memory_budget_gib=8.):
    data,trained,out=guard_paths(data,trained,out)
    if device=='cpu' and not smoke:raise ValueError('CPU execution is only for --stage smoke. Use CUDA for the real comparison.')
    out.mkdir(parents=True,exist_ok=True)
    inputs=provision(trained,out)
    hashes,split,_=metadata(data)
    if hashes!=inputs['metadata_hashes']:raise ValueError('Prepared data export differs from the one used to train these checkpoints.')
    c=copy.deepcopy(inputs['training_settings']);c['precision']=precision;c['numerical']['gpu_memory_cap_gib']=float(memory_budget_gib)
    configure(c,device)
    contract=environment(device)
    protocol=dict(version=2,methods=METHODS,components=COMPONENTS,inputs=inputs['models'],metadata_hashes=hashes,
                  training_data_policy='No augmentation;exclude0090/0169;173 train/25val/50test;retain supplied empty masks.',precision=precision,environment=contract,source_hashes=source_hashes(),evaluation=c['evaluation'],
                  val_ids=split['val'],test_ids=split['test'],save_probabilities=bool(save_probabilities),smoke=bool(smoke),
                  aggregation='For each restored grid: sigmoid(member foreground-minus-background blended logits), equal-weight probability mean, threshold >0.5. Baseline uses margin>0 exactly.',
                  native_mapping='Each restored prepared-grid member margin is linearly remapped to the native reference grid BEFORE sigmoid and averaging; outside margin=-20.',
                  flip='First prepared acquisition axis, reviewed approximation to anatomical left-right. Entire volume and both channels; inverse flip BEFORE any averaging.',
                  selection='All four inference recipes fixed in advance; native Dice primary, lesion F1 and small-lesion recall secondary. No search over ensemble weights or thresholds.',
                  test_history='These50 patients were evaluated previously. Subsequent results are secondary follow-up results, not a pristine first test.',
                  device=device,training_performed=False,memory_budget_gib=float(memory_budget_gib))
    protocol=clean_json(protocol)
    protocol['evaluation']['test_time_augmentation']='Per recipe; see components and methods'
    protocol['evaluation']['threshold']='Equal-weight mean foreground probability >0.5; baseline margin>0 exactly'
    protocol['signature']=digest(protocol)
    path=out/'STUDY_PROTOCOL.json'
    if path.exists() and read_json(path)!=protocol:
        raise ValueError('Existing inference study differs in checkpoints/source/precision/GPU/software/output options. Restore them or use a NEW --out folder.')
    write_json(path,protocol)
    # Preserve the exact inference source alongside results, without copying input MRI.
    for src in ROOT.rglob('*'):
        if not src.is_file() or '__pycache__' in src.parts or src.suffix=='.pyc':continue
        dest=out/'source_snapshot'/src.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():
            import shutil
            shutil.copyfile(src,dest)
    return protocol,c

def verify_partition(data,out,protocol,partition):
    if partition not in ['val','test']:raise ValueError('Unsupported partition.')
    record=verify_data(data,(partition,))
    if record['metadata_hashes']!=protocol['metadata_hashes']:raise ValueError('Changed data export.')
    if record['ids']!=protocol[partition+'_ids']:raise ValueError('Changed patient membership.')
    write_json(Path(out)/'verification'/(partition+'.json'),record)
    return record

def freeze(out,protocol):
    out=Path(out)
    if protocol['smoke']:raise ValueError('Smoke cannot unlock test evaluation.')
    complete=read_json(out/'evaluations/val/COMPLETE.json')
    if complete['study_signature']!=protocol['signature'] or len(complete['ids'])!=25:
        raise ValueError('Complete matching25-patient validation first.')
    from study_utils import existing_receipt
    for method in METHODS:
        folder=out/'evaluations/val'/method
        record=read_json(folder/'COMPLETE.json')
        existing_receipt(folder,folder/'COMPLETE.json',record['identity'])
    verify_inputs(out/'inputs')
    frozen=dict(study_signature=protocol['signature'],methods=METHODS,ids=protocol['test_ids'],
                checkpoint_hashes={m:v['checkpoint_sha256'] for m,v in protocol['inputs'].items()},
                validation_complete_sha256=sha(out/'evaluations/val/COMPLETE.json'),
                note='All four fixed recipes evaluated. No test-based threshold/weight/postprocessing selection. Test patients were examined previously; disclose this.')
    path=out/'FROZEN_TEST_PROTOCOL.json'
    if path.exists() and read_json(path)!=frozen:raise ValueError('Existing frozen protocol differs.')
    write_json(path,frozen)
    print('Frozen all four methods before this follow-up test inference. No test arrays opened by freeze.',flush=True)
    return frozen
