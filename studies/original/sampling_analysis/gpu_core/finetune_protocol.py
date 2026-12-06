"""Freeze training conditions before training and selected checkpoints before test."""
from pathlib import Path
import copy
import shutil
from common import ROOT, read_json, write_json, digest, sha, clean_json
from inputs import provision, verify_inputs
from data_checks import metadata, verify_data
from runtime import configure, environment
from finetune_utils import ARMS, METHODS, source_hashes, checkpoint_path, existing_receipt


def create(data, trained, out, precision='bf16', memory_gib=12., smoke=False, seed=2026):
    out = Path(out); inputs = provision(trained, out)
    hashes, split, _ = metadata(data)
    if hashes != inputs['metadata_hashes']:
        raise ValueError('Use the exact prepared-data export that trained this checkpoint.')
    config = copy.deepcopy(inputs['training_settings']); config['precision'] = precision;config['numerical']['gpu_memory_cap_gib']=float(memory_gib)
    config['numerical']['forward_fp32_retry']=False
    config['loss'].update(kind='dice_ce',alpha_fp=.4,beta_fn=.6)
    configure(config)
    config['optimizer_steps'] = 2 if smoke else 3000
    config['validation_interval'] = 2 if smoke else 1000
    config['checkpoint_interval'] = 1 if smoke else 100
    reference=read_json(ROOT/'checkpoint_reference.json')['L_DWI_ADC']
    active=[cid for cid in split['train'] if cid not in reference['excluded_train_ids']]
    if active!=reference['training_ids'] or len(active)!=173:raise ValueError('Expected exact 173 active training records.')
    if config['sampling']['augmentation_enabled'] is not False or config['data_policy']['keep_duplicates'] is not False:raise ValueError('No augmentation / no duplicate policy required.')
    protocol = dict(version=2, arms=ARMS, baseline=inputs['models']['L_DWI_ADC'],
        original_training_settings=inputs['training_settings'], config=config,
        metadata_hashes=hashes, train_ids=active, original_train_ids=split['train'],
        excluded_train_ids=reference['excluded_train_ids'], resolved_sampling_weights=reference['resolved_sampling_weights'], val_ids=split['val'][:1] if smoke else split['val'],
        test_ids=split['test'], seed=int(seed), sampler_start_counter=reference['sampler_start_counter'],
        optimizer_initialization='Fresh AdamW, no imported optimizer/moments/scheduler/scaler in every arm.',
        dropout_location='No added dropout in any arm.',
        checkpoint_selection='Highest prepared-grid mean validation Dice among step0,1000,2000,3000; first wins ties. No early stopping.',
        condition_selection='Highest native-grid validation Dice of the five fixed selected models, baseline wins ties by declared order.',
        primary_grid='native', inference='96-cubed Gaussian 50% overlap; logit margin >0; native continuous logit remapping before threshold; no TTA or postprocessing.',
        comparisons=['S1-S0 sampling', 'S2-S0 loss', 'S3-S2 sampling with Tversky', 'S3-S1 loss with component sampling', '(S3-S2)-(S1-S0) interaction'],
        interpretation='Two sampling seeds, separately recorded 3000-update screening branches from a previously selected best checkpoint; not four new from-scratch45k runs. No optimizer-state continuation claim.',
        test_history='These50 test patients have been examined previously. This is follow-up evaluation, not a pristine first test.',
        environment=environment(), source_hashes=source_hashes(), memory_gib=float(memory_gib), smoke=bool(smoke))
    protocol = clean_json(protocol); protocol['signature'] = digest(protocol)
    path = out/'STUDY_PROTOCOL.json'
    if path.exists() and read_json(path) != protocol:
        raise ValueError('Study settings/source/data/GPU/software differ. Restore them or use a NEW output folder.')
    write_json(path, protocol)
    write_json(out/'effective_split.json',dict(train=active,val=split['val'],test=split['test'],excluded_train=reference['excluded_train_ids']))
    write_json(out/'ACTIVE_DATA_POLICY.json',dict(augmentation=False,duplicate_policy='exclude both 0090 and 0169 from training only',n_train=173,keep_empty_masks=True,sampling_weights=reference['resolved_sampling_weights'],original_prepared_data_unchanged=True))
    for src in ROOT.rglob('*'):
        if not src.is_file() or '__pycache__' in src.parts or src.suffix == '.pyc': continue
        dest = out/'source_snapshot'/src.relative_to(ROOT); dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists(): shutil.copyfile(src, dest)
    return protocol


def verify_partition(data, out, protocol, partition):
    partitions = ('train', 'val') if partition == 'train_val' else (partition,)
    record = verify_data(data, partitions)
    if record['metadata_hashes'] != protocol['metadata_hashes']:
        raise ValueError('Changed prepared metadata.')
    write_json(Path(out)/'verification'/(partition+'.json'), record)
    return record


def check_completed(out, protocol, arm, require_last=True):
    folder = Path(out)/'runs'/arm; done = read_json(folder/'completed.json')
    if done['study_signature'] != protocol['signature'] or done['steps'] != protocol['config']['optimizer_steps']:
        raise ValueError('Incomplete or incompatible fine-tuning run: '+arm)
    for name, key in [('best.pt', 'best_sha256'), ('last.pt', 'last_sha256'), ('sample_log.csv','sample_log_sha256')]:
        if name=='last.pt' and not require_last:continue
        if sha(folder/name) != done[key]: raise ValueError('Changed '+arm+'/'+name)
    for name,expected in done.get('validation_artifact_hashes',{}).items():
        if sha(folder/name)!=expected:raise ValueError('Changed validation artifact: '+arm+'/'+name)
    return done


def freeze(out, protocol):
    import pandas as pd
    out = Path(out)
    if protocol['smoke']: raise ValueError('Technical smoke cannot unlock test.')
    verify_inputs(out/'inputs')
    for arm in ARMS: check_completed(out, protocol, arm)
    for method in METHODS:
        folder = out/'evaluations/val'/method; complete = read_json(folder/'COMPLETE.json')
        if complete['identity']['study_signature'] != protocol['signature'] or len(complete['identity']['ids']) != 25:
            raise ValueError('Complete matching25-patient validation first.')
        existing_receipt(folder, folder/'COMPLETE.json', complete['identity'])
        for path in (folder/'case_records').glob('*.json'):
            saved=read_json(path);existing_receipt(folder,path,saved['identity'])
    df = pd.read_csv(out/'evaluations/val/comparison/method_summary.csv')
    scores = df[df.grid.eq('native')].set_index('method').dice
    winner = max(METHODS, key=lambda m: float(scores.loc[m]))
    obj = dict(study_signature=protocol['signature'], selected_method=winner,
        selection_rule=protocol['condition_selection'], validation_native_dice={m: float(scores.loc[m]) for m in METHODS},
        checkpoints={m: sha(checkpoint_path(out, m)) for m in METHODS}, ids=protocol['test_ids'],
        validation_summary_sha256=sha(out/'evaluations/val/comparison/method_summary.csv'),
        note='All five fixed models evaluated on test for comparison; winner chosen using validation only. Prior test exposure disclosed.')
    path = out/'FROZEN_TEST_PROTOCOL.json'
    if path.exists() and read_json(path) != obj: raise ValueError('Frozen protocol changed.')
    write_json(path, obj); print('Frozen before follow-up test. Validation-selected method:', winner, flush=True)
    return obj
