"""Submission-artifact and scientific protocol checks; never fabricates missing results."""
import csv,json
from pathlib import Path
from common import read_json,write_json,sha,torch_load,verify_artifacts
from experiment import load,freeze,VARIANT
from training_policy import assert_run_policy

def training_audit(out):
    out=Path(out);run=out/'runs'/VARIANT;c=read_json(run/'config.json');done=read_json(run/'completed.json')
    if done['smoke']or done['successful_optimizer_steps']!=45000 or done['attempted_updates']!=45000 or done['skipped_updates']or done['fp32_retry_microbatches']:raise ValueError('Need45k finite BF16 successful updates without skips/fallback.')
    if sha(run/'sample_log.csv')!=done['sample_log_sha256']:raise ValueError('Patch log changed.')
    policy=assert_run_policy(c,run/'sample_log.csv')
    for name,key in [('best.pt','best_checkpoint_sha256'),('last.pt','last_checkpoint_sha256')]:
        if sha(run/name)!=done[key]:raise ValueError('Trained checkpoint changed: '+name)
    best=torch_load(run/'best.pt');last=torch_load(run/'last.pt')
    if best['step']!=done['best_step']or last['state']['step']!=45000 or last['sampler_counter']!=90000:raise ValueError('Checkpoint budget inconsistent.')
    with(run/'training_loss.csv').open(encoding='utf-8',newline='')as f:
        logs=list(csv.DictReader(f))
    if [int(r['step'])for r in logs]!=list(range(1,45001)):raise ValueError('Incomplete optimizer-update log.')
    expected=[]
    for step in range(500,45001,500):
        summary=read_json(run/'validation'/f'step_{step}'/'summary.json');expected.append((step,summary['prepared']['dice']))
    winner=max(expected,key=lambda r:r[1])[0]
    if winner!=done['best_step']:raise ValueError('Best was not selected by the declared90-validation rule.')
    with(run/'validation_history.csv').open(encoding='utf-8',newline='')as f:
        raw=list(csv.reader(f));header=raw[0]
    if len(raw)!=91 or any(len(r)!=len(header)for r in raw):raise ValueError('Incomplete/shifted validation-history columns.')
    typed=list(csv.DictReader((run/'validation_history.csv').open(encoding='utf-8',newline='')))
    for row,(step,score)in zip(typed,expected):
        if int(row['step'])!=step or abs(float(row['prepared_dice'])-score)>1e-12:raise ValueError('History differs from original per-step summaries.')
    init=read_json(run/'INITIALIZATION.json')
    if not init['from_scratch']or init['baseline_weights_loaded']:raise ValueError('This must be from-scratch training, not fine-tuning.')
    result=dict(status='pass',augmentation_policy=policy,from_scratch=True,successful_updates=45000,validation_checkpoints=90,
        selected_step=winner,selection='maximum prepared mean Dice; earliest tie',zero_precision_fallback=True)
    write_json(out/'TRAINING_AUDIT.json',result);return result

def audit(out):
    out=Path(out);p=load(out);training=training_audit(out);frozen=freeze(out);required=[]
    for partition in ['val','test']:
        if not(out/'evaluations'/partition/'COMPLETE.json').exists():raise ValueError('Missing complete '+partition+' results.')
        for method in ['C03_noaug','C04_aug']:
            folder=out/'evaluations'/partition/method;r=read_json(folder/'COMPLETE.json');verify_artifacts(folder,r['files'])
            if r['ids']!=p['split'][partition]or r['study_signature']!=p['signature']:raise ValueError('Wrong evaluation cohort/provenance.')
            for grid in ['native','prepared']:
                with(folder/f'{grid}_per_case.csv').open(newline='',encoding='utf-8')as file:rows=list(csv.DictReader(file))
                if len(rows)!=len(p['split'][partition]):raise ValueError('Incomplete per-case metrics.')
                for row in rows:
                    for key in ['dice','lesion_f1','avd_ml','ald','hd95_mm','inference_seconds','gpu_peak_allocated_gib','gpu_peak_reserved_gib']:
                        if key not in row:raise ValueError('Missing metric: '+key)
                    required.append(folder/'predictions'/f'{row["case_id"]}_{grid}_prediction.nii.gz')
                    required.append(folder/'overlays'/f'{row["case_id"]}.png')
        for name in ['native_comparison.csv','paired_comparisons.csv','cohort_metrics.csv','lesion_size_recall.csv','patient_error_analysis.csv','empty_reference_sensitivity.csv','reference_cohorts.json']:required.append(out/'analysis'/partition/name)
    required += [out/'analysis'/n for n in ['REPORT.md','REPORT.html','learning_curves.png','efficiency_profile.json']]
    required += [out/'profiles/L_DWI_ADC.json',out/'source_snapshot/prepare_data.py',out/'source_snapshot/infer.py',out/'source_snapshot/requirements.txt',out/'source_snapshot/environment.yml',out/'source_snapshot/reference_split.json',out/'runs'/VARIANT/'environment.txt']
    missing=[str(f)for f in required if not f.is_file()]
    if missing:raise ValueError('Missing required artifacts: '+str(missing[:12]))
    profile=read_json(out/'profiles/L_DWI_ADC.json')
    if profile['parameters']>=2200000 or profile['arithmetic_unsupported_ops']:raise ValueError('Parameter/FLOP requirement failed.')
    result=dict(status='complete',scientific_scope='Supplementary matched single-model augmentation experiment; existing four-model studies supply main architecture/modality comparisons.',
        training=training,validation_selected_method=frozen['selected_method'],validation_patients=25,test_patients=50,
        deliverables={'report':'analysis/REPORT.html + REPORT.md','source':'source_snapshot/','environment':'runs/L_DWI_ADC/environment.txt + source_snapshot/environment.yml',
        'preprocessing':'source_snapshot/prepare_data.py + raw_audit.py (archival; reuse original prepared data)',
        'training':'source_snapshot/train.py + run_c04.py','fixed_split':'source_snapshot/reference_split.json + STUDY_PROTOCOL.json',
        'configs':'source_snapshot/configs/ + augmentation_config.json','checkpoints':'runs/L_DWI_ADC/best.pt + last.pt',
        'quantitative':'evaluations/ + analysis/','efficiency':'profiles/ + analysis/efficiency_profile.json','inference':'source_snapshot/infer.py; command in report'},
        caveats=['The same50 test patients were previously examined.','One training seed per policy.','Final report still needs team authors, integration and interpretation; audit verifies outputs, not a grade or clinical validity.'])
    write_json(out/'SUBMISSION_CHECKLIST.json',result);print('PASS: supplementary experiment deliverables complete.',flush=True);return result
