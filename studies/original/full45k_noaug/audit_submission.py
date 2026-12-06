"""Fail visibly if any required final output, 45k budget or 50-case measurement is missing."""
import argparse
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from common import ROOT,VARIANTS,read_json,write_json,sha,code_hashes,torch_load,verify_artifacts

def audit(out,strict=False):
    out=Path(out);checks=[]
    def check(name,fn):
        try:
            detail=fn();checks.append(dict(requirement=name,status='pass',detail=detail or 'verified'))
        except Exception as e:checks.append(dict(requirement=name,status='missing_or_invalid',detail=f'{type(e).__name__}: {e}'))
    def authors():
        team=read_json(ROOT/'team.json');names=team['authors']
        if not 1<=len(names)<=3 or any(not n.strip() or 'FILL_' in n or 'TODO' in n for n in names):raise ValueError('Fill actual team names in team.json (maximum three members), then regenerate report/presentation.')
        return ', '.join(names)
    check('Actual team names and group size',authors)
    def source():
        snap=out/'source_snapshot';expected=read_json(snap/'SOURCE_HASHES.json')
        if expected!=code_hashes():raise ValueError('Current source/configuration differs from training snapshot.')
        for name,value in expected.items():
            if sha(snap/name)!=value:raise ValueError('Incomplete source snapshot: '+name)
        for n in ['environment.yml','requirements.txt','prepare_data.py','train.py','reference_split.json','reference_weights.json','infer.py','START_HERE.md','docs/REQUIREMENTS_MATRIX.md']:
            if not (snap/n).is_file():raise FileNotFoundError(n)
        return 'Complete source/configuration/environment/preprocessing/training/inference files and fixed split present.'
    check('Complete GitHub-format software and reproducibility files',source)
    def preflight():
        r=read_json(out/'GPU_PREFLIGHT.json')
        if r['status']!='pass' or len(r['models'])!=4 or not r['environment'].get('gpu'):raise ValueError('Real four-model GPU preflight is missing.')
        return r['environment']['gpu']+' | '+r['precision']
    check('Real-data four-model GPU preflight',preflight)
    def active_policy():
        from common import digest,DUPLICATES
        policy=read_json(out/'ACTIVE_DATA_POLICY.json');effective=read_json(out/'effective_split.json');original=read_json(ROOT/'reference_split.json')
        if policy['signature']!=digest({k:v for k,v in policy.items() if k!='signature'}):raise ValueError('Active policy signature changed.')
        if policy['train']!=[c for c in original['train'] if c not in DUPLICATES] or policy['excluded_train']!=DUPLICATES or policy['augmentation_enabled']:raise ValueError('Wrong active training policy.')
        if policy['val']!=original['val'] or policy['test']!=original['test']:raise ValueError('Validation/test membership changed.')
        if effective!={k:policy[k] for k in ['train','val','test','excluded_train']}:raise ValueError('Effective split differs from policy.')
        if policy['training_sampling_weights']!={c:1. for c in policy['train']}:raise ValueError('Active weights must be 1.')
        return '173 active training,25 validation,50 test; both duplicates excluded; augmentation OFF; originals preserved.'
    check('Explicit active split, exclusions and no-augmentation policy',active_policy)
    for variant in VARIANTS:
        def training(v=variant):
            folder=out/'runs'/v;done=read_json(folder/'completed.json');cfg=read_json(folder/'config.json');log=pd.read_csv(folder/'training_loss.csv')
            if done['smoke'] or done['successful_optimizer_steps']!=45000 or len(log)!=45000 or not np.array_equal(log.step.to_numpy(),np.arange(1,45001)):raise ValueError('Need all 45,000 logged successful optimizer updates.')
            if not np.isfinite(log.loss).all() or not np.isfinite(log.seconds).all() or (log.seconds<=0).any():raise ValueError('Invalid loss/timing log.')
            if cfg['environment']['device']!='cuda' or cfg['settings']['precision'] not in ['bf16','fp16']:raise ValueError('Required CUDA mixed precision missing.')
            if len(cfg['train_ids'])!=173 or len(cfg['validation_ids'])!=25 or cfg['test_evaluated']:raise ValueError('Incorrect split/data policy.')
            from training_policy import assert_run_policy
            assert_run_policy(cfg,log_path=folder/'sample_log.csv')
            if sha(folder/'best.pt')!=done['best_checkpoint_sha256']:raise ValueError('Best checkpoint changed.')
            payload=torch_load(folder/'best.pt')
            if payload['variant']!=v or payload['step']!=done['best_step'] or payload['signature']!=cfg['signature']:raise ValueError('Checkpoint identity/selection mismatch.')
            history=pd.read_csv(folder/'validation_history.csv')
            if not np.array_equal(history.step.to_numpy(),np.arange(500,45001,500)):raise ValueError('Required fixed validation cadence incomplete.')
            if not np.isclose(history.prepared_dice.max(),done['best_prepared_dice']):raise ValueError('Checkpoint not selected by maximum validation Dice.')
            if history.loc[history.prepared_dice.idxmax(),'step']!=done['best_step']:raise ValueError('Best-step selection changed.')
            if 'fp32_retry_microbatches' not in done or 'fp32_retry_microbatches' not in log or int(log.fp32_retry_microbatches.sum())!=done['fp32_retry_microbatches_successful_updates']:raise ValueError('Numerical fallback measurement missing/inconsistent.')
            if done['training_peak_allocated_gib']<=0 or done['training_active_wall_seconds']<=0:raise ValueError('Training efficiency log missing.')
            if not (folder/'environment.txt').read_text().strip():raise ValueError('Actual installed environment missing.')
            return dict(steps=45000,best_step=done['best_step'],parameters=cfg['parameters'],precision=cfg['settings']['precision'])
        check(variant+': full training, configuration, environment, checkpoints and learning history',training)
    def matched_patches():
        hashes={read_json(out/'runs'/v/'completed.json')['sample_log_sha256'] for v in VARIANTS}
        if len(hashes)!=1:raise ValueError('The four models did not see identical ordered patient/patch streams.')
        for v in VARIANTS:
            if sha(out/'runs'/v/'sample_log.csv') not in hashes:raise ValueError('Changed sample log.')
        return 'Four matching90,000-patch sample logs; both records excluded and all transforms identity.'
    check('Identical ordered training patches across all four models',matched_patches)
    def frozen():
        r=read_json(out/'FROZEN_TEST_PROTOCOL.json');p=read_json(out/'evaluations/test/protocol.json')
        if r['ids']!=read_json(ROOT/'reference_split.json')['test'] or p['ids']!=r['ids'] or p['test_protocol_signature']!=r['signature'] or p['smoke']:raise ValueError('Final held-out protocol is missing/mismatched.')
        if r['source_hashes']!=code_hashes():raise ValueError('Source changed after test freeze.')
        for variant in VARIANTS:
            if r['checkpoints'][variant]['sha256']!=sha(out/'runs'/variant/'best.pt'):raise ValueError('Checkpoint changed after test freeze.')
        return '50 fixed test patients; all four checkpoints/settings frozen.'
    check('Frozen 50-patient final-test protocol',frozen)
    required=['dice','lesion_f1','avd_ml','ald','hd95_mm','inference_seconds','gpu_peak_allocated_gib','gpu_peak_reserved_gib','network_inference_seconds','native_postprocess_seconds','network_windows','inference_fp32_retry_windows']
    for variant in VARIANTS:
        for split,n in [('val',25),('test',50)]:
            def evaluation(v=variant,s=split,ncase=n):
                folder=out/'evaluations'/s/v;r=read_json(folder/'COMPLETE.json');expected=read_json(ROOT/'reference_split.json')[s]
                if r['smoke'] or r['ids']!=expected or r['checkpoint_sha256']!=sha(out/'runs'/v/'best.pt'):raise ValueError('Wrong checkpoint/patients or a smoke result.')
                verify_artifacts(folder,r['artifact_hashes'])
                for grid in ['prepared','native']:
                    df=pd.read_csv(folder/f'{grid}_per_case.csv')
                    if len(df)!=ncase or set(df.case_id)!=set(expected) or df.case_id.duplicated().any():raise ValueError('Incomplete case coverage: '+grid)
                    if not set(required)<=set(df):raise ValueError('Required metric columns missing.')
                    for metric in [k for k in required if k!='hd95_mm']:
                        if not np.isfinite(df[metric]).all():raise ValueError('Missing/nonfinite metric '+metric)
                    if not np.array_equal(df.hd95_mm.isna(),df.hd95_status.eq('one_empty')):raise ValueError('Undefined HD95 handling inconsistent.')
                    if not (df.inference_seconds>0).all() or not (df.gpu_peak_allocated_gib>0).all():raise ValueError('Real synchronized GPU efficiency measurement missing.')
                    for cid in expected:
                        if not (folder/'predictions'/f'{cid}_{grid}_prediction.nii.gz').is_file():raise FileNotFoundError('Prediction missing: '+cid)
                        if not (folder/'overlays'/f'{cid}.png').is_file():raise FileNotFoundError('Overlay missing: '+cid)
                    if not (folder/f'{grid}_per_lesion.csv').is_file():raise FileNotFoundError('Per-lesion results missing.')
                profile=read_json(folder/'efficiency_profile.json');channels=1 if v=='L_DWI' else 2
                if profile['parameters']!=r['parameters'] or profile['input_shape']!=[1,channels,96,96,96]:raise ValueError('Parameter/FLOP shape mismatch.')
                for metric in ['convolution_gmacs','convolution_only_gflops_fma2','arithmetic_gflops_fma2','fvcore_gflops_fma1']:
                    if not profile.get(metric,0)>0:raise ValueError('Missing FLOP measurement: '+metric)
                if profile['arithmetic_unsupported_ops']:raise ValueError('Uncounted operators in declared analytic FLOP model.')
                if not isinstance(profile['fvcore_unsupported_ops'],dict):raise ValueError('fvcore scope not disclosed.')
                return dict(n_cases=ncase,both_grids=True,metrics=required,predictions=True,overlays=True,parameters=r['parameters'])
            check(variant+': '+split+' metrics, per-case outputs, HD95, FLOPs, timing, memory and overlays',evaluation)
    def comparisons():
        folder=out/'evaluations/test/comparison';df=pd.read_csv(folder/'model_summary.csv');pairs=pd.read_csv(folder/'paired_differences.csv')
        if len(df)!=8 or set(df.model)!=set(VARIANTS) or set(df.n_cases)!={50}:raise ValueError('Incomplete four-model/both-grid comparison.')
        for _,row in df.iterrows():
            cases=pd.read_csv(out/'evaluations/test'/row.model/f'{row.grid}_per_case.csv')
            for metric in ['dice','lesion_f1','avd_ml','ald','hd95_mm']:
                if not np.isclose(row[metric],cases[metric].mean(),equal_nan=True):raise ValueError('Comparison average differs from patient records: '+metric)
        if len(pairs)!=120:raise ValueError('All six pairwise comparisons and ten metrics on both grids required.')
        pd.read_csv(folder/'decoder_small_infarct_paired.csv');pd.read_csv(folder/'cohort_metrics.csv');pd.read_csv(folder/'lesion_size_recall.csv')
        gallery=read_json(folder/'reference_cohorts.json')['selected_gallery_cases']
        for group in ['small_infarct_total_le_1ml','multifocal','large_total_gt10ml']:
            if group not in gallery:raise ValueError('No reference-selected example for '+group+'; document genuine cohort absence rather than fabricate an image.')
        if not (folder/'REPORT.html').is_file() or not (folder/'QUALITATIVE_GALLERY.md').is_file():raise FileNotFoundError('Comparison/gallery report missing.')
        return 'All four models, required ablations, small-infarct F1, size recall, per-case tables and three qualitative categories.'
    check('Required comparisons and small/multifocal/large qualitative evidence',comparisons)
    def report():
        from pypdf import PdfReader
        folder=out/'submission_materials/report';status=read_json(folder/'REPORT_STATUS.json')
        if not status['compiled'] or len(PdfReader(folder/'report.pdf').pages)!=8 or status['pdf_sha256']!=sha(folder/'report.pdf'):raise ValueError('Need the compiled eight-page IEEE PDF and its exact source.')
        if status['team']!=read_json(ROOT/'team.json'):raise ValueError('Report author metadata changed; regenerate it.')
        if status['source_tex_sha256']!=sha(folder/'report.tex'):raise ValueError('Edited report source has not been recompiled. Run finalize_report.py.')
        if status['comparison_sha256']!=sha(out/'evaluations/test/comparison/model_summary.csv') or status['small_cohort_paired_sha256']!=sha(out/'evaluations/test/comparison/decoder_small_infarct_paired.csv'):raise ValueError('Report is stale relative to final result tables.')
        if not (folder/'report.tex').is_file() or not (folder/'IEEEtran.cls').is_file():raise ValueError('IEEE source/class missing.')
        return 'Eight-page IEEEtran PDF and editable LaTeX source.'
    check('Final eight-page IEEE-format report',report)
    def presentation():
        folder=out/'submission_materials';status=read_json(folder/'presentation_status.json');path=folder/'final_presentation.pptx'
        if status['sha256']!=sha(path) or status['slides']<5 or not status['speaker_notes']:raise ValueError('Presentation or speaker notes missing.')
        if status['team']!=read_json(ROOT/'team.json'):raise ValueError('Presentation authors changed; regenerate it.')
        with zipfile.ZipFile(path) as z:
            if len([n for n in z.namelist() if n.startswith('ppt/slides/slide') and n.endswith('.xml')])!=status['slides']:raise ValueError('Corrupt presentation.')
        return str(status['slides'])+' final slides with speaker notes.'
    check('Final presentation',presentation)
    def video():
        folder=out/'submission_materials';status=read_json(folder/'demo_status.json');path=folder/'demonstration.mp4'
        if status['sha256']!=sha(path) or path.stat().st_size<10000 or status['duration_seconds']<=0:raise ValueError('Actual results demonstration video missing.')
        return str(status['duration_seconds'])+' seconds of metrics and same-case overlays.'
    check('Demonstration video',video)
    ready=all(c['status']=='pass' for c in checks);result=dict(submission_ready=ready,exact_original_assignment_protocol=False,experiment='no_augmentation_exclude_both_duplicates',assignment_deviations=['augmentation disabled','173 active training records after excluding both duplicates'],checks=checks,
        note='File/protocol completeness and integrity check. Review scientific writing, authorship, interpretation and instructor-specific presentation expectations before submitting.')
    write_json(out/'SUBMISSION_AUDIT.json',result)
    for row in checks:print(('PASS ' if row['status']=='pass' else 'MISSING/INVALID ')+row['requirement']+' | '+str(row['detail']))
    if strict and not ready:raise RuntimeError('Submission is incomplete. See SUBMISSION_AUDIT.json; no ready status or final package is granted.')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--strict',action='store_true');a=p.parse_args();audit(a.out,a.strict)
