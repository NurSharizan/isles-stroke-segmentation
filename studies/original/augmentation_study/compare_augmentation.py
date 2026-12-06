"""Three-package comparison. No fabricated missing cells or test-based conclusions."""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from profiles import ROOT,profiles,DESCRIPTIONS
from augmentation_study import expected_core_hashes
sys.path.insert(0,str(ROOT/'core'))
from common import METRICS,LOWER_BETTER,read_json,write_json,write_csv,finite_mean

def markdown_table(frame):
    if frame.empty:return 'No completed runs yet.'
    def cell(v):
        if isinstance(v,(float,np.floating)):return f'{v:.4f}' if np.isfinite(v) else 'undefined'
        return str(v).replace('|','/')
    return '\n'.join(['| '+' | '.join(frame.columns)+' |','| '+' | '.join(['---']*len(frame.columns))+' |']+
        ['| '+' | '.join(cell(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None)])

def compare(study):
    study=Path(study);identity=read_json(study/'augmentation_study.json')
    if identity['smoke']:raise ValueError('Smoke results are not comparative study results.')
    out=study/'comparison';out.mkdir(parents=True,exist_ok=True)
    case_frames=[];missing=[];reference_counts={};run_inventory=[]
    for profile in profiles():
        for seed in identity['seeds']:
            run=study/'runs'/profile/f'seed{seed}'
            if not (run/'completed.json').exists() or not (run/'best_evaluation/COMPLETE.json').exists():
                missing.append(f'{profile}/seed{seed}');continue
            cfg=read_json(run/'config.json');done=read_json(run/'completed.json')
            for key in ['precision','gpu','versions','data_fingerprint']:
                if cfg[key]!=identity[key]:raise ValueError(f'Unmatched {key} in {run}')
            if cfg['condition']!=identity['policy'] or cfg['seed']!=seed or cfg['steps']!=2000 or done['smoke']:
                raise ValueError(f'Unmatched data policy/seed/budget in {run}')
            if cfg['augmentation_config']!=dict(profiles()[profile],seed=seed):raise ValueError(f'Wrong augmentation in {run}')
            expected=read_json(ROOT/'LEGACY_CORE_HASHES.json') if (run/'REUSED_BASELINE.json').exists() else expected_core_hashes(profile)
            if cfg['code_hashes']!=expected:raise ValueError(f'Unmatched code in {run}')
            if cfg['parameters']!=2193675:raise ValueError(f'Wrong model in {run}')
            if done['successful_optimizer_steps']!=2000:raise ValueError(f'Incomplete training in {run}')
            for grid in ['prepared','native']:
                for step in [1000,1500,2000]:
                    f=pd.read_csv(run/f'evaluation_step_{step}'/f'{grid}_per_case.csv')
                    if len(f)!=25 or set(f.case_id)!=set(cfg['validation_ids']):raise ValueError('Patient coverage differs.')
                    counts=f.set_index('case_id').target_voxels.sort_index()
                    if grid in reference_counts and not counts.equals(reference_counts[grid]):raise ValueError('Reference counts differ across runs.')
                    reference_counts[grid]=counts
                    case_frames.append(f.assign(profile=profile,seed=seed,stage='screening_window'))
                    if step==2000:case_frames.append(f.assign(profile=profile,seed=seed,stage='final_2000'))
                best=pd.read_csv(run/'best_evaluation'/f'{grid}_per_case.csv')
                if len(best)!=25 or set(best.case_id)!=set(cfg['validation_ids']):raise ValueError('Best-export patient coverage differs.')
                case_frames.append(best.assign(profile=profile,seed=seed,stage='selected_best'))
            run_inventory.append(dict(profile=profile,seed=seed,best_step=done['best_step'],
                reused_baseline=(run/'REUSED_BASELINE.json').exists(),training_update_hours=done['total_logged_update_seconds']/3600))
    write_json(out/'coverage.json',dict(complete_runs=len(run_inventory),expected_runs=6,missing=missing,test_patients_evaluated=0))
    if not case_frames:
        (out/'REPORT.md').write_text('# Augmentation study\nNo completed full runs yet.\n');return
    cases=pd.concat(case_frames,ignore_index=True);cases.to_csv(out/'all_per_case_metrics.csv',index=False)
    run_rows=[]
    for key,g in cases.groupby(['profile','seed','stage','grid']):
        row=dict(zip(['profile','seed','stage','grid'],key))
        for m in METRICS:row[m]=finite_mean(g[m]);row[m+'_n_defined']=int(g[m].notna().sum())
        row['dice_nonempty']=finite_mean(g.loc[~g.empty_target,'dice'])
        row['one_empty_rate']=float((g.hd95_status=='one_empty').mean())
        row['small_recall_micro']=float(g.small_lesions_detected.sum()/g.small_lesions.sum()) if g.small_lesions.sum() else float('nan')
        if key[2]=='selected_best':
            for m in ['inference_seconds','gpu_peak_allocated_gib','gpu_peak_reserved_gib']:row[m]=float(g[m].mean())
        run_rows.append(row)
    runs=pd.DataFrame(run_rows);runs.to_csv(out/'per_seed_results.csv',index=False)
    means=[]
    for key,g in runs.groupby(['profile','stage','grid']):
        row=dict(zip(['profile','stage','grid'],key));row['n_seeds']=len(g)
        for m in METRICS+['dice_nonempty','one_empty_rate','small_recall_micro']:
            row[m+'_mean']=finite_mean(g[m]);row[m+'_seed_sd']=float(g[m].std(ddof=1)) if len(g)>1 else float('nan')
        means.append(row)
    means=pd.DataFrame(means);means.to_csv(out/'package_summary.csv',index=False)
    pd.DataFrame(run_inventory).to_csv(out/'run_inventory.csv',index=False)
    pairs=[];patient_diffs=[]
    window=cases[cases.stage=='screening_window'].groupby(['profile','seed','grid','case_id'])[METRICS].mean().reset_index()
    for profile in ['A1_milder_spatial','A2_stronger_intensity']:
        for grid in ['prepared','native']:
            a=window[(window.profile=='A0_current')&(window.grid==grid)]
            b=window[(window.profile==profile)&(window.grid==grid)]
            merged=a.merge(b,on=['seed','grid','case_id'],suffixes=('_current','_candidate'))
            if merged.empty:continue
            for metric in METRICS:
                change=merged[metric+'_candidate']-merged[metric+'_current']
                by_case=merged.assign(change=change).groupby('case_id').change.mean().dropna()
                for seed in sorted(merged.seed.unique()):
                    pairs.append(dict(profile=profile,grid=grid,metric=metric,seed=seed,
                        candidate_minus_current=finite_mean(change[merged.seed==seed])))
                patient_diffs.extend(dict(profile=profile,grid=grid,metric=metric,case_id=cid,candidate_minus_current=float(v)) for cid,v in by_case.items())
    write_csv(out/'paired_changes_by_seed.csv',pairs);write_csv(out/'paired_patient_changes.csv',patient_diffs)
    screening=means[(means.stage=='screening_window')&(means.grid=='prepared')].sort_values('profile')
    display=screening[['profile','n_seeds','dice_mean','dice_seed_sd','lesion_f1_mean','lesion_f1_seed_sd','avd_ml_mean','ald_mean','hd95_mm_mean','one_empty_rate_mean']]
    make_plots(out,cases,screening,study)
    report=['# Augmentation range pilot',f'Completed runs: **{len(run_inventory)}/6**. Validation only; **zero test patients** evaluated.',
        '**Incomplete: finish the missing profile/seed runs before selecting settings.**' if missing else 'All three packages have both seeds complete.',
        '## What was compared', '\n'.join(f'- **{p}**: {d}' for p,d in DESCRIPTIONS.items()),
        'All runs use L with DWI+ADC, C04 data policy (exclude duplicate records 0090/0169; retain empty training records 0150/0170), 173 training records, fixed 25 validation patients, seeds 2026/2027 and 2,000 successful updates. Transformation probabilities, sampling, optimizer, precision and loss are unchanged.',
        '## Main comparison (0–1 score scale)',markdown_table(display),
        'These means average the three checkpoints 1000/1500/2000 within each seed, then seeds. SD is between the available seeds, not a confidence interval. Final-2000 and validation-selected-best results are separate in package_summary.csv.',
        '## How to decide',
        'Inspect both Dice and lesion-F1 and the paired changes for BOTH seeds. Higher scores are better; lower volume/count/HD95 errors are better. A trade-off or seed-dependent gain is inconclusive, rather than proof that one package is best. A numerically highest short-run score may not be highest after full training. Retaining the current package is a valid result if changes do not clearly help.',
        'The two alternatives change packages of ranges, so this experiment cannot isolate the contribution of rotation versus scaling, or intensity gain versus noise. No augmentation-off arm is run here; the earlier data-policy pilot supplied that comparison.',
        '## Files to inspect',
        '- package_summary.csv: every metric on prepared/native grids and three stages.\n- per_seed_results.csv: each seed, HD95 coverage and isolated inference efficiency.\n- paired_changes_by_seed.csv: candidate minus current within each seed.\n- paired_patient_changes.csv: patient-level paired differences.\n- all_per_case_metrics.csv: all observations.\n- runs/<profile>/seed<seed>/best_evaluation: overlays, prediction masks and per-lesion tables.',
        '## HD95 and limitations',
        'HD95 is undefined when exactly one mask is empty. Read its defined-only mean with one_empty_rate and hd95_mm_n_defined. The separately labelled hd95_penalized_mm substitutes grid-diagonal distance for these cases. Do not call that sensitivity score standard HD95. Small-lesion recall uses individual reference components <=1 mL.',
        'This is a two-seed validation-tuned screening study, not a final test evaluation or a significance test. Stronger augmentation is not automatically better. Keep the selected recipe fixed before full training and reserve the 50 test patients for the final frozen experiment.',
        'Augmentation is applied only during training, so all packages have the same inference architecture/FLOPs. Do not interpret small timing variations as an augmentation-induced inference speed improvement.',
        'No new patient-study results were included in the distributed GPU package. This report is produced from your completed runs.']
    (out/'REPORT.md').write_text('\n\n'.join(report)+'\n',encoding='utf-8')
    print('Comparison:',out/'REPORT.md')

def make_plots(out,cases,screening,study):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    labels=[p.replace('A0_','').replace('A1_','').replace('A2_','').replace('_',' ') for p in screening.profile]
    for ax,metric,title in zip(axs,['dice','lesion_f1'],['Dice: area overlap','Lesion F1: lesion detection']):
        ax.bar(labels,screening[metric+'_mean'],yerr=screening[metric+'_seed_sd'].fillna(0),capsize=4)
        ax.set(title=title,ylabel='Score (0–1)',ylim=(0,1));ax.tick_params(axis='x',rotation=12)
    fig.suptitle('Pilot means; bars show SD across available seeds');fig.tight_layout();fig.savefig(out/'augmentation_comparison.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(13,4),sharey=True)
    for profile,ax in zip(profiles(),axs):
        for seed in [2026,2027]:
            path=Path(study)/'runs'/profile/f'seed{seed}'/'validation_history.csv'
            if path.exists():
                f=pd.read_csv(path);ax.plot(f.step,f.prepared_dice,marker='o',label=f'seed {seed}')
        ax.set(title=profile,xlabel='Successful updates',ylabel='Validation Dice',ylim=(0,1));ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'validation_curves.png',dpi=150);plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',type=Path,required=True)
    compare(p.parse_args().study)
