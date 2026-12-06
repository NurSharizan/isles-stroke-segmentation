"""Produce descriptive pilot comparisons; never manufacture missing runs or test results."""
import argparse
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
from common import conditions,read_json,write_json,write_csv,METRICS,LOWER_BETTER,finite_mean

def table(frame):
    if frame.empty:return '*No completed runs available.*'
    def cell(v):
        if isinstance(v,(float,np.floating)):return f'{v:.4f}' if np.isfinite(v) else 'undefined'
        return str(v).replace('|','/')
    rows=['| '+' | '.join(map(str,frame.columns))+' |','| '+' | '.join(['---']*len(frame.columns))+' |']
    rows+=['| '+' | '.join(cell(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None)]
    return '\n'.join(rows)

def analyze(study):
    study=Path(study);identity=read_json(study/'study_config.json')
    if identity['smoke']:raise ValueError('Smoke runs are diagnostics, not comparative evidence.')
    out=study/'analysis';out.mkdir(exist_ok=True)
    cases=[];runs=[];losses=[];histories=[];missing=[]
    for c in conditions():
        for seed in identity['seeds']:
            run=study/'runs'/f'{c["condition"]}_seed{seed}'
            if not (run/'completed.json').exists():missing.append(f'{c["condition"]}_seed{seed}');continue
            complete=read_json(run/'completed.json');config=read_json(run/'config.json')
            for key in ['precision','gpu','code_hashes','data_fingerprint','versions']:
                if config[key]!=identity[key]:raise ValueError(f'Incompatible {key} in {run}; do not pool different protocols.')
            if config['condition']!=c or config['seed']!=seed:raise ValueError(f'Wrong condition/seed metadata: {run}')
            if complete['successful_optimizer_steps']!=identity['steps'] or complete['smoke']:
                raise ValueError(f'Not a completed pilot: {run}')
            h=pd.read_csv(run/'validation_history.csv');h['condition']=c['condition'];h['seed']=seed;histories.append(h)
            loss=pd.read_csv(run/'training_loss.csv');loss['condition']=c['condition'];loss['seed']=seed;losses.append(loss)
            for grid in ['prepared','native']:
                for step in config['milestones']:
                    frame=pd.read_csv(run/f'evaluation_step_{step}'/f'{grid}_per_case.csv')
                    if len(frame)!=25 or set(frame.case_id)!=set(config['validation_ids']):raise ValueError(f'Patient coverage mismatch: {run}, {step}')
                    frame=frame.assign(condition=c['condition'],seed=seed,stage='screening_window');cases.append(frame)
                    if step==identity['steps']:cases.append(frame.assign(stage='final_fixed_budget'))
                best_folder=run/'best_evaluation'
                if not (best_folder/'COMPLETE.json').exists():
                    missing.append(f'{c["condition"]}_seed{seed}_best_export');continue
                best=pd.read_csv(best_folder/f'{grid}_per_case.csv').assign(condition=c['condition'],seed=seed,stage='validation_selected_best')
                cases.append(best)
            runs.append(dict(condition=c['condition'],seed=seed,n_train=c['n_train'],
                remove_duplicates=c['remove_duplicates'],remove_empty=c['remove_empty'],augmentation=c['augmentation'],
                best_step=complete['best_step'],screening_dice=complete['screening_dice'],
                training_update_hours=complete['total_logged_update_seconds']/3600,
                successful_updates=complete['successful_optimizer_steps'],attempted_updates=complete['attempted_updates']))
    write_json(out/'coverage.json',dict(expected_runs=8*len(identity['seeds']),complete_runs=len(runs),missing=missing))
    if not cases:
        (out/'REPORT.md').write_text('# Study incomplete\n\nNo completed full pilot runs.\n',encoding='utf-8');return
    cases=pd.concat(cases,ignore_index=True);cases.to_csv(out/'all_per_case_metrics.csv',index=False)
    run_rows=[]
    for keys,g in cases.groupby(['condition','seed','stage','grid']):
        row=dict(zip(['condition','seed','stage','grid'],keys));row['n_patient_evaluations']=len(g)
        for metric in METRICS:row[metric]=finite_mean(g[metric]);row[metric+'_n_defined']=int(g[metric].notna().sum())
        row['dice_nonempty']=finite_mean(g.loc[~g.empty_target,'dice'])
        row['one_empty_rate']=float((g.hd95_status=='one_empty').mean())
        row['missed_positive_rate']=float(((~g.empty_target)&(g.predicted_voxels==0)).mean())
        row['small_lesion_recall_micro']=float(g.small_lesions_detected.sum()/g.small_lesions.sum()) if g.small_lesions.sum() else float('nan')
        # Only this fresh-process evaluation is used for efficiency comparisons.
        if keys[2]=='validation_selected_best':
            for col in ['inference_seconds','gpu_peak_allocated_gib','gpu_peak_reserved_gib']:row[col]=float(g[col].mean())
        run_rows.append(row)
    by_run=pd.DataFrame(run_rows);by_run.to_csv(out/'per_run_metrics.csv',index=False)
    pd.DataFrame(runs).to_csv(out/'run_inventory.csv',index=False)
    grouped=[]
    for keys,g in by_run.groupby(['condition','stage','grid']):
        row=dict(zip(['condition','stage','grid'],keys));row['n_seeds']=len(g)
        for m in METRICS+['dice_nonempty','one_empty_rate','missed_positive_rate','small_lesion_recall_micro']:
            row[m+'_mean']=finite_mean(g[m]);row[m+'_seed_sd']=float(g[m].std(ddof=1)) if len(g)>1 else float('nan')
        grouped.append(row)
    summary=pd.DataFrame(grouped);summary.to_csv(out/'condition_summary.csv',index=False)
    # Descriptive factorial contrasts: average across the other factors within EACH seed.
    # No p-values: two training seeds cannot establish general training-run uncertainty.
    factors=['remove_duplicates','remove_empty','augmentation'];design={c['condition']:c for c in conditions()}
    effects=[]
    s=by_run[by_run.stage=='screening_window']
    for (seed,grid),g in s.groupby(['seed','grid']):
        if set(g.condition)!=set(design):continue
        for size in [1,2,3]:
            for subset in itertools.combinations(factors,size):
                signs=np.array([np.prod([1 if design[c][f] else -1 for f in subset]) for c in g.condition])
                for metric in METRICS:
                    values=g[metric].to_numpy(float)
                    effects.append(dict(seed=seed,grid=grid,factors=' x '.join(subset),order=size,metric=metric,
                        contrast=float(2**size*np.mean(signs*values)) if np.isfinite(values).all() else float('nan'),
                        interpretation='high-minus-low main effect' if size==1 else 'difference-of-differences interaction'))
    write_csv(out/'factorial_effects_per_seed.csv',effects)
    if effects:
        ef=pd.DataFrame(effects).groupby(['grid','factors','order','metric']).contrast.agg(['mean','std','count']).reset_index()
        ef.to_csv(out/'factorial_effects_summary.csv',index=False)
    # Paired patient differences across matching seeds and milestones.
    pairs=[];patient_pairs=[];rng=np.random.default_rng(735)
    window=cases[cases.stage=='screening_window'].groupby(['condition','seed','grid','case_id'])[METRICS].mean().reset_index()
    for grid in ['prepared','native']:
        for a,b in itertools.combinations(sorted(window.condition.unique()),2):
            left=window[(window.condition==a)&(window.grid==grid)];right=window[(window.condition==b)&(window.grid==grid)]
            paired=left.merge(right,on=['seed','grid','case_id'],suffixes=('_a','_b'))
            if paired.empty:continue
            for metric in METRICS:
                valid=paired.assign(difference_b_minus_a=paired[metric+'_b']-paired[metric+'_a'])
                pc=valid.groupby('case_id').difference_b_minus_a.mean().dropna()
                if len(pc):
                    samples=rng.choice(pc.to_numpy(),size=(2500,len(pc)),replace=True).mean(axis=1)
                    lo,hi=np.percentile(samples,[2.5,97.5]);mean=float(pc.mean())
                else:mean=lo=hi=float('nan')
                pairs.append(dict(condition_a=a,condition_b=b,grid=grid,metric=metric,
                    difference_b_minus_a=mean,conditional_patient_bootstrap_low=lo,
                    conditional_patient_bootstrap_high=hi,n_patients=len(pc),n_matched_seeds=paired.seed.nunique(),
                    better_direction='negative' if metric in LOWER_BETTER else 'positive',
                    interval_scope='Patient resampling conditional on these trained seeds; not a training-seed CI or a corrected significance test.'))
                patient_pairs.extend(dict(condition_a=a,condition_b=b,grid=grid,metric=metric,case_id=cid,difference_b_minus_a=float(v)) for cid,v in pc.items())
    write_csv(out/'paired_comparisons.csv',pairs);write_csv(out/'paired_patient_differences.csv',patient_pairs)
    # Descriptive case and lesion-size failure analyses, at the fixed final budget.
    final=cases[cases.stage=='final_fixed_budget']
    failures=final.groupby(['condition','grid','case_id']).agg(dice=('dice','mean'),lesion_f1=('lesion_f1','mean'),
        reference_volume_ml=('reference_volume_ml','mean'),predicted_volume_ml=('predicted_volume_ml','mean')).reset_index()
    failures.sort_values(['grid','condition','dice']).to_csv(out/'case_failure_analysis.csv',index=False)
    make_plots(out,summary,histories,losses,cases)
    ranking=summary[(summary.stage=='screening_window')&(summary.grid=='prepared')].sort_values('dice_mean',ascending=False)
    display=ranking[['condition','n_seeds','dice_mean','dice_seed_sd','lesion_f1_mean','avd_ml_mean','ald_mean','one_empty_rate_mean']].copy()
    design_frame=pd.DataFrame(conditions()).drop(columns='exclude')
    report=['# Controlled data-policy pilot: comparative analysis',
        f'Completed runs: **{len(runs)}/{8*len(identity["seeds"])}**. Updates per run: **{identity["steps"]}**. Test patients evaluated: **none**.',
        '**INCOMPLETE MATRIX: do not draw full-factorial conclusions yet.**' if missing else 'All planned condition/seed runs are complete.',
        '## Design',table(design_frame),
        'All runs use L with DWI+ADC, fixed validation patients, matched optimizer/update budgets, and the current augmentation package when enabled. Exclusions affect training only. Kept duplicates retain half sampling weight each. Each run starts fresh.',
        '## Primary screening comparison',table(display),
        'Scores above average the three predefined checkpoints within each seed, then average seeds. Seed SD describes the available seeds; it is not a confidence interval. Scores remain on a 0–1 scale.',
        'The first row is the highest observed pilot mean, not proof of the best converged model. Inspect seed consistency, lesion-F1, volume/count errors and empty-mask failures before choosing a policy.',
        '## Full result files',
        '- `condition_summary.csv`: all metrics, prepared/native grids, screening/final/best stages, seed variability.\n- `per_run_metrics.csv`: individual seed results and HD95 defined-count coverage.\n- `factorial_effects_summary.csv`: main effects and interactions, only for complete seed matrices.\n- `paired_comparisons.csv`: all available condition pairs; positive difference means B minus A.\n- `case_failure_analysis.csv`: patient-level failures at the fixed final budget.\n- `paired_patient_differences.csv`: case-level paired differences.\n- `run_inventory.csv`: update counts, exclusions and update-only training time.',
        '## HD95 and empty-mask interpretation',
        'Standard HD95 is in mm, with the maximum of the two directed 95th-percentile surface distances. Both-empty masks receive 0; one-empty cases have undefined HD95 and are flagged. Defined-only means MUST be read with `one_empty_rate` and defined counts. `hd95_penalized_mm` is a separately labelled sensitivity score using the physical grid diagonal for one-empty cases; it is not standard HD95.',
        'Lesion F1/ALD follow the official ISLES22 26-connectivity/any-overlap rules. Merged predictions can detect multiple reference components under those rules. Small-lesion recall concerns individual reference components <=1 mL; it is supplementary, not an official ISLES metric.',
        '## Efficiency',
        'Use inference fields from `validation_selected_best` in `per_run_metrics.csv`. These are fresh-process full-case timings, after warmup, with no optimizer states. They exclude disk loading, metric calculation and native resampling. Model parameters/FLOP estimates are shared across conditions in `../model_profile.json`; unsupported operators and counting conventions are explicit. Update-only training time excludes validation/checkpoint overhead.',
        '## Limitations and next action',
        'These are short, validation-tuned pilot results. Two seeds do not establish statistical significance. Bootstrap intervals resample patients conditional on these seeds and do not capture model-selection bias, training-seed uncertainty, or adjust for multiple comparisons. No test-based claims are supported. A higher score cannot prove an annotation is clinically correct. Do not delete original data or change validation membership.',
        'Freeze the selected data policy and evaluation procedure before a final full-budget experiment. Changed policies require new full training; the earlier 45k-step results cannot be relabelled as belonging to the new policy.',
        '## Sources',
        '- https://github.com/ezequieldlrosa/isles22 (official metrics; source/version recorded in package).\n- https://papers.miccai.org/miccai-2025/paper/4895_paper.pdf\n- https://github.com/SLDGroup/EfficientMedNeXt\n- https://docs.monai.io/en/stable/metrics.html']
    (out/'REPORT.md').write_text('\n\n'.join(report)+'\n',encoding='utf-8')
    print('Analysis written:',out/'REPORT.md')

def make_plots(out,summary,histories,losses,cases):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,4,figsize=(16,7),sharey=True)
    h=pd.concat(histories,ignore_index=True)
    for cid,ax in zip([c['condition'] for c in conditions()],axs.flat):
        for seed,g in h[h.condition==cid].groupby('seed'):
            ax.plot(g.step,g.prepared_dice,marker='o',label=f'seed {seed}')
        ax.set(title=cid,xlabel='Successful update',ylabel='Validation Dice',ylim=(0,1));ax.legend(fontsize=7)
    fig.suptitle('Matched validation patients; current augmentation on/off by condition');fig.tight_layout();fig.savefig(out/'validation_curves.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5));data=summary[(summary.stage=='screening_window')&(summary.grid=='prepared')].sort_values('condition')
    ax.bar(data.condition,data.dice_mean,yerr=data.dice_seed_sd.fillna(0),capsize=4)
    ax.set(ylabel='Mean screening Dice (0–1)',ylim=(0,1),title='Condition means; error bars = SD across available seeds')
    fig.tight_layout();fig.savefig(out/'condition_comparison.png',dpi=150);plt.close(fig)
    heat=cases[(cases.stage=='final_fixed_budget')&(cases.grid=='prepared')].pivot_table(index='condition',columns='case_id',values='dice',aggfunc='mean')
    fig,ax=plt.subplots(figsize=(15,4));im=ax.imshow(heat.to_numpy(),vmin=0,vmax=1,cmap='viridis',aspect='auto')
    ax.set_xticks(range(len(heat.columns)),[s.replace('sub-strokecase','') for s in heat.columns],rotation=90);ax.set_yticks(range(len(heat.index)),heat.index)
    ax.set(title='Final fixed-budget Dice per patient, averaged over available seeds',xlabel='Patient ID');fig.colorbar(im,ax=ax,label='Dice');fig.tight_layout();fig.savefig(out/'patient_heatmap.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(2,4,figsize=(16,7));t=pd.concat(losses,ignore_index=True)
    for cid,ax in zip([c['condition'] for c in conditions()],axs.flat):
        for seed,g in t[t.condition==cid].groupby('seed'):
            ax.plot(g.step,g.loss.rolling(50,min_periods=1).mean(),label=f'seed {seed}')
        ax.set(title=cid,xlabel='Update',ylabel='50-update mean loss');ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/'training_curves.png',dpi=150);plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',type=Path,required=True)
    analyze(p.parse_args().study)
