"""Matched-patient comparisons, failure/cohort tables, plots and a browser-readable report."""
from pathlib import Path
import html
import itertools
import numpy as np
import pandas as pd
from common import ROOT,METRICS,LOWER_BETTER,read_json,write_json,write_csv,finite_mean
from study_utils import METHODS,LABELS,existing_receipt

def interval(a,b,seed=2026):
    delta=np.asarray(a,float)-np.asarray(b,float);delta=delta[np.isfinite(delta)]
    if not len(delta):return dict(n_pairs=0,mean_delta=None,ci_low=None,ci_high=None)
    rng=np.random.default_rng(seed);boot=delta[rng.integers(0,len(delta),(2500,len(delta)))].mean(1)
    return dict(n_pairs=len(delta),mean_delta=float(delta.mean()),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)))

def _frame(folder,grid,ids):
    frame=pd.read_csv(folder/(grid+'_per_case.csv'))
    if len(frame)!=len(ids) or frame.case_id.duplicated().any() or set(frame.case_id)!=set(ids):
        raise ValueError('Patient coverage mismatch: '+str(folder))
    return frame.set_index('case_id').loc[ids]

def analyze(out,partition):
    out=Path(out);work=out/'evaluations'/partition
    protocol=read_json(work/'protocol.json');ids=protocol['ids'];tables={};records={};summaries=[];allcases=[];pairs=[];sizes=[]
    for method in METHODS:
        folder=work/method;rec=read_json(folder/'COMPLETE.json')
        existing_receipt(folder,folder/'COMPLETE.json',rec['identity'])
        if rec['identity']['ids']!=ids or rec['identity']['study_signature']!=protocol['study_signature']:
            raise ValueError('Incompatible method identity.')
        records[method]=rec
        for grid in ['native','prepared']:
            df=_frame(folder,grid,ids);tables[method,grid]=df
            # Recompute means from patient CSVs; never trust an independent rounded report table.
            row=dict(method=method,label=LABELS[method],grid=grid,n_cases=len(ids),partition=partition,
                     precision=protocol['precision'],smoke=protocol['smoke'],**rec['efficiency'])
            for key in METRICS:
                values=np.asarray(df[key],float);valid=values[np.isfinite(values)]
                row[key]=finite_mean(valid);row[key+'_n_defined']=len(valid)
                row[key+'_median']=float(np.median(valid)) if len(valid) else None
            row['dice_nonempty']=finite_mean(df.loc[~df.empty_target.astype(bool),'dice'])
            row['one_empty_cases']=int(df.hd95_status.eq('one_empty').sum())
            row['missed_entire_positive_cases']=int(((df.target_voxels>0)&(df.predicted_voxels==0)).sum())
            for key in ['inference_seconds','window_inference_seconds','transform_seconds','postprocess_seconds']:
                row[key]=finite_mean(df[key])
            for key in ['gpu_peak_allocated_gib','gpu_peak_reserved_gib']:
                valid=np.asarray(df[key],float);valid=valid[np.isfinite(valid)];row[key]=float(valid.max()) if len(valid) else None
            row['small_lesion_micro_recall']=float(df.small_lesions_detected.sum()/df.small_lesions.sum()) if df.small_lesions.sum() else None
            summaries.append(row)
            allcases.extend(df.reset_index().to_dict('records'))
            lf=pd.read_csv(folder/(grid+'_per_lesion.csv'))
            for group,subset in lf.groupby('size_group'):
                count=int(subset.detected.astype(str).str.lower().eq('true').sum())
                sizes.append(dict(method=method,grid=grid,size_group=group,reference_lesions=len(subset),detected_lesions=count,recall=count/len(subset)))
    for a,b in itertools.combinations(METHODS,2):
        for grid in ['native','prepared']:
            for key in METRICS:
                pairs.append(dict(method_a=a,method_b=b,grid=grid,metric=key,delta_definition='A minus B',
                                  better_sign='negative' if key in LOWER_BETTER else 'positive',**interval(tables[a,grid][key],tables[b,grid][key])))
    comparison=work/'comparison';comparison.mkdir(exist_ok=True)
    write_csv(comparison/'method_summary.csv',summaries);write_csv(comparison/'all_methods_per_case.csv',allcases)
    write_csv(comparison/'paired_differences.csv',pairs);write_csv(comparison/'lesion_size_recall.csv',sizes)
    changes=[]
    for method in list(METHODS)[1:]:
        for grid in ['native','prepared']:
            a=tables[method,grid];b=tables['baseline_L_ADC',grid]
            for cid in ids:
                row=dict(case_id=cid,method=method,grid=grid)
                for key in METRICS:row[key+'_change']=float(a.loc[cid,key])-float(b.loc[cid,key])
                changes.append(row)
    write_csv(comparison/'per_case_changes_vs_baseline.csv',changes)
    reference=tables['baseline_L_ADC','native'];volume=reference.reference_volume_ml
    cohorts=dict(small_total_le_1ml=reference.index[(volume>0)&(volume<=1)].tolist(),
                 medium_total_1to10ml=reference.index[(volume>1)&(volume<=10)].tolist(),
                 large_total_gt10ml=reference.index[volume>10].tolist(),
                 multifocal=reference.index[reference.reference_lesions>1].tolist(),empty_reference=reference.index[volume==0].tolist())
    cohort_rows=[];selected={}
    for group,members in cohorts.items():
        if members:
            sort='reference_lesions' if group=='multifocal' else 'reference_volume_ml'
            selected[group]=reference.loc[members].sort_values(sort,ascending=group not in ['multifocal','large_total_gt10ml']).index[0]
        for method in METHODS:
            for grid in ['native','prepared']:
                df=tables[method,grid].loc[members]
                row=dict(cohort=group,method=method,grid=grid,n_cases=len(members))
                row.update({key:finite_mean(df[key]) for key in METRICS});row['hd95_n_defined']=int(df.hd95_mm.notna().sum());cohort_rows.append(row)
    write_csv(comparison/'cohort_metrics.csv',cohort_rows);write_json(comparison/'reference_cohorts.json',dict(cohorts=cohorts,selected=selected))
    # Historical baseline comparison is evaluated only on the requested partition.
    reproduction=[]
    for grid in ['native','prepared']:
        old=pd.read_csv(ROOT/'baseline_reference'/partition/('L_DWI_ADC_'+grid+'.csv')).set_index('case_id').loc[ids]
        new=tables['baseline_L_ADC',grid]
        for key in ['dice','lesion_f1','avd_ml','ald','hd95_mm']:
            delta=np.asarray(new[key],float)-np.asarray(old[key],float);delta=delta[np.isfinite(delta)]
            reproduction.append(dict(grid=grid,metric=key,n_pairs=len(delta),mean_delta=finite_mean(delta),
                                     max_absolute_delta=float(np.max(np.abs(delta))) if len(delta) else None))
    alert=any(abs(r['mean_delta'])>.001 for r in reproduction if r['metric']=='dice' and r['mean_delta'] is not None)
    write_json(comparison/'baseline_reproduction.json',dict(original_precision='bf16',current_precision=protocol['precision'],
        review_numerical_drift=alert,comparisons=reproduction,
        note='Changed GPU/software or inference precision may produce numerical differences. Baseline must be rerun alongside new methods. This is not a new training run.'))
    native=pd.DataFrame([r for r in summaries if r['grid']=='native'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=['#2d679a','#e69b35','#318c77','#9067b4']
    for grid in ['native','prepared']:
        fig,axes=plt.subplots(2,3,figsize=(13,7))
        for ax,key,title in zip(axes.ravel(),['dice','lesion_f1','avd_ml','ald','hd95_mm','small_lesion_recall'],
            ['Dice','Lesion F1','Volume error (mL)','Lesion-count error','HD95 (mm; check coverage)','Small-lesion recall (case mean)']):
            values=[finite_mean(tables[m,grid][key]) for m in METHODS]
            ax.bar(range(4),values,color=colors);ax.set_xticks(range(4),['Baseline','Flip TTA','L + L DWI','L + SegResNet'],rotation=20,ha='right');ax.set_title(title)
            for i,value in enumerate(values):
                if np.isfinite(value):ax.text(i,value,f'{value:.3f}',ha='center',va='bottom',fontsize=9)
            ax.margins(y=.2)
        fig.suptitle(f'{partition.upper()} | {len(ids)} patients | {grid} grid | '+('SMOKE: not scientific results' if protocol['smoke'] else 'Fixed checkpoints, no retraining'))
        fig.tight_layout();fig.savefig(comparison/(grid+'_comparison.png'),dpi=150);plt.close(fig)
    def number(x):return f'{x:.4f}' if x is not None and np.isfinite(float(x)) else 'undefined'
    lines=['# TTA and equal-weight probability ensembles','',f'Partition: {partition}; n={len(ids)}; precision={protocol["precision"]}.',
           '**TECHNICAL SMOKE ONLY. Do not report these as performance results.**' if protocol['smoke'] else 'All recipes use the same patients and original supplied references. No new training.',
           '**Review baseline numerical drift against the original evaluation.**' if alert else 'Baseline numerical drift is within the declared 0.001 mean-Dice review threshold.',
           '', '| Method | Dice | Lesion F1 | AVD mL | ALD | HD95 mm | HD95 defined | Small-lesion micro recall |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in native.to_dict('records'):
        lines.append('| '+' | '.join([r['label']]+[number(r[k]) for k in ['dice','lesion_f1','avd_ml','ald','hd95_mm']]+[f'{r["hd95_mm_n_defined"]}/{len(ids)}',number(r['small_lesion_micro_recall'])])+' |')
    lines += ['', '## Efficiency','', '| Method | Parameters | Network GFLOPs/window (FMA=2) | Seconds/case | Peak allocated GiB |', '|---|---:|---:|---:|---:|']
    for r in native.to_dict('records'):
        lines.append('| '+' | '.join([r['label'],str(r['parameters']),number(r['network_gflops_fma2']),number(r['inference_seconds']),number(r['gpu_peak_allocated_gib'])])+' |')
    lines += ['', 'Time is the sum of separately measured sequential component full-volume passes, flip restoration, and both-grid probability/remapping operations. It excludes dataset/checkpoint I/O, warmup, metrics and plots. Shared cached passes are charged fully to each standalone recipe. Model-load and warmup costs are recorded separately; model-switch/I/O overhead is not included. Network FLOPs exclude CPU operations.',
              'TTA counts one model but two passes. Ensemble parameter counts sum both distinct models: they are supplementary systems, not models below2.2M parameters. GPU memory uses the maximum component peak because models run one at a time.',
              '', '## Interpretation','',
              '- Dice/F1/recall: higher is better. AVD/ALD/HD95: lower is better. Always inspect false positives and missed lesions together.',
              '- HD95 is undefined for one-empty masks. Coverage is reported; the separately labelled diagonal-penalized sensitivity score is not standard HD95.',
              '- Lesion F1 uses official ISLES26-connectivity and any-overlap matching; it is not one-to-one matching. Small components are<=1mL.',
              '- Native is primary, prepared supplementary. Each member margin is remapped before probability averaging on the native grid. Baseline decisions preserve the original evaluator exactly.',
              '- TTA uses the reviewed first acquisition-axis reflection, approximately left-right, not an exact anatomical-plane transformation for oblique scans. The transform is undone before combining.',
              '- Paired2500-resample patient intervals describe fixed checkpoints; they do not measure training-seed uncertainty or establish significance after selection.',
              '- Use25 validation patients for decisions. These50 test patients were examined previously; report follow-up testing honestly. No threshold/ensemble-weight search is performed.',
              '', '## Same-case qualitative examples','']
    for group in ['small_total_le_1ml','multifocal','large_total_gt10ml']:
        if group in selected:
            cid=selected[group];lines += [f'### {group}: {cid}','']
            for method in METHODS:
                lines.append(f'[{LABELS[method]}](../{method}/overlays/{cid}.png)  ')
                if group=='small_total_le_1ml' and (work/method/'overlays'/(cid+'_zoom.png')).exists():lines.append(f'[Enlarged crop](../{method}/overlays/{cid}_zoom.png)  ')
            lines.append('')
    (comparison/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    html_parts=['<!doctype html><meta charset="utf-8"><title>ISLES inference study</title>',
                '<style>body{font:16px/1.5 system-ui;max-width:1300px;margin:32px auto;padding:0 20px;color:#183348}table{border-collapse:collapse;font-size:13px}td,th{padding:9px;border-bottom:1px solid #dce5ed}img{max-width:100%}.scroll{overflow:auto}</style>',
                '<h1>TTA and probability ensembles</h1>',f'<p>{partition.upper()} | {len(ids)} patients | {html.escape(protocol["precision"])}</p>',
                '<p>Native-grid results. Read REPORT.md for spatial, timing, HD95 and test-history limitations.</p>',
                '<div class="scroll">',native[['label','dice','lesion_f1','avd_ml','ald','hd95_mm','hd95_mm_n_defined','small_lesion_micro_recall','parameters','inference_seconds','gpu_peak_allocated_gib']].to_html(index=False,float_format=lambda x:f'{x:.4f}',border=0),'</div>',
                '<img src="native_comparison.png" alt="Native comparison">',
                '<p><a href="method_summary.csv">All metrics</a> | <a href="paired_differences.csv">Paired intervals</a> | <a href="all_methods_per_case.csv">Every patient</a> | <a href="REPORT.md">Full notes and galleries</a></p>']
    if protocol['smoke']:html_parts.insert(3,'<p><strong>SMOKE ONLY: not performance evidence.</strong></p>')
    (comparison/'REPORT.html').write_text('\n'.join(html_parts),encoding='utf-8')
    write_json(comparison/'comparison.json',dict(protocol=protocol,summary=summaries,paired=pairs,cohorts=cohort_rows))
    print('Comparison report:',comparison/'REPORT.html',flush=True)
    return summaries
