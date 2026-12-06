"""All metrics, matched-patient controlled effects, terminal vs selected results."""
from pathlib import Path
import itertools
import html
import numpy as np
import pandas as pd
from common import ROOT,METRICS,read_json,write_json,write_csv,sha
from finetune_utils import ARMS,METHODS,LABELS,COMPARISONS,existing_receipt
from finetune_protocol import check_completed


def interval(a,b):
    delta=np.asarray(a,float)-np.asarray(b,float);delta=delta[np.isfinite(delta)]
    if not len(delta):return dict(n_pairs=0,mean_delta=None,ci_low=None,ci_high=None)
    rng=np.random.default_rng(2026);boot=delta[rng.integers(0,len(delta),(2500,len(delta)))].mean(1)
    return dict(n_pairs=len(delta),mean_delta=float(delta.mean()),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)))


def check_frame(path,ids):
    df=pd.read_csv(path).set_index('case_id')
    if not df.index.is_unique or set(df.index)!=set(ids):raise ValueError('Patient coverage differs: '+str(path))
    return df.loc[ids]


def analyze(out,protocol,partition):
    out=Path(out);work=out/'evaluations'/partition;dest=work/'comparison';dest.mkdir(parents=True,exist_ok=True)
    ids=protocol[partition+'_ids'];tables={};rows=[];size_rows=[];all_rows=[];profiles={}
    for method in METHODS:
        folder=work/method;complete=read_json(folder/'COMPLETE.json')
        existing_receipt(folder,folder/'COMPLETE.json',complete['identity'])
        if complete['identity']['study_signature']!=protocol['signature']:raise ValueError('Study signature differs.')
        for casepath in (folder/'case_records').glob('*.json'):
            saved=read_json(casepath);existing_receipt(folder,casepath,saved['identity'])
        efficiency=read_json(folder/'efficiency_profile.json');profiles[method]=efficiency
        for grid in ['native','prepared']:
            df=check_frame(folder/(grid+'_per_case.csv'),ids);tables[method,grid]=df
            row=dict(method=method,label=LABELS[method],grid=grid,n_cases=len(ids),partition=partition,
                     parameters=efficiency['parameters'],network_gflops_fma2=efficiency['arithmetic_gflops_fma2'])
            for metric in METRICS:
                row[metric]=df[metric].mean();row[metric+'_n_defined']=int(df[metric].notna().sum());row[metric+'_median']=df[metric].median()
            row.update(one_empty_cases=int(df.hd95_status.eq('one_empty').sum()),
                       missed_entire_positive_cases=int(((df.target_voxels>0)&(df.predicted_voxels==0)).sum()),
                       small_lesion_micro_recall=df.small_lesions_detected.sum()/df.small_lesions.sum() if df.small_lesions.sum() else np.nan)
            for key in ['inference_seconds','network_inference_seconds','postprocess_seconds']:row[key]=df[key].mean()
            for key in ['gpu_peak_allocated_gib','gpu_peak_reserved_gib']:row[key]=df[key].max()
            rows.append(row);all_rows.extend(df.reset_index().to_dict('records'))
            lf=pd.read_csv(folder/(grid+'_per_lesion.csv'))
            for group,subset in lf.groupby('size_group'):
                detected=int(subset.detected.astype(str).str.lower().eq('true').sum())
                size_rows.append(dict(method=method,grid=grid,size_group=group,reference_lesions=len(subset),detected_lesions=detected,recall=detected/len(subset)))
    write_csv(dest/'method_summary.csv',rows);write_csv(dest/'all_methods_per_case.csv',all_rows);write_csv(dest/'lesion_size_recall.csv',size_rows)
    pairs=[]
    for a,b in itertools.combinations(METHODS,2):
        for grid in ['native','prepared']:
            for metric in METRICS:
                pairs.append(dict(method_a=a,method_b=b,grid=grid,metric=metric,delta_definition='A minus B',
                                  **interval(tables[a,grid][metric],tables[b,grid][metric])))
    write_csv(dest/'paired_differences.csv',pairs)
    reference=tables['baseline','native'];v=reference.reference_volume_ml
    cohorts={'small_total_le_1ml':reference.index[(v>0)&(v<=1)].tolist(),
             'medium_total_1to10ml':reference.index[(v>1)&(v<=10)].tolist(),
             'large_total_gt10ml':reference.index[v>10].tolist(),
             'multifocal':reference.index[reference.reference_lesions>1].tolist(),
             'empty_reference':reference.index[v==0].tolist()}
    cohort_rows=[];examples={}
    for group,members in cohorts.items():
        if members:
            key='reference_lesions' if group=='multifocal' else 'reference_volume_ml'
            examples[group]=reference.loc[members].sort_values(key,ascending=group not in ['large_total_gt10ml','multifocal']).index[0]
        for method in METHODS:
            for grid in ['native','prepared']:
                df=tables[method,grid].loc[members]
                cohort_rows.append(dict(cohort=group,method=method,grid=grid,n_cases=len(df),
                                         **{k:df[k].mean() for k in METRICS},hd95_n_defined=int(df.hd95_mm.notna().sum())))
    write_csv(dest/'cohort_metrics.csv',cohort_rows);write_json(dest/'reference_cohorts.json',dict(cohorts=cohorts,examples=examples))
    # Compare the baseline to independently archived original evaluation, without accessing new test inputs.
    reproduction=[]
    for grid in ['native','prepared']:
        reference_path=ROOT/'baseline_reference'/partition/('L_DWI_ADC_'+grid+'.csv')
        if not reference_path.exists():continue
        old=check_frame(reference_path,protocol[partition+'_ids'] if not protocol['smoke'] else read_json(ROOT/'reference_split.json')[partition])
        old=old.loc[ids];new=tables['baseline',grid]
        for metric in ['dice','lesion_f1','avd_ml','ald','hd95_mm']:
            delta=(new[metric]-old[metric]).dropna()
            reproduction.append(dict(grid=grid,metric=metric,n_pairs=len(delta),mean_delta=delta.mean(),max_absolute_delta=delta.abs().max()))
    write_json(dest/'baseline_reproduction.json',dict(comparisons=reproduction,historical_reference_available=bool(reproduction),note='Compare the newly evaluated baseline against the supplied completed16GB-run native/prepared reference CSVs for this partition; report numerical drift explicitly.',
        review_numerical_drift=any(abs(x['mean_delta'])>.001 for x in reproduction if x['metric']=='dice')))
    # Fixed5000-update validation comparisons isolate the declared factors at the SAME budget.
    endpoint=[];controlled=[];training=[]
    for arm in ARMS:
        done=check_completed(out,protocol,arm,require_last=False);history=pd.read_csv(out/'runs'/arm/'validation_history.csv')
        final=history[history.step.eq(protocol['config']['optimizer_steps'])].iloc[0]
        training.append(dict(arm=arm,**ARMS[arm],best_additional_step=done['best_additional_step'],
            best_is_starting_checkpoint=done['best_additional_step']==0,steps=done['steps'],
            training_hours=done['active_wall_seconds']/3600,update_hours=done['successful_update_seconds']/3600,
            training_peak_allocated_gib=done['training_peak_allocated_gib'],training_peak_reserved_gib=done['training_peak_reserved_gib'],
            skipped_updates=done['skipped_updates'],fp32_retry_microbatches=done.get('fp32_retry_microbatches_successful_updates',0),sample_log_sha256=done['sample_log_sha256']))
        for grid in ['native','prepared']:
            endpoint.append(dict(arm=arm,grid=grid,additional_steps=int(final.step),
                                 **{m:float(final[grid+'_'+m]) for m in METRICS}))
    for a,b,factor in COMPARISONS:
        for grid in ['native','prepared']:
            n=protocol['config']['optimizer_steps']
            fa=check_frame(out/'runs'/a/'validation'/f'step_{n}'/(grid+'_per_case.csv'),protocol['val_ids'])
            fb=check_frame(out/'runs'/b/'validation'/f'step_{n}'/(grid+'_per_case.csv'),protocol['val_ids'])
            for metric in METRICS:
                controlled.append(dict(factor=factor,method_a=a,method_b=b,grid=grid,metric=metric,
                    delta_definition='A minus B at identical terminal additional update count',**interval(fa[metric],fb[metric])))
    if len({x['sample_log_sha256'] for x in training})!=1:raise ValueError('Conditions did not see identical ordered patches and augmentation!')
    write_csv(dest/'fixed_budget_validation_metrics.csv',endpoint)
    write_csv(dest/'controlled_fixed_budget_effects.csv',controlled);write_csv(dest/'training_efficiency.csv',training)
    native=pd.DataFrame(rows).query('grid == "native"')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for ax,key,title in zip(axes.ravel(),['dice','lesion_f1','avd_ml','ald','hd95_mm','small_lesion_micro_recall'],
        ['Dice','Lesion F1','Volume error (mL)','Lesion-count error','HD95 (mm; check coverage)','Small-lesion micro recall']):
        values=native[key].to_numpy();ax.bar(range(len(METHODS)),values,color=['#506c8a','#e39b3d','#3b8c72','#9c65a6','#5e9bc8'])
        ax.set_xticks(range(len(METHODS)),['Start','A','B','C','D']);ax.set_title(title);ax.margins(y=.2)
        for i,x in enumerate(values):
            if np.isfinite(x):ax.text(i,x,f'{x:.3f}',ha='center',va='bottom',fontsize=9)
    fig.suptitle(f'{partition.upper()} | {len(ids)} cases | native | selected checkpoints | '+('SMOKE ONLY' if protocol['smoke'] else 'One seed'))
    fig.tight_layout();fig.savefig(dest/'comparison.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for arm in ARMS:
        h=pd.read_csv(out/'runs'/arm/'validation_history.csv')
        for ax,key in zip(axes,['native_dice','native_lesion_f1']):ax.plot(h.step,h[key],marker='o',label=arm)
    for ax,title in zip(axes,['Validation native Dice','Validation native lesion F1']):
        ax.set_title(title);ax.set_xlabel('Additional successful updates');ax.set_ylim(0,1);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(dest/'validation_curves.png',dpi=150);plt.close(fig)
    columns=['label','dice','lesion_f1','avd_ml','ald','hd95_mm','hd95_mm_n_defined','small_lesion_micro_recall','parameters','network_gflops_fma2','inference_seconds','gpu_peak_allocated_gib']
    lines=['# Controlled L DWI+ADC fine-tuning study','',f'Partition: {partition}; n={len(ids)}; precision={protocol["config"]["precision"]}.',
        '**Technical smoke: NOT scientific results.**' if protocol['smoke'] else 'Four5000-update arms, one seed; all start from the exact same original selected checkpoint. Fresh AdamW in each arm.',
        '', '## Selected-checkpoint results','',
        '| Method | Dice | Lesion F1 | AVD mL | ALD | HD95 mm | Defined | Small-lesion recall |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in native.to_dict('records'):
        vals=[f'{row[k]:.4f}' for k in ['dice','lesion_f1','avd_ml','ald','hd95_mm']]
        lines.append('| '+' | '.join([row['label']]+vals+[f'{row["hd95_mm_n_defined"]}/{len(ids)}',f'{row["small_lesion_micro_recall"]:.4f}'])+' |')
    lines+=['','## Interpretation','',
        '- No augmentation. Both duplicate records0090 and0169 excluded;173 active training records. Empty masks retained in their original partitions.',
        '- A vs B changes learning rate; B vs C changes bottleneck dropout; B vs D changes weight decay. All patch/sample logs have identical SHA256.',
        '- Use fixed_budget_validation_metrics.csv and controlled_fixed_budget_effects.csv for SAME5000-update controlled comparisons. Selected-checkpoint comparisons include validation-based step selection and may select different steps.',
        '- Checkpoint candidates include the unmodified starting weights (additional step0). If no validation improvement occurs, best.pt intentionally remains step0. Every arm still executes all5000 updates.',
        '- Original checkpoint came from step33500 of a45000-update run. A5000-update branch is not a50000-update continuation of last.pt. Fresh optimizers reset moments in every arm.',
        '- Native scores are primary; prepared scores are supplementary. Checkpoints use the ORIGINAL prepared-validation-Dice selection convention; final method selection uses native validation Dice.',
        '- HD95 uses physical mm and max of directed95th-percentile surface distances. One-empty is undefined; report coverage. hd95_penalized_mm is a separately labelled diagonal-penalty sensitivity score.',
        '- Lesion F1 uses official ISLES26-connectivity and any-overlap matching. Small component<=1mL. Do not confuse case-average with pooled small-lesion recall.',
        '- Bootstrap intervals use2500 matched-patient resamples for fixed checkpoints; they do not capture training-seed variability. This is a screening study, not evidence of a universal optimum.',
        '- These50 test patients were examined before this study; report follow-up test history. Do not tune thresholds,dropout or condition choice using test results.',
        '- Network FLOPs: analytical estimate on96-cubed patch, FMA=2, declared supported operations. Dropout is inactive at inference. Full profile in profiles/L_DWI_ADC.json.',
        '- Inference timing includes steady-state sliding windows and prepared/native remapping/decisions. It excludes model/data I/O,warmup,metrics and plotting. GPU memory peak excludes display/driver allocations.',
        '', '## Same-case overlays','']
    for group in ['small_total_le_1ml','multifocal','large_total_gt10ml']:
        if group not in examples:continue
        cid=examples[group];lines.append(f'### {group}: {cid}\n')
        for method in METHODS:
            lines.append(f'[{LABELS[method]}](../{method}/overlays/{cid}.png)  ')
            if (work/method/'overlays'/(cid+'_zoom.png')).exists():lines.append(f'[Enlarged crop](../{method}/overlays/{cid}_zoom.png)  ')
    (dest/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (dest/'REPORT.html').write_text('<!doctype html><meta charset="utf-8"><title>ISLES fine-tuning</title><style>body{font:16px system-ui;max-width:1400px;margin:32px auto}table{border-collapse:collapse;font-size:13px}th,td{padding:9px;border-bottom:1px solid #ddd}img{max-width:100%}</style><h1>Controlled L DWI+ADC fine-tuning</h1><p>'+html.escape(partition.upper())+' | '+str(len(ids))+' patients | read REPORT.md for conventions and limitations.</p>'+native[columns].to_html(index=False,float_format=lambda x:f'{x:.4f}',border=0)+'<img src="comparison.png"><img src="validation_curves.png"><p><a href="method_summary.csv">All metrics</a> | <a href="controlled_fixed_budget_effects.csv">Controlled effects at5000 updates</a> | <a href="fixed_budget_validation_metrics.csv">Terminal validation scores</a> | <a href="training_efficiency.csv">Training efficiency</a> | <a href="REPORT.md">Notes and overlays</a></p>',encoding='utf-8')
    write_json(work/'COMPLETE.json',dict(study_signature=protocol['signature'],partition=partition,ids=ids,methods=METHODS,smoke=protocol['smoke']))
    print('Comparison ready:',dest/'REPORT.html',flush=True)
    return rows
