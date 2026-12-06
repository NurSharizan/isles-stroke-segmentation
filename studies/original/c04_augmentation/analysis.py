"""Matched two-policy results, uncertainty, lesion-size/error analysis and report."""
import csv,html
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from common import read_json,write_json,write_csv,finite_mean,METRICS,ROOT
from experiment import load,VARIANT
from statistics_tools import paired as compare,holm

def safe_table(frame):return frame.to_html(index=False,float_format=lambda x:f'{x:.5f}',escape=True)

def curves(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    run=Path(out)/'runs'/VARIANT
    if not(run/'validation_history.csv').exists():return
    with(run/'validation_history.csv').open(newline='',encoding='utf-8')as f:
        rows=list(csv.reader(f));width=len(rows[0])
        if any(len(r)!=width for r in rows):raise ValueError('Malformed validation history; inspect per-step summaries instead of shifted columns.')
    df=pd.read_csv(run/'validation_history.csv');loss=pd.read_csv(run/'training_loss.csv');selected=read_json(run/'best_selection.json')['step']
    fig,axs=plt.subplots(1,3,figsize=(14,4))
    axs[0].plot(loss.step,loss.loss.rolling(100,min_periods=1).mean());axs[0].set_ylabel('Dice+CE training loss (100-update mean)')
    for ax,metric in zip(axs[1:],['dice','lesion_f1']):
        for grid in ['prepared','native']:ax.plot(df.step,df[grid+'_'+metric],label='C04 '+grid)
        baseline=ROOT/'baseline_reference/validation_history.csv'
        with baseline.open(newline='',encoding='utf-8')as f:baseline_rows=list(csv.reader(f))
        if any(len(r)!=len(baseline_rows[0])for r in baseline_rows):raise ValueError('Archived control history has shifted columns; use per-step reference tables.')
        old=pd.read_csv(baseline)
        for grid in ['prepared','native']:ax.plot(old.step,old[grid+'_'+metric],ls=':',alpha=.7,label='C03 '+grid)
        ax.axvline(selected,ls='--',color='black',label='Selected checkpoint');ax.set_ylabel(metric);ax.set_ylim(0,1);ax.legend(fontsize=7)
    for ax in axs:ax.set_xlabel('Successful optimizer updates');ax.grid(alpha=.2)
    fig.suptitle('C04 augmentation/no-duplicates L; validation metrics are not voxel accuracy');fig.tight_layout();fig.savefig(Path(out)/'analysis/learning_curves.png',dpi=160);plt.close(fig)

def analyze_partition(out,p,partition):
    out=Path(out);root=out/'evaluations'/partition;dest=out/'analysis'/partition;dest.mkdir(parents=True,exist_ok=True)
    profile=read_json(out/'profiles/L_DWI_ADC.json');rows=[];paired=[];cohorts=[];size_rows=[];empty_rows=[];allcases=[]
    tables={}
    for method in ['C03_noaug','C04_aug']:
        complete=read_json(root/method/'COMPLETE.json')
        for grid in ['native','prepared']:
            df=pd.read_csv(root/method/f'{grid}_per_case.csv').set_index('case_id');tables[method,grid]=df
            if list(df.index)!=p['split'][partition]:raise ValueError('Wrong analysis patient sequence.')
            allcases.extend(df.assign(method=method,grid=grid).reset_index().to_dict('records'))
            row=dict(method=method,grid=grid,n_cases=len(df),parameters=profile['parameters'],gflops_96cubed_fma2=profile['arithmetic_gflops_fma2'],checkpoint_step=complete['selected_training_step'])
            for metric in METRICS:
                vals=df[metric].dropna().to_numpy(float);row[metric]=finite_mean(vals);row[metric+'_median']=float(np.median(vals))if len(vals)else float('nan');row[metric+'_sd']=float(np.std(vals,ddof=1))if len(vals)>1 else float('nan');row[metric+'_n_defined']=len(vals)
            row.update(positive_patient_dice=finite_mean(df.loc[df.reference_volume_ml>0,'dice']),
                hd95_one_empty_cases=int(df.hd95_status.eq('one_empty').sum()),
                missed_entire_positive_cases=int(((df.reference_volume_ml>0)&(df.predicted_voxels==0)).sum()),
                inference_seconds=float(df.inference_seconds.mean()),network_inference_seconds=float(df.network_inference_seconds.mean()),
                gpu_peak_allocated_gib=float(df.gpu_peak_allocated_gib.max()),gpu_peak_reserved_gib=float(df.gpu_peak_reserved_gib.max()))
            lesions=pd.read_csv(root/method/f'{grid}_per_lesion.csv')
            for group,frame in lesions.groupby('size_group'):
                size_rows.append(dict(method=method,grid=grid,size_group=group,reference_components=len(frame),detected_components=int(frame.detected.sum()),recall=float(frame.detected.mean())))
            for cid,r in df.loc[df.reference_volume_ml==0].iterrows():empty_rows.append(dict(method=method,grid=grid,case_id=cid,false_positive_volume_ml=r.predicted_volume_ml,false_positive_lesions=r.predicted_lesions,dice=r.dice,lesion_f1=r.lesion_f1))
            rows.append(row)
    # Native reference membership is fixed and shared; never choose examples by winner.
    ref=tables['C03_noaug','native'];vol=ref.reference_volume_ml
    groups={'small_total_le1ml':ref.index[(vol>0)&(vol<=1)].tolist(),'medium_total_1to10ml':ref.index[(vol>1)&(vol<=10)].tolist(),
        'large_total_gt10ml':ref.index[vol>10].tolist(),'multifocal':ref.index[ref.reference_lesions>1].tolist(),'empty_reference':ref.index[vol==0].tolist()}
    examples={}
    for group,ids in groups.items():
        if ids:
            frame=ref.loc[ids];key='reference_lesions'if group=='multifocal'else'reference_volume_ml'
            examples[group]=frame.sort_values(key,ascending=group not in ['multifocal','large_total_gt10ml']).index[0]
        for method in ['C03_noaug','C04_aug']:
            for grid in ['native','prepared']:
                frame=tables[method,grid].loc[ids];row=dict(cohort=group,method=method,grid=grid,n_cases=len(frame),hd95_n_defined=int(frame.hd95_mm.notna().sum()))
                for metric in METRICS:row[metric]=finite_mean(frame[metric])
                cohorts.append(row)
    for grid in ['native','prepared']:
        a=tables['C04_aug',grid];b=tables['C03_noaug',grid]
        for metric in ['dice','lesion_f1','avd_ml','ald','hd95_mm']:
            comparison=compare(a[metric],b[metric]);paired.append(dict(grid=grid,metric=metric,delta='C04 augmentation ON minus C03 OFF',**comparison))
    # The five native contrasts are the prespecified family. Prepared is supplementary.
    native=[r for r in paired if r['grid']=='native'];adjusted=holm([r['p_wilcoxon']for r in native])
    for r,v in zip(native,adjusted):r['p_holm_native_family5']=v
    write_csv(dest/'all_metrics.csv',rows);write_csv(dest/'native_comparison.csv',[r for r in rows if r['grid']=='native'])
    write_csv(dest/'all_per_case.csv',allcases);write_csv(dest/'paired_comparisons.csv',paired);write_csv(dest/'cohort_metrics.csv',cohorts);write_csv(dest/'lesion_size_recall.csv',size_rows)
    if empty_rows:write_csv(dest/'empty_reference_sensitivity.csv',empty_rows)
    else:(dest/'empty_reference_sensitivity.csv').write_text('method,grid,case_id,false_positive_volume_ml,false_positive_lesions,dice,lesion_f1\n')
    write_json(dest/'reference_cohorts.json',dict(groups=groups,examples=examples,small_case_definition='Nonempty native total reference volume<=1mL; distinct from component<=1mL pooled recall.'))
    errors=tables['C04_aug','native'].join(tables['C03_noaug','native'],lsuffix='_C04',rsuffix='_C03')
    error_rows=[]
    for cid,r in errors.iterrows():
        error_rows.append(dict(case_id=cid,dice_C04=r.dice_C04,dice_C03=r.dice_C03,dice_delta=r.dice_C04-r.dice_C03,
            lesion_f1_delta=r.lesion_f1_C04-r.lesion_f1_C03,reference_volume_ml=r.reference_volume_ml_C03,
            C04_lesion_tp=r.lesion_tp_C04,C04_lesion_fp=r.lesion_fp_C04,C04_lesion_fn=r.lesion_fn_C04,
            C03_lesion_tp=r.lesion_tp_C03,C03_lesion_fp=r.lesion_fp_C03,C03_lesion_fn=r.lesion_fn_C03,
            C04_voxel_precision=r.voxel_precision_C04,C04_voxel_recall=r.voxel_recall_C04))
    write_csv(dest/'patient_error_analysis.csv',sorted(error_rows,key=lambda r:r['dice_delta']))
    return pd.DataFrame(rows),pd.DataFrame(paired),examples

def analyze(out):
    out=Path(out);p=load(out);dest=out/'analysis';dest.mkdir(exist_ok=True)
    curves(out);sections=[];markdown=['# C04 augmentation-on/no-duplicates L experiment','',
        'This is one supplementary45k from-scratch L DWI+ADC experiment. It does not replace the completed four-model architecture/modality comparisons.',
        'Original augmentation ON;173 active training records;0090/0169 excluded;0150/0170 retained in training and0151 retained in validation. Seed2026, BF16,96³ patches, effective batch2, AdamW LR0.001/weight decay0.08, Dice+CE, constant LR.',
        'Only augmentation is the intended training intervention. Patient-choice RNG is matched; transformed patch acceptance may change final accepted centres. Fixed precision/no numerical fallback. One seed does not establish training-seed consistency.','']
    for partition in ['val','test']:
        if not(out/'evaluations'/partition/'COMPLETE.json').exists():continue
        frame,paired,examples=analyze_partition(out,p,partition);native=frame[frame.grid=='native']
        fields=['method','dice','lesion_f1','avd_ml','ald','hd95_mm','hd95_mm_n_defined','parameters','gflops_96cubed_fma2','inference_seconds','gpu_peak_allocated_gib']
        markdown+=['## '+partition,'',native[fields].to_string(index=False),'',
            'HD95 is defined only when applicable; both-empty=0, one-empty undefined. Coverage and separate diagonal-penalized sensitivity are reported. Native is primary; prepared is supplementary.',
            'Patient bootstrap95% intervals and paired Wilcoxon/Holm are conditional on these fixed checkpoints. They do not capture independent training-seed uncertainty.','']
        gallery=[]
        for group,cid in examples.items():
            if group not in ['small_total_le1ml','multifocal','large_total_gt10ml']:continue
            for method in ['C03_noaug','C04_aug']:
                rel=f'../evaluations/{partition}/{method}/overlays/{cid}.png';gallery.append(f'<figure><figcaption>{html.escape(partition+" "+group+" "+method+" "+cid)}</figcaption><img src="{rel}" width="700"></figure>')
                markdown.append(f'[{partition} {group} {method}: {cid}]({rel})')
        sections.append('<h2>'+partition+'</h2>'+safe_table(native[fields])+'<h3>Paired comparisons</h3>'+safe_table(paired[paired.grid=='native'])+''.join(gallery))
    done=read_json(out/'runs'/VARIANT/'completed.json')if(out/'runs'/VARIANT/'completed.json').exists()else{}
    profile=read_json(out/'profiles/L_DWI_ADC.json')if(out/'profiles/L_DWI_ADC.json').exists()else{}
    efficiency=dict(parameters=profile.get('parameters'),network_gflops_96cubed_fma2=profile.get('arithmetic_gflops_fma2'),
        training_peak_allocated_gib=done.get('training_peak_allocated_gib'),training_peak_reserved_gib=done.get('training_peak_reserved_gib'),
        training_update_hours=done.get('total_logged_update_seconds',0)/3600,training_active_wall_hours=done.get('training_active_wall_seconds',0)/3600,
        timing_scope='Per-case network+CPU native-grid mapping; excludes input disk/model loading, warmup, metrics and plots. Training memory and inference memory are separate.')
    write_json(dest/'efficiency_profile.json',efficiency)
    frozen=read_json(out/'FROZEN_TEST_PROTOCOL.json')if(out/'FROZEN_TEST_PROTOCOL.json').exists()else None
    markdown+=['','## Selection and limits','',str(frozen['selected_method'])+' selected by prepared validation Dice.'if frozen else'Test is locked until full validation and freeze.',
        p['test_history'],'Changing the reporting threshold, adding TTA or removing small components would be another experiment; they are OFF here.',
        'The original noaug control is freshly re-evaluated with the same code, inference precision, hardware/session and patients. Check control_reproduction.json before interpreting any improvement.',
        'No80% score or improvement is guaranteed. Report negative/mixed results. All required architecture/modality comparisons remain in the original four-model studies.','',
        '## Reproducible inference','',
        'python infer.py --checkpoint RESULTS/runs/L_DWI_ADC/best.pt --input DATA/cases/CASE.npz --output NEW_FOLDER/prediction.nii.gz','',
        '## Efficiency','',str(efficiency)]
    (dest/'REPORT.md').write_text('\n'.join(markdown),encoding='utf-8')
    prose=''.join('<p>'+html.escape(s)+'</p>'for s in markdown[:7])
    (dest/'REPORT.html').write_text('<!doctype html><html><head><meta charset="utf-8"><title>C04 matched augmentation experiment</title><style>body{font:15px system-ui;max-width:1250px;margin:30px auto;padding:15px}table{border-collapse:collapse}td,th{padding:7px;border:1px solid #ddd}img{max-width:100%}figure{margin:25px 0}pre{white-space:pre-wrap}</style></head><body><h1>C04 matched augmentation experiment</h1>'+prose+'<p>Mean Dice is segmentation overlap, not voxel accuracy. Native results are primary.</p><img src="learning_curves.png">'+''.join(sections)+'<h2>Selection, efficiency and limitations</h2><pre>'+html.escape('\n'.join(markdown[markdown.index('## Selection and limits'):]))+'</pre></body></html>',encoding='utf-8')
    print('Report:',dest/'REPORT.html',flush=True)
