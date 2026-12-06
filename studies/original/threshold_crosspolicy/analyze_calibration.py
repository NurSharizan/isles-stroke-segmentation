"""Tables, paired intervals, validation selection, Pareto and efficiency report."""
from pathlib import Path
import html
import numpy as np
import pandas as pd
from common import read_json,write_json,write_csv
from study_utils import METHODS,RECIPES,BASELINE,existing
from selection import choose,method_metrics
from statistics_tools import paired,holm

def analyze(out,p,partition):
    out=Path(out);work=out/'evaluations'/partition;dest=work/'comparison';dest.mkdir(parents=True,exist_ok=True)
    rows=[];tables={};all_rows=[];size_rows=[]
    for method,setting in METHODS.items():
        folder=work/method;complete=read_json(folder/'COMPLETE.json');existing(folder,folder/'COMPLETE.json',complete['identity'])
        profile=read_json(folder/'efficiency_profile.json')
        for grid in ['native','prepared']:
            df=pd.read_csv(folder/(grid+'_per_case.csv')).set_index('case_id')
            if not df.index.is_unique or set(df.index)!=set(p[partition+'_ids']):raise ValueError('Patient coverage changed.')
            df=df.loc[p[partition+'_ids']];tables[method,grid]=df;all_rows.extend(df.reset_index().to_dict('records'))
            row=dict(method=method,**setting,grid=grid,n_cases=len(df),**profile)
            for metric in ['dice','lesion_f1','avd_ml','ald','hd95_mm','hd95_penalized_mm','voxel_precision','voxel_recall','iou']:
                row[metric]=float(df[metric].mean());row[metric+'_median']=float(df[metric].median());row[metric+'_sd']=float(df[metric].std());row[metric+'_n_defined']=int(df[metric].notna().sum())
            sm=df.small_lesions.sum();row['small_micro_recall']=float(df.small_lesions_detected.sum()/sm)if sm else np.nan
            row['positive_patient_dice']=float(df.loc[df.target_voxels>0,'dice'].mean());row['empty_FP_volume_ml']=float(df.loc[df.target_voxels==0,'predicted_volume_ml'].sum())
            for key in ['inference_seconds','window_inference_seconds','transform_seconds','postprocess_seconds','threshold_seconds']:row[key]=float(df[key].mean())
            for key in ['gpu_peak_allocated_gib','gpu_peak_reserved_gib']:row[key]=float(df[key].max())
            rows.append(row)
            ls=pd.read_csv(folder/(grid+'_per_lesion.csv'))
            for name,sub in ls.groupby('size_group'):
                detected=int(sub.detected.astype(str).str.lower().eq('true').sum());size_rows.append(dict(method=method,grid=grid,size_group=name,reference_components=len(sub),detected_components=detected,recall=detected/len(sub)))
    metrics=pd.DataFrame(rows);metrics.to_csv(dest/'all_metrics.csv',index=False);pd.DataFrame(all_rows).to_csv(dest/'all_per_case.csv',index=False);pd.DataFrame(size_rows).to_csv(dest/'lesion_size_recall.csv',index=False)
    comparisons=[]
    for method in METHODS:
        if method==BASELINE:continue
        for metric in ['dice','lesion_f1','avd_ml','ald','hd95_mm']:
            a=tables[method,'native'];b=tables[BASELINE,'native'];comparisons.append(dict(method=method,baseline=BASELINE,metric=metric,delta='candidate minus control',**paired(a[metric],b[metric])))
    for r,adj in zip(comparisons,holm([r['p_wilcoxon']for r in comparisons])):r['p_holm_descriptive_family45']=adj
    pd.DataFrame(comparisons).to_csv(dest/'paired_comparisons_vs_control.csv',index=False)
    if partition=='val':
        selected=choose(work,p['val_ids']);write_json(dest/'VALIDATION_SELECTION.json',selected)
        pd.DataFrame(selected['rows']).to_csv(dest/'validation_eligibility_and_Pareto.csv',index=False)
    else:selected=read_json(out/'FROZEN_TEST_PROTOCOL.json')
    winner=selected['selected_method'];leader=selected.get('dice_only_leader',selected.get('dice_only_validation_leader'))
    native=metrics[metrics.grid.eq('native')].copy();native['validation_selected']=native.method.eq(winner)
    native.to_csv(dest/'main_native_comparison.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for recipe,group in native.groupby('recipe',sort=False):
        for ax,key,title in zip(axes.ravel(),['dice','lesion_f1','avd_ml','ald','hd95_mm','small_micro_recall'],['Dice','Lesion F1','Volume error, mL','Lesion-count error','HD95, mm: check coverage','Small-component recall']):
            ax.plot(group.threshold,group[key],marker='o',label=recipe);ax.set_title(title);ax.set_xlabel('Probability threshold');ax.grid(alpha=.2)
    for ax in axes.ravel():ax.legend(fontsize=8)
    fig.suptitle(f'{partition.upper()} | {len(p[partition+"_ids"])} patients | native space | ten fixed settings',fontsize=12)
    fig.tight_layout();fig.savefig(dest/'threshold_tradeoffs.png',dpi=170);plt.close(fig)
    columns=['method','dice','lesion_f1','avd_ml','ald','hd95_mm','hd95_mm_n_defined','small_micro_recall','parameters','network_gflops_fma2','inference_seconds','gpu_peak_allocated_gib','validation_selected']
    lines=['# TTA threshold and cross-policy ensemble study','',f'Partition={partition}, n={len(p[partition+"_ids"])}, BF16 inference; no training.',
        f'Validation-selected experiment setting: {winner}. Size-compliant single-model setting: {selected["selected_single_model_method"]}. Dice-only validation leader: {leader}; secondary tradeoff, not automatically deployed.',
        '',native[columns].to_string(index=False),'',
        'The ten settings were fixed in advance: two recipes x five thresholds. No ensemble-weight search or component removal. Primary selection protects lesionF1,HD95 and coverage,AVD,ALD,small-component recall and positive-patient Dice against the N_TTA0.50 control. If none improve Dice under these protections, the control remains selected.',
        'Native is primary, prepared supplementary. Every flip is undone before member logit margins are independently remapped to the native grid, followed by sigmoid and probability averaging. Float64 probability caches preserve strict threshold ties. Ties are background.',
        'These test patients were previously inspected. This is exploratory follow-up testing. All fixed test settings are displayed, but the test ranking does not change validation-selected deployment. Confidence intervals and Holm tests are descriptive for fixed checkpoints after selection, not training-seed uncertainty or pristine confirmation.',
        'HD95 one-empty is undefined. Report coverage; the separate diagonal-penalized score is not substituted into standard HD95. Small components<=1mL; case-mean and pooled component metrics differ.',
        'Parameters count distinct networks. N_TTA=2193675 parameters,2 passes/window; cross policy=4387350 parameters,4 passes/window and exceeds the primary2.2M single-model target. Network FLOPs are declared analytical FMA=2 costs for96^3, excluding CPU mapping/combination.',
        'Latency is a composed standalone estimate: sum of measured component full-volume inference and inverse flips plus separately measured recipe probability mapping/combination and both-grid threshold decisions. It excludes I/O,model switching/loading,warmup,metrics and overlays. Shared cached passes are fully charged to each recipe. Sequential models use maximum component GPU peak, not sum.',
        'See validation_eligibility_and_Pareto.csv for every rejection reason. Do not interpret a higher Dice with worse detection as improvement of all metrics. Empty-reference FP volume and positive-patient Dice are explicitly reported.',
        'Same-case qualitative overlays are in each method/overlays directory for reference-selected small,multifocal and large examples; all per-case binary NIfTI predictions are saved.',
        '**Technical smoke only, not scientific results.**'if p['smoke']else'No improvement,including failure to reach80%,is a valid outcome.']
    (dest/'REPORT.md').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    (dest/'REPORT.html').write_text('<!doctype html><meta charset="utf-8"><title>ISLES inference calibration</title><style>body{font:15px system-ui;margin:28px}table{border-collapse:collapse;font-size:12px}th,td{padding:7px;border:1px solid #ddd}img{max-width:100%}pre{white-space:pre-wrap}</style><h1>Threshold and cross-policy study</h1><p>Primary validation selection: '+html.escape(winner)+'</p><div style="overflow:auto">'+native[columns].to_html(index=False,float_format=lambda x:f'{x:.4f}')+'</div><img src="threshold_tradeoffs.png"><pre>'+html.escape('\n\n'.join(lines[6:]))+'</pre>',encoding='utf-8')
    write_json(dest/'STATUS.json',dict(status='COMPLETE',partition=partition,n_cases=len(p[partition+'_ids']),settings=10,training_performed=False,validation_selected=winner,smoke=p['smoke']))
    print('Report:',dest/'REPORT.html',flush=True)
