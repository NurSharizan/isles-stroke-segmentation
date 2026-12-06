"""Four requested analyses from saved full-model predictions, no retraining."""
import argparse,sys,html
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
from result_io import ROOT,read,write,sha,frame,materialize,verify_evaluation,external_output
from statistics_tools import paired,holm,summarize
from lesion_analysis import component_analysis,pool_counts,BINS,compute_metrics

MODELS=['L_DWI_ADC','M_DWI_ADC','L_DWI','SegResNet_DWI_ADC']
METRICS=['dice','lesion_f1','avd_ml','ald','hd95_mm','voxel_precision','voxel_recall']
PAIRS=[('L_DWI_ADC','M_DWI_ADC','decoder'),('L_DWI_ADC','L_DWI','modality'),('L_DWI_ADC','SegResNet_DWI_ADC','architecture')]

def plot_results(dest,tables,component_summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for model,df in tables.items():
        axes[0].scatter(df.reference_volume_ml,df.dice,s=18,alpha=.65,label=model)
        axes[1].plot(np.sort(df.dice.to_numpy()),np.arange(1,len(df)+1)/len(df),label=model)
        sub=component_summary[component_summary.model.eq(model)].set_index('size_bin')
        axes[2].plot(range(4),[sub.loc[b,'recall'] for b in BINS],marker='o',label=model)
    axes[0].set_xscale('symlog',linthresh=.1);axes[0].set_xlabel('Reference total lesion volume, mL');axes[0].set_ylabel('Patient Dice')
    axes[1].set_xlabel('Patient Dice');axes[1].set_ylabel('Cumulative fraction of patients')
    axes[2].set_xticks(range(4),['<0.1','0.1–1','>1–5','>5']);axes[2].set_xlabel('Reference component volume, mL');axes[2].set_ylabel('Component detection recall')
    for ax in axes:ax.set_ylim(0,1.03);ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(dest/'quality_and_size.png',dpi=180);plt.close(fig)

def qualitative(dest,data,tables,pred_roots,partition):
    """Data-driven failure examples, described as exploratory rather than selected successes."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    base=tables['L_DWI_ADC'];members={}
    small=base[(base.reference_volume_ml>0)&(base.reference_volume_ml<=1)]
    multi=base[base.reference_lesions>1];large=base[base.reference_volume_ml>10]
    for label,df in [('small',small),('multifocal',multi),('large',large)]:
        if len(df):members[label]=df.sort_values(['dice','reference_volume_ml']).index[0]
    for a,b,label in [('L_DWI_ADC','M_DWI_ADC','L_better_than_M'),('M_DWI_ADC','L_DWI_ADC','M_better_than_L'),
                      ('L_DWI_ADC','L_DWI','ADC_helps'),('L_DWI','L_DWI_ADC','ADC_hurts')]:
        delta=tables[a].dice-tables[b].dice
        if delta.max()>0:members[label]=delta.idxmax()
    members['largest_FP_count']=base.lesion_fp.idxmax()
    write(dest/'qualitative_cases.json',dict(selection='Observed failure/disagreement examples; exploratory, not clinical explanations.',cases=members))
    for label,cid in members.items():
        with np.load(Path(data)/'cases'/f'{cid}.npz',allow_pickle=False) as z:
            truth=z['original_mask'].astype(bool);a=z['original_mask_affine'].copy();image=z['image'][0].copy();pa=z['affine'].copy()
        from scipy.ndimage import affine_transform
        t=np.linalg.inv(pa)@a
        image=affine_transform(image,t[:3,:3],t[:3,3],output_shape=truth.shape,order=1,mode='constant',prefilter=False)
        zidx=int(np.argmax(truth.sum((0,1)))) if truth.any() else truth.shape[2]//2
        fig,axes=plt.subplots(1,5,figsize=(16,4));spacing=np.linalg.norm(a[:3,:3],axis=0);aspect=spacing[1]/spacing[0]
        for ax in axes:ax.imshow(image[:,:,zidx].T,cmap='gray',origin='lower',vmin=-2,vmax=3,aspect=aspect);ax.axis('off')
        axes[0].set_title('DWI + supplied mask');gt=truth[:,:,zidx].T
        rgba=np.zeros(gt.shape+(4,));rgba[gt]=[0,.4,1,.8];axes[0].imshow(rgba,origin='lower',aspect=aspect)
        for ax,model in zip(axes[1:],MODELS):
            pred=np.asanyarray(nib.load(pred_roots[model]/'predictions'/f'{cid}_native_prediction.nii.gz').dataobj)>0
            pr=pred[:,:,zidx].T;rgb=np.zeros(gt.shape+(4,));rgb[gt&pr]=[0,1,0,.8];rgb[gt&~pr]=[0,.4,1,.8];rgb[~gt&pr]=[1,0,0,.8]
            ax.imshow(rgb,origin='lower',aspect=aspect);ax.set_title(f'{model}\nDice {tables[model].loc[cid,"dice"]:.3f}',fontsize=9)
        fig.suptitle(f'{partition}: {label} | {cid}, native slice {zidx}\nGreen overlap; blue missed reference; red extra prediction. Array view, not clinical orientation.',fontsize=10)
        fig.tight_layout();fig.savefig(dest/f'overlay_{label}_{cid}.png',dpi=160);plt.close(fig)

def analyze_models(data,results,out,partition='test',centres=None,tables_only=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);split=read(ROOT/'reference_split.json');ids=split[partition]
    results=Path(results);tables={};checks={};folders={};summary=[];stats=[];profiles=[]
    for model in MODELS:
        folder=results/'evaluations'/partition/model;folders[model]=folder
        checks[model]=verify_evaluation(folder);df=frame(folder/'native_per_case.csv',ids);tables[model]=df
        if not set(['dice','lesion_f1','avd_ml','ald','hd95_mm','reference_volume_ml','lesion_fp','lesion_fn'])<=set(df):raise ValueError('Required per-case columns missing: '+model)
        cfg=results/'runs'/model/'config.json'
        if cfg.exists():
            c=read(cfg);precision=c.get('settings',{}).get('precision')
            if precision!='bf16':raise ValueError('This primary analysis expects the NEW BF16 cohort, not historical FP16 runs.')
        for metric in METRICS:summary.append(dict(model=model,metric=metric,n_cases=len(df),**summarize(df[metric])))
        if (folder/'efficiency_profile.json').is_file():profiles.append(dict(model=model,profile=read(folder/'efficiency_profile.json')))
    for a,b,label in PAIRS:
        for metric in METRICS:
            row=dict(comparison=label,model_a=a,model_b=b,metric=metric,delta='A minus B',
                     higher_better=metric not in ['avd_ml','ald','hd95_mm'],**paired(tables[a][metric],tables[b][metric]))
            row['a_wins']=row['a_higher'] if row['higher_better'] else row['b_higher'];row['b_wins']=row['b_higher'] if row['higher_better'] else row['a_higher'];stats.append(row)
    # Primary family = three required comparisons x Dice/F1. Exploratory metrics separate.
    for primary in [True,False]:
        subset=[r for r in stats if (r['metric'] in ['dice','lesion_f1'])==primary]
        for r,p in zip(subset,holm([r['p_wilcoxon']for r in subset])):r['p_holm']=p;r['family']='six primary comparisons' if primary else 'exploratory secondary metrics'
    pd.DataFrame(summary).to_csv(out/'metric_distributions.csv',index=False);pd.DataFrame(stats).to_csv(out/'paired_statistics.csv',index=False)
    pd.concat([df.reset_index().assign(model=m) for m,df in tables.items()]).to_csv(out/'all_models_per_case.csv',index=False)
    write(out/'integrity_checks.json',checks);write(out/'archived_efficiency_profiles.json',profiles)
    if tables_only:
        write(out/'STATUS.json',dict(status='PARTIAL_TABLES_ONLY',small_lesion_F1='not computed',reason='Native prediction masks and prepared ground truths required.'))
        return
    if data is None:raise ValueError('Prepared data required for all four complete analyses.')
    data=Path(data)
    if read(data/'split.json')!=split:raise ValueError('Prepared split differs.')
    all_components=[];counts=[];failures=[];verified=0
    for i,cid in enumerate(ids,1):
        with np.load(data/'cases'/f'{cid}.npz',allow_pickle=False) as z:
            truth=z['original_mask'].copy();affine=z['original_mask_affine'].copy()
        for model in MODELS:
            path=folders[model]/'predictions'/f'{cid}_native_prediction.nii.gz'
            ni=nib.load(path);pred=np.asanyarray(ni.dataobj)
            if pred.shape!=truth.shape or not np.allclose(ni.affine,affine,atol=1e-5,rtol=1e-6):raise ValueError('Native geometry mismatch: '+str(path))
            score,_=compute_metrics(pred,truth,affine)
            for metric in ['dice','lesion_f1','avd_ml','ald','hd95_mm']:
                old=float(tables[model].loc[cid,metric]);new=score[metric]
                if not ((not np.isfinite(old) and not np.isfinite(new))or np.isclose(old,new,atol=2e-5,rtol=2e-5)):
                    raise ValueError(f'Recalculated {metric} disagrees for {model}/{cid}: {old}, {new}')
            rows,cs=component_analysis(pred,truth,affine)
            all_components.extend(dict(model=model,case_id=cid,**r)for r in rows)
            counts.extend(dict(model=model,case_id=cid,**r)for r in cs)
            failures.append(dict(model=model,case_id=cid,**score,fully_missed_positive=bool(truth.any() and not pred.any()),
                reference_count=score['reference_lesions'],multifocal=score['reference_lesions']>1,
                extra_prediction_voxels=int(((pred>0)&(truth==0)).sum()),missed_reference_voxels=int(((truth>0)&(pred==0)).sum())))
            verified+=1
        print(f'Native prediction audit and component analysis {i}/{len(ids)}: {cid}',flush=True)
    lf=pd.DataFrame(all_components);ct=pd.DataFrame(counts);fd=pd.DataFrame(failures)
    lf.to_csv(out/'component_details.csv',index=False);ct.to_csv(out/'component_counts_by_patient.csv',index=False);fd.to_csv(out/'failure_details.csv',index=False)
    pooled=[]
    for (m,b),group in ct.groupby(['model','size_bin']):
        matched=lf[(lf.model==m)&lf.kind.eq('reference')&lf.detected.eq(True)&((lf.volume_ml<=1)if b=='small_le1ml' else lf.size_bin.eq(b))]
        pooled.append(dict(model=m,size_bin=b,**pool_counts(group.to_dict('records')),
            matched_union_dice_mean=matched.matched_union_dice.mean(),matched_union_volume_error_ml_mean=matched.matched_union_volume_error_ml.mean(),n_matched=len(matched)))
    ps=pd.DataFrame(pooled);ps.to_csv(out/'size_attributed_F1_and_recall.csv',index=False)
    small_pairs=[]
    for b in BINS+['small_le1ml']:
        a=ct[ct.model.eq('L_DWI_ADC')&ct.size_bin.eq(b)].set_index('case_id').loc[ids]
        c=ct[ct.model.eq('M_DWI_ADC')&ct.size_bin.eq(b)].set_index('case_id').loc[ids]
        rng=np.random.default_rng(2026);ix=rng.integers(0,len(ids),(5000,len(ids)))
        aa=a[['tp','fn','fp']].to_numpy()[ix].sum(1);cc=c[['tp','fn','fp']].to_numpy()[ix].sum(1)
        da=2*aa[:,0]+aa[:,1]+aa[:,2];dc=2*cc[:,0]+cc[:,1]+cc[:,2]
        ba=np.divide(2*aa[:,0],da,out=np.full(5000,np.nan),where=da>0)
        bc=np.divide(2*cc[:,0],dc,out=np.full(5000,np.nan),where=dc>0)
        finite=ba-bc;finite=finite[np.isfinite(finite)];observed=pool_counts(a.to_dict('records'))['size_attributed_f1']-pool_counts(c.to_dict('records'))['size_attributed_f1']
        small_pairs.append(dict(size_bin=b,L_minus_M_size_attributed_F1=observed,ci_low=np.quantile(finite,.025)if len(finite)else np.nan,ci_high=np.quantile(finite,.975)if len(finite)else np.nan,
            finite_bootstrap_samples=len(finite),bootstrap_unit='patient cluster; fixed checkpoints'))
    pd.DataFrame(small_pairs).to_csv(out/'decoder_size_F1_paired_intervals.csv',index=False)
    base=tables['L_DWI_ADC'];cohorts={
        'small_total_le1ml':base.index[(base.reference_volume_ml>0)&(base.reference_volume_ml<=1)].tolist(),
        'multifocal':base.index[base.reference_lesions>1].tolist(),
        'large_total_gt10ml':base.index[base.reference_volume_ml>10].tolist(),
        'empty_reference':base.index[base.reference_volume_ml==0].tolist()}
    if centres:
        cs=pd.read_excel(centres)if str(centres).lower().endswith('.xlsx')else pd.read_csv(centres)
        if not {'case_id','center'}<=set(cs) or not cs.case_id.is_unique:raise ValueError('Centre file must have unique case_id and center columns.')
        if not set(ids)<=set(cs.case_id):raise ValueError('Missing acquisition centres for selected patients.')
        for center,g in cs[cs.case_id.isin(ids)].groupby('center'):cohorts['center_'+str(center)]=g.case_id.tolist()
    cohort_rows=[];cohort_pairs=[]
    for name,members in cohorts.items():
        for model in MODELS:
            df=tables[model].loc[members]
            for metric in METRICS:cohort_rows.append(dict(cohort=name,model=model,metric=metric,n_cases=len(df),**summarize(df[metric])))
        if members:
            for metric in ['dice','lesion_f1']:
                cohort_pairs.append(dict(cohort=name,metric=metric,**paired(tables['L_DWI_ADC'].loc[members,metric],tables['M_DWI_ADC'].loc[members,metric])))
    pd.DataFrame(cohort_rows).to_csv(out/'case_cohort_metrics.csv',index=False);pd.DataFrame(cohort_pairs).to_csv(out/'decoder_case_cohort_intervals.csv',index=False)
    qualitative(out,data,tables,folders,partition);plot_results(out,tables,ps)
    overview=[];profile_map={r['model']:r['profile']for r in profiles}
    for model in MODELS:
        d=tables[model];sm=ps[ps.model.eq(model)&ps.size_bin.eq('small_le1ml')].iloc[0]
        if model not in profile_map:raise FileNotFoundError('Missing required efficiency_profile.json for '+model)
        ep=profile_map[model];done=read(results/'runs'/model/'completed.json')
        val=frame(results/'evaluations/val'/model/'native_per_case.csv',split['val'])
        overview.append(dict(model=model,validation_dice=val.dice.mean(),selected_original_step=done['best_step'],
            dice=d.dice.mean(),lesion_f1=d.lesion_f1.mean(),avd_ml=d.avd_ml.mean(),ald=d.ald.mean(),small_component_recall=sm.recall,
            small_size_attributed_F1=sm.size_attributed_f1,small_components=int(sm.reference_components),
            hd95_mm=d.hd95_mm.mean(),hd95_defined=int(d.hd95_mm.notna().sum()),n_cases=len(d),
            parameters=ep['parameters'],GFLOPs_96cubed_FMA2=ep['arithmetic_gflops_fma2'],
            mean_inference_seconds=d.inference_seconds.mean(),peak_inference_allocated_gib=d.gpu_peak_allocated_gib.max(),
            peak_inference_reserved_gib=d.gpu_peak_reserved_gib.max(),
            peak_training_allocated_gib=done['training_peak_allocated_gib'],peak_training_reserved_gib=done['training_peak_reserved_gib']))
    pd.DataFrame(overview).to_csv(out/'main_comparison.csv',index=False)
    sr=next(r for r in small_pairs if r['size_bin']=='small_le1ml')
    if not np.isfinite(sr['ci_low']):small_conclusion='Insufficient component evidence for an interval.'
    elif sr['ci_low']>0:small_conclusion='The patient-bootstrap interval supports higher size-attributed small-component F1 for L in this fixed-model comparison.'
    elif sr['ci_high']<0:small_conclusion='The patient-bootstrap interval supports higher size-attributed small-component F1 for M in this fixed-model comparison.'
    else:small_conclusion='The interval includes zero: this comparison does not establish a clear small-component F1 advantage for either decoder.'
    finding=f"Small components <=1mL: L minus M exploratory size-attributed F1={sr['L_minus_M_size_attributed_F1']:.4f}, 95% patient interval [{sr['ci_low']:.4f}, {sr['ci_high']:.4f}]. {small_conclusion}"
    cohort_f1=next((r for r in cohort_pairs if r['cohort']=='small_total_le1ml'and r['metric']=='lesion_f1'),None)
    if cohort_f1:finding+=f" Original case-wise small-total-volume F1: n={cohort_f1['n_pairs']}, L minus M={cohort_f1['mean_delta']:.4f}, interval [{cohort_f1['ci_low']:.4f}, {cohort_f1['ci_high']:.4f}]."
    missed=fd[fd.fully_missed_positive].groupby('model').case_id.apply(list).to_dict()
    write(out/'research_question_answer.json',dict(small_component_comparison=sr,small_case_original_F1=cohort_f1,
        interpretation=small_conclusion,whole_positive_cases_missed=missed,
        required_model_comparisons=[r for r in stats if r['metric']in['dice','lesion_f1']],
        evidence_scope='Fixed checkpoints and this cohort; size-attributed F1 exploratory, case-cohort F1 original counting. Not multi-seed external validation.'))
    text=['# Four-model native-space analysis','',f'Partition {partition}: {len(ids)} identical patients per model. All {verified} prediction/mask pairs recalculated and checked.',
          '',pd.DataFrame(overview).to_string(index=False),'',
          finding,'Whole positive cases missed by model: '+str(missed),
          'Small-total-volume case-cohort F1 uses the original case-wise metric. Size-attributed component F1 is exploratory: TP/FN binned by reference size, unmatched FP by predicted size, with full-mask any-overlap matching first. It is not an official new ISLES metric.',
          'An improvement claim for small-infarct F1 must cite its definition, lesion/patient counts and paired interval. If the interval crosses zero, report uncertainty rather than asserting decoder superiority.',
          'Matched-union Dice averages detected reference lesions only; missed lesions are reported separately. Merges can contribute the same predicted component to multiple references. No one-to-one assumption.',
          'Patient bootstrap and Wilcoxon results concern fixed models, not independent training-seed generalization. Holm primary family contains 3 comparisons x 2 metrics. Tests are descriptive exploratory follow-up after prior test exposure.',
          'HD95 one-empty is undefined; coverage accompanies means. No diagonal penalty is substituted into standard HD95.',
          'Annotated failure examples are observed disagreements, not clinical diagnoses. Acquisition-centre analysis is skipped unless case_id,center metadata is supplied.',
          'See paired_statistics.csv, size_attributed_F1_and_recall.csv, decoder_size_F1_paired_intervals.csv, case_cohort_metrics.csv and failure_details.csv.']
    (out/'REPORT.md').write_text('\n\n'.join(text)+'\n',encoding='utf-8')
    (out/'REPORT.html').write_text('<meta charset="utf-8"><h1>Four-model analysis</h1>'+pd.DataFrame(overview).to_html(index=False)+'<img style="max-width:100%" src="quality_and_size.png"><pre>'+html.escape('\n\n'.join(text[4:]))+'</pre>',encoding='utf-8')
    write(out/'STATUS.json',dict(status='COMPLETE',partition=partition,patient_count=len(ids),prediction_pairs_recomputed=verified,centres_included=bool(centres)))

def analyze_empty(source,out,label):
    """Counterfactual 24-positive selection is sensitivity analysis, never replaces best.pt."""
    source=Path(source);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    ids=read(ROOT/'reference_split.json')['val'];empty='sub-strokecase0151';positive=[x for x in ids if x!=empty]
    baseline=source/'evaluations/val/baseline';rows=[];selected=[]
    arms=[p for p in (source/'runs').iterdir()if p.is_dir()and(p/'validation_history.csv').exists()]
    if not arms:raise FileNotFoundError('No fine-tuning validation histories: '+str(source))
    for arm in sorted(arms):
        history=pd.read_csv(arm/'validation_history.csv');done=read(arm/'completed.json')
        for grid in ['native','prepared']:
            for step in sorted(history.step.astype(int).unique()):
                path=(baseline if step==0 else arm/'validation'/f'step_{step}')/(grid+'_per_case.csv')
                df=frame(path,ids);er=df.loc[empty]
                if float(er.target_voxels)!=0:raise ValueError('0151 is not empty in the supplied reference.')
                rows.append(dict(study=label,arm=arm.name,grid=grid,step=int(step),mean_25=float(df.dice.mean()),mean_positive_24=float(df.loc[positive].dice.mean()),
                    empty_dice=float(er.dice),empty_predicted_voxels=int(er.predicted_voxels),empty_predicted_volume_ml=float(er.predicted_volume_ml),
                    empty_lesion_fp=int(er.lesion_fp),empty_vs_perfect_mean_penalty_pp=(1-float(er.dice))*100/25))
            subset=[r for r in rows if r['arm']==arm.name and r['grid']==grid]
            best25=max(subset,key=lambda r:r['mean_25']);best24=max(subset,key=lambda r:r['mean_positive_24'])
            recorded=int(done['best_additional_step'])
            if grid=='prepared' and recorded!=best25['step']:raise ValueError('Saved checkpoint selection disagrees with original prepared mean: '+arm.name)
            selected.append(dict(study=label,arm=arm.name,grid=grid,recorded_best_additional_step=recorded,
                best25_step=best25['step'],sensitivity_only_best24_step=best24['step'],selection_changes_if_empty_excluded=best25['step']!=best24['step']))
    pd.DataFrame(rows).to_csv(out/'empty_mask_per_step.csv',index=False);pd.DataFrame(selected).to_csv(out/'selection_sensitivity.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    df=pd.DataFrame(rows)
    for arm,g in df[df.grid.eq('native')].groupby('arm'):
        axes[0].plot(g.step,g.mean_25,marker='o',label=arm);axes[1].plot(g.step,g.mean_positive_24,marker='o',label=arm)
    for ax,title in zip(axes,['Original 25-patient mean','24 positive patients: sensitivity only']):ax.set_title(title);ax.set_xlabel('Additional updates');ax.set_ylabel('Native Dice');ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/'empty_mask_sensitivity.png',dpi=170);plt.close(fig)
    changed=[r['arm']for r in selected if r['grid']=='prepared'and r['selection_changes_if_empty_excluded']]
    (out/'REPORT.md').write_text(f'# Empty-mask sensitivity: {label}\n\nAll 25 original validation patients retained. Original prepared-Dice checkpoint selections verified. Counterfactual exclusion is descriptive only; no files or selections changed.\n\nTwo or three positive voxels against an empty mask can change its Dice from 1 to 0, changing the 25-case mean by four percentage points. Both mean_25 and mean_positive_24 are reported at every saved validation step, with actual FP volume/count.\n\nUnder a hypothetical positive-only prepared-Dice rule, the selected additional step would change for these arms: {changed}. This does not retrospectively authorize changing reported checkpoints. See selection_sensitivity.csv for native and prepared results.\n',encoding='utf-8')
    write(out/'STATUS.json',dict(status='COMPLETE',label=label,arms=len(arms),saved_selection_changed=False))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--tables-only',action='store_true');a=p.parse_args()
    c=read(a.config);out=external_output(c['output'],[c['prepared_data'],c['trained_results']]);out.mkdir(parents=True,exist_ok=True)
    primary=materialize(c['trained_results'],out/'imported/primary')
    analyze_models(c['prepared_data'],primary,out/'analysis/four_models',centres=c.get('centres_csv'),tables_only=a.tables_only)
    statuses=[]
    for entry in c.get('fine_tuning_results',[]):
        if not entry.get('path'):continue
        src=materialize(entry['path'],out/'imported'/entry['label'])
        analyze_empty(src,out/'analysis/empty_masks'/entry['label'],entry['label']);statuses.append(entry['label'])
    write(out/'analysis/ANALYSIS_COVERAGE.json',dict(four_model_status='PARTIAL'if a.tables_only else'COMPLETE',empty_mask_studies_analyzed=statuses,
        empty_mask_status='COMPLETE'if statuses else'MISSING_INPUT',note='No new training in this command. If no A-D archive supplied, analysis 4 remains explicitly missing.'))
    print('Analysis output:',out/'analysis',flush=True)

if __name__=='__main__':main()
