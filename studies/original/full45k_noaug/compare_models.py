"""Matched-patient tables, descriptive paired intervals and plots; no invented scores."""
import argparse
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
from common import METRICS,LOWER_BETTER,read_json,write_csv,write_json,sha

VARIANTS=['L_DWI_ADC','M_DWI_ADC','L_DWI','SegResNet_DWI_ADC']

def number(value,digits=4):
    try:return f'{float(value):.{digits}f}' if np.isfinite(float(value)) else 'undefined'
    except (ValueError,TypeError):return 'not recorded'

def paired_interval(a,b,seed=2026):
    delta=np.asarray(a,float)-np.asarray(b,float);delta=delta[np.isfinite(delta)]
    if not len(delta):return dict(n_pairs=0,mean_delta=None,ci_low=None,ci_high=None)
    rng=np.random.default_rng(seed);boot=delta[rng.integers(0,len(delta),size=(2500,len(delta)))].mean(axis=1)
    return dict(n_pairs=len(delta),mean_delta=float(delta.mean()),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)))

def compare(results):
    results=Path(results);protocol=read_json(results/'protocol.json');ids=protocol['ids'];tables={};complete={};profiles={}
    for variant in VARIANTS:
        folder=results/variant;record=read_json(folder/'COMPLETE.json')
        if record['ids']!=ids or record['split']!=protocol['split'] or record['smoke']!=protocol['smoke']:raise ValueError('Model patient/protocol mismatch.')
        complete[variant]=record
        for name,checksum in record['output_hashes'].items():
            if sha(folder/name)!=checksum:raise ValueError('Changed result CSV: '+str(folder/name))
        profile=folder/'efficiency_profile.json';profiles[variant]=read_json(profile) if profile.exists() else {}
        for grid in ['prepared','native']:
            df=pd.read_csv(folder/f'{grid}_per_case.csv')
            if len(df)!=len(ids) or df.case_id.duplicated().any() or set(df.case_id)!=set(ids):raise ValueError('Patient coverage differs: '+variant)
            tables[variant,grid]=df.set_index('case_id').loc[ids]
    fingerprints={r['data_fingerprint'] for r in complete.values()}
    environments={str(sorted(r['environment'].items())) for r in complete.values()}
    sources={str(sorted(r['source_hashes'].items())) for r in complete.values()}
    if len(fingerprints)!=1 or len(environments)!=1 or len(sources)!=1:raise ValueError('Data, source or GPU/software differs across models; do not pool these runs.')
    out=results/'comparison';out.mkdir(exist_ok=True);rows=[];pairs=[];allcases=[];sizes=[]
    for variant in VARIANTS:
        rec=complete[variant];prof=profiles[variant]
        for grid in ['prepared','native']:
            summary=rec['summary'][grid];df=tables[variant,grid]
            row=dict(model=variant,grid=grid,split=protocol['split'],smoke=protocol['smoke'],checkpoint_step=rec['checkpoint_step'],
                inference_precision=rec['precision'],parameters=rec['parameters'],**summary)
            row['small_lesion_micro_recall']=(float(df.small_lesions_detected.sum()/df.small_lesions.sum()) if df.small_lesions.sum() else None)
            row['peak_allocated_max_gib']=float(df.gpu_peak_allocated_gib.max());row['peak_reserved_max_gib']=float(df.gpu_peak_reserved_gib.max())
            for k in ['convolution_gmacs','convolution_only_gflops_fma2','arithmetic_gflops_fma2','fvcore_gflops_fma1','fvcore_complete_supported_ops']:
                row[k]=prof.get(k)
            rows.append(row)
            for cid,r in df.iterrows():allcases.append(dict(r.to_dict(),model=variant,grid=grid,case_id=cid))
            lesion_file=results/variant/f'{grid}_per_lesion.csv'
            if lesion_file.exists():
                lf=pd.read_csv(lesion_file)
                for group,subset in lf.groupby('size_group'):
                    detected=subset.detected.astype(str).str.lower().eq('true').sum()
                    sizes.append(dict(model=variant,grid=grid,size_group=group,reference_lesions=len(subset),detected_lesions=int(detected),recall=float(detected/len(subset))))
    for a,b in itertools.combinations(VARIANTS,2):
        for grid in ['prepared','native']:
            for metric in METRICS:
                x=tables[a,grid][metric].to_numpy(float);y=tables[b,grid][metric].to_numpy(float)
                good=np.isfinite(x)&np.isfinite(y);delta=x[good]-y[good]
                interval=paired_interval(x,y)
                pairs.append(dict(model_a=a,model_b=b,grid=grid,metric=metric,delta_definition='A minus B',
                    better_sign='negative' if metric in LOWER_BETTER else 'positive',**interval,
                    a_better_cases=int((delta<0).sum()) if metric in LOWER_BETTER else int((delta>0).sum()),ties=int((delta==0).sum())))
    write_csv(out/'model_summary.csv',rows);write_csv(out/'all_models_per_case.csv',allcases)
    write_csv(out/'paired_differences.csv',pairs);write_csv(out/'lesion_size_recall.csv',sizes)
    write_json(out/'comparison.json',dict(protocol=protocol,models=rows,paired=pairs,lesion_size_recall=sizes))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels=['L DWI+ADC','M DWI+ADC','L DWI','SegResNet DWI+ADC'];colors=['#3173ad','#e39a3e','#51a17a','#9271b4']
    for grid in ['prepared','native']:
        fig,axes=plt.subplots(2,3,figsize=(13,7))
        for ax,metric,title in zip(axes.ravel(),['dice','lesion_f1','avd_ml','ald','hd95_mm','hd95_penalized_mm'],
            ['Dice (higher better)','Lesion F1 (higher better)','AVD, mL (lower better)','Lesion count difference (lower better)','HD95, mm (defined cases only)','Penalized HD95 sensitivity score, mm']):
            vals=[np.asarray(tables[v,grid][metric],float) for v in VARIANTS]
            means=[np.nanmean(x) if np.isfinite(x).any() else np.nan for x in vals]
            ax.bar(np.arange(4),means,color=colors);ax.set_xticks(np.arange(4),labels,rotation=20,ha='right',fontsize=8);ax.set_title(title,fontsize=10)
            for i,(m,x) in enumerate(zip(means,vals)):
                if np.isfinite(m):ax.annotate(f'{m:.3f}\nn={np.isfinite(x).sum()}',(i,m),ha='center',va='bottom',fontsize=8)
            ax.margins(y=.2)
        fig.suptitle(f'{protocol["split"].upper()} | {grid} grid | n={len(ids)} | '+('SMOKE: not performance evidence' if protocol['smoke'] else 'Validation-selected best checkpoints; same patients'))
        fig.tight_layout();fig.savefig(out/f'{grid}_comparison.png',dpi=160);plt.close(fig)
    lines=['# Four full-budget trained models: matched-patient evaluation','',
        f'Split: **{protocol["split"]}**, **{len(ids)} patients**, inference setting **{protocol["precision"]}**. No training, no augmentation at inference.',
        '**Technical smoke only: these two-case scores must not be used as reported model performance.**' if protocol['smoke'] else 'These are local evaluation results on the supplied annotations, not an official ISLES challenge submission.',
        '', '## Read these files','',
        '- `model_summary.csv`: every metric, coverage, model size, FLOP estimates, mean inference time and GPU memory.',
        '- `all_models_per_case.csv`: every patient, model and grid; `paired_differences.csv`: all six model pairs.',
        '- `lesion_size_recall.csv`: component recall in <=1 mL, 1–10 mL and >10 mL bins.',
        '- `prepared_comparison.png` and `native_comparison.png`: overview plots.',
        '', '## Main scores','']
    for grid in ['prepared','native']:
        lines += [f'### {grid.capitalize()} grid','', '| Model | Dice | Lesion F1 | AVD mL | ALD | HD95 mm | HD95 defined | One-empty |','|---|---:|---:|---:|---:|---:|---:|---:|']
        for r in [r for r in rows if r['grid']==grid]:
            lines.append('| '+' | '.join([r['model']]+[number(r[k]) for k in ['dice','lesion_f1','avd_ml','ald','hd95_mm']]+[f'{r["hd95_mm_n_defined"]}/{len(ids)}',str(r['one_empty_cases'])])+' |')
        lines += ['',f'![{grid} comparison]({grid}_comparison.png)','']
    lines += ['## Efficiency and checkpoint consistency','',
        '| Model | Parameters | Inference | Seconds/case mean | GPU allocated max GiB | Conv GFLOPs (FMA=2) |','|---|---:|---|---:|---:|---:|']
    for r in [r for r in rows if r['grid']=='prepared']:
        lines.append('| '+' | '.join([r['model'],str(r['parameters']),r['inference_precision'],number(r['inference_seconds'],2),number(r['peak_allocated_max_gib'],2),number(r['convolution_only_gflops_fma2'],2)])+' |')
    lines += ['', 'Timing includes GPU windows, transfers and CPU blending; includes native remapping/decisions; excludes file loading, metrics and plotting. Two warmup patches are excluded. Profiles use batch 1 and a 96-cubed patch, include the actually executed auxiliary heads, and report unsupported operations. Conv-only FLOPs exclude normalization/activation. A partial fvcore estimate is not an exact total FLOP count.', '']
    for variant in VARIANTS:
        chk=complete[variant]['checkpoint_comparison'];prof=profiles[variant]
        if chk['directly_comparable']:
            lines.append(f'- {variant}: stored checkpoint validation Dice {number(chk["original_checkpoint_validation_dice"])}; rerun-minus-stored {number(chk["difference_from_original_validation_dice"])}.'+(' Review numerical/implementation drift before claiming improvement.' if chk['review_numerical_drift'] else ''))
        if not prof:lines.append(f'- {variant}: FLOP profile not run (technical smoke only).')
        elif prof.get('fvcore_error'):lines.append(f'- {variant}: fvcore profiling failed: {prof["fvcore_error"]}. Exact convolution-only count remains available.')
        elif not prof.get('fvcore_complete_supported_ops'):lines.append(f'- {variant}: fvcore is partial; unsupported operators: {prof.get("fvcore_unsupported_ops",{})}.')
    base=tables['L_DWI_ADC','native']
    groups=[('small reference lesion',base[base.small_lesions>0].sort_values('reference_volume_ml')),
        ('multifocal reference',base[base.reference_lesions>1].sort_values('reference_lesions',ascending=False)),
        ('large reference volume',base.sort_values('reference_volume_ml',ascending=False))]
    lines += ['', '## Same-case overlay examples','', 'Green: overlap; blue: missed reference; red: extra prediction. Slices are in array coordinates. DWI-only overlays may show ADC for visual reference, but ADC never enters that model. Both-grid NIfTI predictions are saved automatically in each model\'s predictions folder; open them with an MRI viewer for full 3D inspection.','']
    for label,df in groups:
        if not len(df):continue
        cid=df.index[0];lines += [f'### {label}: {cid}','']
        for variant in VARIANTS:lines.append(f'[{variant} overlay](../{variant}/overlays/{cid}.png)  ')
        lines.append('')
    lines += ['## Interpretation limits','',
        'Dice measures voxel overlap; lesion F1 measures finding distinct lesions. A better Dice does not guarantee better small-lesion detection. Lower AVD/ALD/HD95 is better. Inspect patient-level failures and overlays before describing a model as better.',
        'HD95 is undefined if exactly one mask is empty: those cases are flagged and counted, not silently assigned zero. Both-empty is zero by declared policy. Defined-only HD95 can look artificially good when lesions are completely missed. The separately named diagonal-penalized score is a sensitivity analysis, not standard HD95.',
        'All four use the same declared mixed-precision setting. Every model uses the same declared AMP-first/FP32-retry rule. Fallback counts are reported; no patient is silently removed. Hardware, dtype and software are recorded for inference and training.',
        'All four checkpoints are from one full training seed each and were selected by validation Dice. Validation results are exploratory and selection-biased. The 2,500-resample paired-patient intervals describe these fixed checkpoints; they do not capture training-seed uncertainty, adjust for model selection, or establish statistical significance.',
        'This full-budget experiment disables every transform augmentation and excludes both 0090/0169 from training: 173 active training, 25 validation, 50 test. Supplied empty masks and original files remain. No augmentation and 173 active records are declared deviations from the original assignment; two factors change together, so their individual effects cannot be isolated.',
        'While choosing augmentation or data policies, use validation. Run the 50-patient test only after the whole protocol and checkpoint choices are frozen. Do not choose settings using test scores.',
        'EfficientMedNeXt paper scores on other datasets/tasks are not direct numerical targets for stroke Dice. This adaptation uses geometric deep-supervision head weights as documented in the configuration; it is not a claim of identical paper training.','']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8');print('Saved comparison:',out)
    # Browser-readable companion, with no external scripts or dependencies.
    from html import escape
    display=pd.DataFrame(rows)
    def html_table(df):
        return df.to_html(index=False,na_rep='undefined',float_format=lambda x:f'{x:.4f}',border=0)
    html=['<!doctype html><html lang="en"><meta charset="utf-8"><title>Four full-budget models</title>',
        '<style>body{font:16px/1.5 system-ui,sans-serif;max-width:1200px;margin:40px auto;padding:0 24px;color:#163047}h1,h2{line-height:1.2}table{border-collapse:collapse;font-size:13px;width:100%;margin:16px 0}th,td{padding:9px;border-bottom:1px solid #dce4ea;text-align:left}th{background:#ecf3f8}img{max-width:100%}.scroll{overflow:auto}.note{padding:16px;background:#fff4dc;border-left:4px solid #c99430}a{color:#1b64a0}</style>',
        '<h1>Four full-budget trained models</h1>',f'<p>{escape(protocol["split"].upper())} · {len(ids)} matched patients · {escape(protocol["precision"])} inference · no retraining</p>',
        '<p class="note">'+('SMOKE CHECK ONLY: two-case scores are not performance evidence.' if protocol['smoke'] else 'Fixed previously trained checkpoints. Validation is exploratory; it was used for checkpoint selection. One training seed per model.')+'</p>']
    for grid in ['prepared','native']:
        df=display[display.grid==grid]
        html += [f'<h2>{grid.capitalize()} grid</h2><div class="scroll">',html_table(df[['model','dice','lesion_f1','avd_ml','ald','hd95_mm','hd95_mm_n_defined','one_empty_cases']]),'</div>',
            '<p>Dice and lesion F1: higher is better. AVD, ALD and HD95: lower is better. HD95 is undefined for one-empty masks; check coverage before comparing means.</p>',
            '<div class="scroll">',html_table(df[['model','dice_nonempty','hd95_penalized_mm','small_lesion_recall','small_lesion_micro_recall','voxel_precision','voxel_recall','iou']]),'</div>',
            f'<img src="{grid}_comparison.png" alt="{grid} model comparison">']
    html+=['<h2>Efficiency</h2><div class="scroll">',html_table(display[display.grid=='prepared'][['model','parameters','inference_precision','inference_seconds','peak_allocated_max_gib','convolution_only_gflops_fma2','fvcore_gflops_fma1']]),'</div>',
        '<p>Time includes GPU windows, transfers and CPU blending. FLOP conventions differ; read each efficiency_profile.json for unsupported operations. All models use the common declared AMP precision. Timing and memory are measured on the same GPU.</p>',
        '<h2>Downloadable analysis</h2><p><a href="model_summary.csv">All metrics</a> · <a href="all_models_per_case.csv">Every patient</a> · <a href="paired_differences.csv">All six paired comparisons</a> · <a href="lesion_size_recall.csv">Lesion sizes</a> · <a href="REPORT.md">Full notes and consistency checks</a></p>',
        '<p>Paired intervals are descriptive for these fixed checkpoints. They do not establish significance or training-seed robustness. No official challenge submission or direct cross-dataset paper comparison is claimed.</p>',
        '<h2>Same-case overlays</h2><p>Green: overlap. Blue: missed reference. Red: extra prediction. DWI-only never receives ADC; its ADC panel is for display only.</p>']
    for label,df in groups:
        if len(df):
            cid=df.index[0];html.append(f'<h3>{escape(label)}: {escape(cid)}</h3><p>')
            html.extend(f'<a href="../{variant}/overlays/{cid}.png">{variant}</a> &nbsp; ' for variant in VARIANTS);html.append('</p>')
    html.append('</html>');(out/'REPORT.html').write_text('\n'.join(html),encoding='utf-8')
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',type=Path,required=True);compare(p.parse_args().results)
