"""Portable study presets and metric-consistent comparisons. No implicit training."""
import argparse
import csv
import math
from pathlib import Path
import numpy as np
import portable as p


def presets(kind,checkpoint=None):
    if kind in ('finetune','sampling') and checkpoint is None:
        raise ValueError('Fine-tuning/sampling presets need --checkpoint.')
    initial=dict(initial_checkpoint=str(Path(checkpoint).resolve())) if checkpoint else {}
    if kind=='finetune':
        from studies.original.finetune_new.finetune_utils import ARMS
        return {name:dict(initial,**settings) for name,settings in ARMS.items()}
    if kind=='sampling':
        from studies.original.sampling_analysis.gpu_core.finetune_utils import ARMS
        return {name:dict(initial,**settings) for name,settings in ARMS.items()}
    if kind=='factorial':
        return {f'C{i+1:02d}':dict(augmentation=aug,keep_duplicates=keep)
                for i,(keep,aug) in enumerate([(True,False),(True,True),(False,False),(False,True)])}
    if kind=='pilots':
        from studies.original.controlled_pilots.common import conditions
        return {c['condition']:dict(augmentation=c['augmentation'],keep_duplicates=not c['remove_duplicates'],
                                   remove_empty=c['remove_empty']) for c in conditions()}
    if kind=='augmentation':
        return {name:dict(augmentation=True,augmentation_profile=name) for name in
                ('A0_current','A1_milder_spatial','A2_stronger_intensity')}
    if kind=='tta':
        return {'original':dict(members=[dict(flip=False)],threshold=.5),
                'tta':dict(members=[dict(flip=False),dict(flip=True)],threshold=.5)}
    if kind=='threshold':
        return {f'tta_p{round(t*100):03d}':dict(members=[dict(flip=False),dict(flip=True)],threshold=t)
                for t in (.4,.45,.5,.55,.6)}
    raise ValueError('Unknown preset.')


def write_presets(a):
    out=p.output_outside_inputs(a.out)
    if out.exists() and any(out.iterdir()):raise ValueError('Use a new preset folder.')
    values=presets(a.kind,a.checkpoint)
    for name,settings in values.items():p.write_json(out/(name+'.json'),settings)
    print('Portable FP32 presets saved:',out)
    print('Review before running. Fine-tuning starts a fresh AdamW; sampler counter defaults to zero.')
    print('Training uses --study-config; prediction/evaluation/freeze use --recipe. See docs/STUDIES.md.')


def read_evaluation(folder):
    folder=Path(folder)
    identity=p.read_json(folder/'evaluation.json')
    if identity.get('status')!='complete' or p.read_json(folder/'run_status.json')['status']!='complete':
        raise ValueError('Only completed portable evaluations can be compared.')
    hashes=identity.get('artifacts')
    if not hashes:raise ValueError('Evaluation lacks artifact receipts; re-evaluate with this version.')
    for name,digest in hashes.items():
        if Path(name).name!=name or p.sha(folder/name)!=digest:raise ValueError('Evaluation artifact changed.')
    with (folder/'native_per_case.csv').open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
    ids=[r['case_id'] for r in rows]
    if not ids or len(ids)!=len(set(ids)):raise ValueError('Empty or duplicate case IDs.')
    return identity,{r['case_id']:r for r in rows}


def summarize(rows):
    def values(key):return np.asarray([float(r[key]) for r in rows],float)
    small=values('small_lesions').sum()
    positive=values('reference_volume_ml')>0
    def avg(x):
        x=x[np.isfinite(x)]
        return float(x.mean()) if len(x) else float('nan')
    result={key:avg(values(key)) for key in ('dice','lesion_f1','hd95_mm','avd_ml','ald')}
    result.update(n_cases=len(rows),small_component_micro_recall=float(values('small_lesions_detected').sum()/small) if small else None,
                  small_component_macro_recall=avg(values('small_lesion_recall')),
                  positive_patient_dice=avg(values('dice')[positive]),
                  empty_reference_cases=int((~positive).sum()),
                  empty_reference_false_positive_ml=float(values('predicted_volume_ml')[~positive].sum()),
                  hd95_defined_cases=int(np.isfinite(values('hd95_mm')).sum()))
    return result


def compare(a):
    from studies.original.sampling_analysis.statistics_tools import paired,holm
    folders=[Path(f).resolve() for f in a.evaluations]
    out=p.output_outside_inputs(a.out)
    for folder in folders:p.output_outside_inputs(out,folder)
    if out.exists() and any(out.iterdir()):raise ValueError('Use a new comparison folder.')
    records=[read_evaluation(f) for f in folders];base,baseline=records[0]
    ids=list(baseline);summaries=[];comparisons=[]
    for i,(identity,rows) in enumerate(records):
        for key in ('data_fingerprint','split','precision','device','patch','sources','torch','os'):
            if identity.get(key)!=base.get(key):raise ValueError('Different comparison contract: '+key)
        if set(rows)!=set(ids):raise ValueError('Patient membership differs; pairing refused.')
        summaries.append(dict(method=i,folder=folders[i].name,**summarize([rows[k] for k in ids])))
        if i:
            for metric in ('dice','lesion_f1','hd95_mm','avd_ml','ald'):
                comparisons.append(dict(method=i,baseline=0,metric=metric,
                    **paired([float(rows[k][metric]) for k in ids],[float(baseline[k][metric]) for k in ids])))
    adjusted=holm([r['p_wilcoxon'] for r in comparisons])
    for row,q in zip(comparisons,adjusted):row['p_holm']=float(q)
    p.write_csv(out/'method_summary.csv',summaries);p.write_csv(out/'paired_comparisons.csv',comparisons)
    p.write_json(out/'comparison.json',dict(split=base['split'],inputs=[dict(folder=f.name,evaluation_sha256=p.sha(f/'evaluation.json')) for f in folders],
        metrics='Shared reference_core metrics; native grid; small <=1 ml; micro=sum detections/sum components; macro=mean defined case recalls.',
        selection='Descriptive only; no automatic test-driven method selection. Freeze chosen validation settings before test.',
        n_cases=len(ids),methods=summaries))
    lines=['# Portable study comparison','',f'Partition: {base["split"]}; cases: {len(ids)}.',
           '', 'Native-grid results. Positive mean paired delta means method minus baseline.',
           'Micro small-component recall and mean patient recall are reported separately.',
           'HD95 undefined pairs are excluded and coverage is reported; no imputation.',
           '', '| Method | Dice | Lesion F1 | Small-component micro recall |', '|---|---:|---:|---:|']
    for row in summaries:
        micro=row['small_component_micro_recall'];fmt='undefined' if micro is None else f'{micro:.4f}'
        lines.append(f'| {row["method"]}: {row["folder"]} | {row["dice"]:.4f} | {row["lesion_f1"]:.4f} | {fmt} |')
    lines+=['','First input is the baseline. Paired bootstrap intervals use 10,000 draws and seed 2026.',
            'Holm correction covers all method/metric comparisons in this report.',
            'Repeated historical test evaluation is exploratory, not an untouched final test.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Comparison saved:',out/'REPORT.md')


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    init=sub.add_parser('presets');init.add_argument('--kind',choices=['finetune','sampling','factorial','pilots','augmentation','tta','threshold'],required=True)
    init.add_argument('--checkpoint',type=Path);init.add_argument('--out',type=Path,required=True)
    comp=sub.add_parser('compare');comp.add_argument('--evaluations',nargs='+',required=True,type=Path);comp.add_argument('--out',required=True,type=Path)
    a=parser.parse_args()
    if a.action=='presets':write_presets(a)
    else:compare(a)

if __name__=='__main__':main()
