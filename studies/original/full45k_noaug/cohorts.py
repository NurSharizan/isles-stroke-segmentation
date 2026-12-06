"""Frozen reference-only small-infarct F1 analysis and qualitative case selection."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from common import VARIANTS,read_json,write_json,write_csv,METRICS,finite_mean
from compare_models import paired_interval

def analyze(results):
    results=Path(results);protocol=read_json(results/'protocol.json');out=results/'comparison'
    tables={}
    for variant in VARIANTS:
        for grid in ['prepared','native']:
            tables[variant,grid]=pd.read_csv(results/variant/f'{grid}_per_case.csv').set_index('case_id')
    reference=tables['L_DWI_ADC','native'];vol=reference.reference_volume_ml
    groups=dict(small_infarct_total_le_1ml=reference.index[(vol>0)&(vol<=1)].tolist(),
        medium_total_1to10ml=reference.index[(vol>1)&(vol<=10)].tolist(),large_total_gt10ml=reference.index[vol>10].tolist(),
        multifocal=reference.index[reference.reference_lesions>1].tolist(),empty_reference=reference.index[vol==0].tolist())
    selected={}
    for group,ids in groups.items():
        if ids:
            frame=reference.loc[ids]
            selected[group]=frame.sort_values('reference_lesions' if group=='multifocal' else 'reference_volume_ml',ascending=group not in ['multifocal','large_total_gt10ml']).index[0]
    rows=[];pairs=[]
    for group,ids in groups.items():
        for variant in VARIANTS:
            for grid in ['prepared','native']:
                df=tables[variant,grid].loc[ids];row=dict(cohort=group,model=variant,grid=grid,n_cases=len(ids))
                for metric in METRICS:row[metric]=finite_mean(df[metric])
                row['hd95_n_defined']=int(df.hd95_mm.notna().sum());row['one_empty_cases']=int(df.hd95_status.eq('one_empty').sum())
                rows.append(row)
        for grid in ['prepared','native']:
            for metric in ['dice','lesion_f1','hd95_mm','small_lesion_recall']:
                a=tables['L_DWI_ADC',grid].loc[ids,metric];b=tables['M_DWI_ADC',grid].loc[ids,metric]
                pairs.append(dict(cohort=group,grid=grid,metric=metric,comparison='L minus M',**paired_interval(a,b)))
    write_csv(out/'cohort_metrics.csv',rows);write_csv(out/'decoder_small_infarct_paired.csv',pairs)
    write_json(out/'reference_cohorts.json',dict(cohorts=groups,selected_gallery_cases=selected,
        definition='Case cohorts use ORIGINAL reference total volume and 26-connected lesion count, never model performance. Small-infarct primary cohort: nonempty total reference volume <=1 mL. Component <=1 mL recall is a separate analysis.',
        empty_cohorts='Reported with n=0 and undefined metrics; do not fabricate examples.'))
    lines=['# Reference-selected qualitative gallery','', 'The same cases are displayed for all models. Selection uses references only, before comparing model scores.','']
    for group,cid in selected.items():
        lines += [f'## {group}: {cid}','']
        for variant in VARIANTS:lines.append(f'[{variant}](../{variant}/overlays/{cid}.png)  ')
        lines.append('')
    (out/'QUALITATIVE_GALLERY.md').write_text('\n'.join(lines))
    print('Saved small-infarct F1 comparison and gallery:',out)
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',type=Path,required=True);analyze(p.parse_args().results)
