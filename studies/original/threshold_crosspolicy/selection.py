"""Predeclared validation selection. No test file is opened by these functions."""
from pathlib import Path
import numpy as np
import pandas as pd
from common import read_json
from study_utils import METHODS,BASELINE

def method_metrics(folder,ids):
    df=pd.read_csv(Path(folder)/'native_per_case.csv').set_index('case_id')
    if not df.index.is_unique or set(df.index)!=set(ids):raise ValueError('Wrong patient membership.')
    df=df.loc[ids];positive=df.target_voxels>0
    sm=int(df.small_lesions.sum())
    return dict(n_cases=len(df),dice=float(df.dice.mean()),lesion_f1=float(df.lesion_f1.mean()),avd_ml=float(df.avd_ml.mean()),
        ald=float(df.ald.mean()),hd95_mm=float(df.hd95_mm.mean()),hd95_n_defined=int(df.hd95_mm.notna().sum()),
        small_micro_recall=float(df.small_lesions_detected.sum()/sm)if sm else np.nan,
        positive_patient_dice=float(df.loc[positive,'dice'].mean())if positive.any()else np.nan,
        empty_reference_cases=int((~positive).sum()),empty_FP_volume_ml=float(df.loc[~positive,'predicted_volume_ml'].sum()))

def eligibility(candidate,baseline):
    eps=1e-12;reasons=[]
    for key in ['lesion_f1','small_micro_recall','positive_patient_dice']:
        if not np.isfinite(candidate[key])or candidate[key]<baseline[key]-eps:reasons.append(key+' decreased')
    for key in ['avd_ml','ald','hd95_mm','empty_FP_volume_ml']:
        if not np.isfinite(candidate[key])or candidate[key]>baseline[key]+eps:reasons.append(key+' increased')
    if candidate['hd95_n_defined']<baseline['hd95_n_defined']:reasons.append('HD95 coverage decreased')
    return not reasons,reasons

def pareto_indices(rows):
    """Descriptive front for five required quality metrics and small recall."""
    names=['dice','lesion_f1','small_micro_recall','avd_ml','ald','hd95_mm'];sign=np.array([1,1,1,-1,-1,-1])
    arr=np.array([[r[k]for k in names]for r in rows])*sign
    result=[]
    for i in range(len(rows)):
        dominated=any(np.all(arr[j]>=arr[i]-1e-12)and np.any(arr[j]>arr[i]+1e-12)for j in range(len(rows))if j!=i)
        result.append(not dominated)
    return result

def choose(work,ids):
    work=Path(work);rows=[]
    for method,recipe in METHODS.items():rows.append(dict(method=method,**recipe,**method_metrics(work/method,ids)))
    base=next(r for r in rows if r['method']==BASELINE)
    for r,front in zip(rows,pareto_indices(rows)):
        ok,reasons=eligibility(r,base)
        r.update(eligible=(ok or r['method']==BASELINE),rejection_reasons=reasons,on_quality_Pareto_front=front)
    # Baseline first for ties regardless of insertion order in a future dictionary.
    order=[BASELINE]+[m for m in METHODS if m!=BASELINE]
    ordered=sorted(rows,key=lambda r:order.index(r['method']))
    winner=max([r for r in ordered if r['eligible']],key=lambda r:r['dice'])
    leader=max(ordered,key=lambda r:r['dice'])
    single=max([r for r in ordered if r['eligible']and r['recipe']=='N_TTA'],key=lambda r:r['dice'])
    return dict(selected_method=winner['method'],selected_single_model_method=single['method'],dice_only_leader=leader['method'],rows=rows)
