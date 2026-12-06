"""Fixed-seed paired patient bootstrap; descriptive effects, Wilcoxon and Holm."""
import numpy as np
from scipy.stats import wilcoxon, rankdata

def paired(a,b,seed=2026,n_boot=10000):
    a,b=np.asarray(a,float),np.asarray(b,float)
    ok=np.isfinite(a)&np.isfinite(b);d=a[ok]-b[ok];n=len(d)
    if not n:return dict(n_pairs=0,mean_delta=np.nan,median_delta=np.nan,ci_low=np.nan,ci_high=np.nan,p_wilcoxon=np.nan,a_higher=0,b_higher=0,ties=0,rank_biserial=np.nan,cohen_dz=np.nan)
    rng=np.random.default_rng(seed);values=[]
    for _ in range(0,n_boot,500):
        k=min(500,n_boot-len(values));values.extend(d[rng.integers(0,n,(k,n))].mean(1))
    if np.all(d==0):p=1.;rbc=0.
    else:
        p=float(wilcoxon(d,zero_method='wilcox',alternative='two-sided',method='auto').pvalue)
        nonzero=d[d!=0];r=rankdata(np.abs(nonzero));rbc=float((r[nonzero>0].sum()-r[nonzero<0].sum())/r.sum())
    sd=float(d.std(ddof=1)) if n>1 else np.nan
    return dict(n_pairs=n,mean_delta=float(d.mean()),median_delta=float(np.median(d)),
                ci_low=float(np.quantile(values,.025)),ci_high=float(np.quantile(values,.975)),
                a_higher=int((d>0).sum()),b_higher=int((d<0).sum()),ties=int((d==0).sum()),
                p_wilcoxon=p,rank_biserial=rbc,cohen_dz=float(d.mean()/sd) if sd>0 else np.nan)

def holm(values):
    values=np.asarray(values,float);out=np.full(values.shape,np.nan);ok=np.flatnonzero(np.isfinite(values))
    order=ok[np.argsort(values[ok])];prev=0.
    for i,j in enumerate(order):prev=max(prev,min(1.,values[j]*(len(order)-i)));out[j]=prev
    return out

def summarize(x):
    x=np.asarray(x,float);x=x[np.isfinite(x)]
    if not len(x):return dict(n_defined=0,mean=np.nan,sd=np.nan,median=np.nan,q1=np.nan,q3=np.nan)
    return dict(n_defined=len(x),mean=float(x.mean()),sd=float(x.std(ddof=1)) if len(x)>1 else np.nan,
                median=float(np.median(x)),q1=float(np.quantile(x,.25)),q3=float(np.quantile(x,.75)))
