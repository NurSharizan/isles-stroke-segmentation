"""Inspect current run CSVs and draw curves; does not load patient data."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    a=p.parse_args()
    def read(name):
        with (a.run/name).open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
    rows=read('training_loss.csv')
    vals=read('validation_history.csv') if (a.run/'validation_history.csv').is_file() else []
    x=np.array([int(r['step']) for r in rows]);y=np.array([float(r['loss']) for r in rows])
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    axes[0].plot(x,y,alpha=.2,label='Per update')
    window=min(50,len(y))
    if window:axes[0].plot(x[window-1:],np.convolve(y,np.ones(window)/window,mode='valid'),label=f'{window}-update mean')
    axes[0].set(xlabel='Optimizer update',ylabel='Dice + CE loss');axes[0].legend()
    axes[1].plot([int(r['step']) for r in vals],[float(r['dice']) for r in vals],marker='o')
    axes[1].set(xlabel='Optimizer update',ylabel='Mean validation Dice',ylim=(0,1))
    fig.tight_layout();fig.savefig(a.run/'progress_curves.png',dpi=180)
    result=dict(latest_logged_step=int(x[-1]) if len(x) else None,
        best_logged_validation_dice=max((float(r['dice']) for r in vals),default=None),
        latest_loss=float(y[-1]) if len(y) else None,
        median_training_update_seconds=float(np.median([float(r['seconds']) for r in rows])) if rows else None)
    print(json.dumps(result,indent=2));print('Saved:',a.run/'progress_curves.png')
