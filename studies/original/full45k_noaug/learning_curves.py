"""Actual full-budget losses/validation curves and training efficiency table."""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import VARIANTS,read_json,write_csv

def plot(out):
    out=Path(out);folder=out/'training_summary';folder.mkdir(exist_ok=True);rows=[]
    fig,axes=plt.subplots(2,4,figsize=(16,7))
    for col,variant in enumerate(VARIANTS):
        run=out/'runs'/variant
        if not (run/'completed.json').exists():continue
        done=read_json(run/'completed.json');cfg=read_json(run/'config.json');loss=pd.read_csv(run/'training_loss.csv');val=pd.read_csv(run/'validation_history.csv')
        axes[0,col].plot(loss.step,loss.loss.rolling(50,min_periods=1).mean());axes[0,col].set_title(variant);axes[0,col].set_xlabel('Successful optimizer update');axes[0,col].set_ylabel('Loss (50-update mean)')
        axes[1,col].plot(val.step,val.prepared_dice,label='Prepared');axes[1,col].plot(val.step,val.native_dice,label='Native');axes[1,col].legend();axes[1,col].set_xlabel('Successful optimizer update');axes[1,col].set_ylabel('Validation Dice');axes[1,col].set_ylim(0,1)
        rows.append(dict(model=variant,successful_updates=done['successful_optimizer_steps'],attempted_updates=done['attempted_updates'],
            fp32_retry_microbatches=done.get('fp32_retry_microbatches',0),fp32_retry_microbatches_successful_updates=done.get('fp32_retry_microbatches_successful_updates',0),
            skipped_updates=done['skipped_updates'],best_step=done['best_step'],best_validation_prepared_dice=done['best_prepared_dice'],
            training_wall_hours=done['training_active_wall_seconds']/3600,update_only_hours=done['total_logged_update_seconds']/3600,
            successful_updates_per_update_second=done['successful_optimizer_steps']/done['total_logged_update_seconds'],
            training_peak_allocated_gib=done['training_peak_allocated_gib'],training_peak_reserved_gib=done['training_peak_reserved_gib'],
            precision=cfg['settings']['precision'],gpu=cfg['environment'].get('gpu','CPU smoke'),seed=cfg['seed'],smoke=done['smoke']))
    fig.tight_layout();fig.savefig(folder/'learning_curves.png',dpi=150);plt.close(fig);write_csv(folder/'training_efficiency.csv',rows)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);plot(p.parse_args().out)
