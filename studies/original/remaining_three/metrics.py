"""Foreground Dice with explicit both-empty convention."""
import numpy as np

def dice_score(pred,truth):
    pred=np.asarray(pred,dtype=bool);truth=np.asarray(truth,dtype=bool)
    if pred.shape!=truth.shape:raise ValueError('Mask shape mismatch.')
    denominator=int(pred.sum())+int(truth.sum())
    return 1. if denominator==0 else float(2*np.logical_and(pred,truth).sum()/denominator)
