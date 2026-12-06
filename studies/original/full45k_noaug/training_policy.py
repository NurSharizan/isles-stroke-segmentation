"""Enforced no-transform, exclude-both policy; original split/data stay immutable."""
import csv
import json
from pathlib import Path
import numpy as np
from augment import PatchSampler,identity_parameters
from common import DUPLICATES,ROOT,read_json,digest


def effective_partition(data):
    split=read_json(Path(data)/'split.json')
    if split!=read_json(ROOT/'reference_split.json'):raise ValueError('Original fixed split required.')
    active={k:list(split[k]) for k in ['train','val','test']}
    active['train']=[cid for cid in split['train'] if cid not in DUPLICATES]
    if [len(active[k]) for k in ['train','val','test']]!=[173,25,50]:raise ValueError('Expected 173/25/50 active records.')
    active.update(excluded_train=list(DUPLICATES),original_training_records=175,active_training_records=173,
        augmentation_enabled=False,source_files_changed=False,training_sampling_weights={cid:1. for cid in active['train']},
        note='Original 175/25/50 metadata remains unchanged; this is a 173-case no-augmentation training experiment.')
    return active


class TrainingSampler(PatchSampler):
    def __init__(self,root,config,seed=2026,augment=False,exclude=None):
        exclude=tuple(DUPLICATES if exclude is None else exclude)
        if augment or set(exclude)!=set(DUPLICATES):raise ValueError('This sampler requires augmentation OFF and both duplicates excluded.')
        for key in ['flip_probability','rotation_probability','spatial_scale_probability','intensity_probability','noise_probability','noise_std']:
            if config[key]!=0:raise ValueError('Nonzero transform augmentation: '+key)
        super().__init__(root,config,seed=seed,augment=False,exclude=exclude)
        active=effective_partition(root)
        if self.ids!=active['train'] or len(self.ids)!=173:raise ValueError('Wrong active training IDs.')
        weights=read_json(Path(root)/'training_sampling_weights.json')
        if any(weights[cid]!=1. for cid in self.ids):raise ValueError('All 173 active training weights must be 1.')
        self.weights=np.full(173,1/173,dtype=float)

    def sample(self):
        x,y,meta=super().sample()
        if meta['case_id'] in DUPLICATES or meta['parameters']!=identity_parameters():raise RuntimeError('Excluded record or augmentation reached training.')
        meta['augmentation_enabled']=False
        return x,y,meta


def assert_run_policy(config,log_path=None):
    expected=[cid for cid in read_json(ROOT/'reference_split.json')['train'] if cid not in DUPLICATES]
    if config['train_ids']!=expected or config['excluded_train_ids']!=DUPLICATES:raise ValueError('Wrong resolved 173-case policy.')
    if config['original_train_ids']!=read_json(ROOT/'reference_split.json')['train']:raise ValueError('Original split provenance changed.')
    if config['settings']['sampling']['augmentation_enabled'] is not False:raise ValueError('Augmentation enabled.')
    if config['resolved_sampling_weights']!={cid:1. for cid in expected}:raise ValueError('Wrong active sampling weights.')
    if log_path is not None:
        count=0
        with Path(log_path).open(encoding='utf-8',newline='') as f:
            for row in csv.DictReader(f):
                if row['case_id'] not in expected:raise ValueError('Excluded/nontraining record sampled.')
                if int(row['draw_index'])!=count or int(row['step'])!=count//2+1:raise ValueError('Patch schedule mismatch.')
                if json.loads(row['augmentation_parameters'])!=identity_parameters():raise ValueError('Training log contains transform augmentation.')
                count+=1
        if count!=90000:raise ValueError('Need two recorded patches per 45,000 successful updates.')
    return True
