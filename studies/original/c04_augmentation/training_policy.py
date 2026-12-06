"""C04: original training augmentation, both duplicate records excluded."""
import csv,json
from pathlib import Path
import numpy as np
from augment import PatchSampler,DEFAULT_CONFIG,identity_parameters
from common import DUPLICATES,ROOT,read_json

def effective_partition(data):
    split=read_json(Path(data)/'split.json')
    if split!=read_json(ROOT/'reference_split.json'):raise ValueError('Original fixed split required.')
    active={k:list(split[k])for k in ['train','val','test']}
    active['train']=[cid for cid in split['train']if cid not in DUPLICATES]
    if list(map(lambda k:len(active[k]),['train','val','test']))!=[173,25,50]:raise ValueError('Expected173/25/50.')
    active.update(excluded_train=list(DUPLICATES),original_training_records=175,active_training_records=173,
        augmentation_enabled=True,source_files_changed=False,training_sampling_weights={cid:1. for cid in active['train']},
        note='C04: original augmentation ON, both duplicates excluded, empty masks retained in fixed partitions.')
    return active

class TrainingSampler(PatchSampler):
    def __init__(self,root,config,seed=2026,augment=True,exclude=None):
        exclude=tuple(DUPLICATES if exclude is None else exclude)
        if not augment or set(exclude)!=set(DUPLICATES)or config!=DEFAULT_CONFIG:raise ValueError('Only the exact C04 policy is supported.')
        super().__init__(root,config,seed,True,exclude)
        if self.ids!=effective_partition(root)['train']:raise ValueError('Wrong active training records.')
        if any(read_json(Path(root)/'training_sampling_weights.json')[cid]!=1. for cid in self.ids):raise ValueError('Wrong original active weights.')
        self.weights=np.full(173,1/173,dtype=float)
    def sample(self):
        x,y,meta=super().sample()
        if meta['case_id']in DUPLICATES:raise RuntimeError('Excluded record sampled.')
        if not np.isfinite(x).all()or not np.isin(y,[0,1]).all():raise RuntimeError('Invalid augmented patch.')
        meta['augmentation_enabled']=True
        return x,y,meta

def assert_run_policy(config,log_path=None):
    expected=[cid for cid in read_json(ROOT/'reference_split.json')['train']if cid not in DUPLICATES]
    if config['train_ids']!=expected or config['excluded_train_ids']!=DUPLICATES:raise ValueError('Wrong active split.')
    if config['original_train_ids']!=read_json(ROOT/'reference_split.json')['train']:raise ValueError('Original split changed.')
    if config['settings']['sampling']['augmentation_enabled']is not True or config['settings']['augmentation']!=DEFAULT_CONFIG:raise ValueError('Augmentation changed.')
    if config['resolved_sampling_weights']!={cid:1. for cid in expected}:raise ValueError('Wrong sampling weights.')
    if log_path is None:return True
    count=0;counts=dict(flip=0,rotation=0,scale=0,intensity=0,noise=0,identity=0,fallback=0)
    for row in csv.DictReader(Path(log_path).open(encoding='utf-8',newline='')):
        index=int(row['draw_index'])
        if index!=count or int(row['step'])!=count//2+1:raise ValueError('Missing/repeated patch draw.')
        rng=np.random.default_rng(np.random.SeedSequence([config['seed'],index]).spawn(3)[0])
        if row['case_id']!=str(rng.choice(expected,p=np.full(173,1/173))):raise ValueError('Patient schedule differs from matched control procedure.')
        p=json.loads(row['augmentation_parameters'])
        if set(p)!=set(identity_parameters()):raise ValueError('Unknown augmentation parameters.')
        if not all(-10<=v<=10 for v in p['angles_deg'])or not .9<=p['scale']<=1.1:raise ValueError('Invalid spatial transform.')
        if not all(.9<=v<=1.1 for v in p['gain'])or not all(-.1<=v<=.1 for v in p['shift'])or p['noise_std']not in [0,.025]:raise ValueError('Invalid intensity/noise.')
        counts['flip']+=int(p['flip']);counts['rotation']+=int(any(p['angles_deg']));counts['scale']+=int(p['scale']!=1)
        counts['intensity']+=int(p['gain']!=[1.,1.]or p['shift']!=[0.,0.]);counts['noise']+=int(p['noise_std']>0)
        counts['identity']+=int(p==identity_parameters());counts['fallback']+=int(str(row['fallback']).lower()=='true');count+=1
    if count!=90000:raise ValueError('Need90,000 draws for45,000 effective-batch2 updates.')
    if any(counts[k]==0 for k in ['flip','rotation','scale','intensity','noise']):raise ValueError('An enabled augmentation never occurred.')
    return dict(draws=count,successful_updates=45000,counts=counts,patient_draw_schedule_matches_control=True,
        note='Patient choice and initial crop RNG are shared; augmentation-dependent crop acceptance can change accepted centres. Identity/fallback patches are intentional.')
