"""Explicit portable adaptations of the archived study methods (always FP32)."""
from pathlib import Path
import copy
import json
import math
import numpy as np
from scipy.special import expit
from scipy.ndimage import affine_transform

TRAIN_DEFAULTS = dict(augmentation=False, augmentation_profile='A0_current', keep_duplicates=False, remove_empty=False, learning_rate=.001,
                      weight_decay=.08, dropout=0., component_first=False, loss='dice_ce',
                      alpha_fp=.4, beta_fn=.6, sampler_start_counter=0, initial_checkpoint=None)

def training_options(path, variant):
    options=copy.deepcopy(TRAIN_DEFAULTS)
    if path:
        path=Path(path).resolve()
        supplied=json.loads(path.read_text(encoding='utf-8-sig'))
        if not isinstance(supplied,dict) or set(supplied)-set(options):
            raise ValueError('Unknown training-study settings.')
        options.update(supplied)
    for name in ('augmentation','keep_duplicates','remove_empty','component_first'):
        if type(options[name]) is not bool: raise ValueError(name+' must be boolean.')
    for name in ('learning_rate','weight_decay','dropout','alpha_fp','beta_fn'):
        value=options[name]
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
            raise ValueError(name+' must be finite.')
    if options['learning_rate']<=0 or options['weight_decay']<0: raise ValueError('Invalid optimizer settings.')
    if options['dropout'] not in (0.,.1) or (options['dropout'] and variant!='L_DWI_ADC'):
        raise ValueError('Bottleneck dropout is supported only for L_DWI_ADC at p=0.1.')
    if options['loss'] not in ('dice_ce','tversky_ce'): raise ValueError('Unknown loss.')
    if options['augmentation_profile'] not in ('A0_current','A1_milder_spatial','A2_stronger_intensity'):
        raise ValueError('Unknown augmentation profile.')
    if min(options['alpha_fp'],options['beta_fn'])<=0 or not math.isclose(options['alpha_fp']+options['beta_fn'],1):
        raise ValueError('Tversky alpha/beta must be positive and sum to one.')
    if type(options['sampler_start_counter']) is not int or options['sampler_start_counter']<0:
        raise ValueError('Sampler start must be a nonnegative integer.')
    if options['initial_checkpoint']:
        checkpoint=Path(options['initial_checkpoint']).expanduser()
        if not checkpoint.is_absolute(): checkpoint=path.parent/checkpoint
        options['initial_checkpoint']=str(checkpoint.resolve())
        if not checkpoint.is_file(): raise ValueError('Initial checkpoint is missing.')
    return options

def augmentation_config(study,patch):
    from studies.original.augmentation_study.profiles import profiles
    result=profiles()[study['augmentation_profile']]
    result['patch_size']=[patch]*3
    return result

def add_dropout(model, probability):
    if probability:
        from studies.original.finetune_new.finetune_model import CheckpointDropout3d
        model.bottleneck.add_module('finetune_dropout',CheckpointDropout3d(probability))
    return model

def component_sampler(base):
    from studies.original.sampling_analysis.gpu_core.study_sampler import StudySampler
    # validate_config uses super(), so retain the PortableSampler in the MRO.
    class Sampler(StudySampler,base):
        validate_config=base.validate_config
    return Sampler

def loss_fn(*args):
    if args[3]['loss'].get('kind','dice_ce')=='dice_ce':
        from objective import loss_fn as baseline
        return baseline(*args)
    from studies.original.sampling_analysis.gpu_core.objective import loss_fn as original
    return original(*args)

def recipe(path, default_checkpoint):
    if not path: return None
    path=Path(path).resolve()
    obj=json.loads(path.read_text(encoding='utf-8-sig'))
    if set(obj)-{'members','threshold'}: raise ValueError('Unknown inference-recipe settings.')
    threshold=obj.get('threshold',.5)
    if isinstance(threshold,bool) or not isinstance(threshold,(float,int)) or not 0<threshold<1:
        raise ValueError('Threshold must be in (0,1).')
    members=obj.get('members')
    if not isinstance(members,list) or not members: raise ValueError('Recipe requires members.')
    resolved=[]
    for item in members:
        if not isinstance(item,dict) or set(item)-{'checkpoint','flip','weight','variant'}:
            raise ValueError('Unknown recipe member settings.')
        cp=item.get('checkpoint')
        cp=Path(cp).expanduser() if cp else Path(default_checkpoint).resolve()
        if not cp.is_absolute(): cp=path.parent/cp
        if not cp.is_file(): raise ValueError('Missing recipe checkpoint: '+str(cp))
        flip=item.get('flip',False); weight=item.get('weight',1.)
        if type(flip) is not bool or isinstance(weight,bool) or not isinstance(weight,(int,float)) or not math.isfinite(weight) or weight<=0:
            raise ValueError('Members need boolean flip and positive finite weight.')
        variant=item.get('variant')
        from common import VARIANTS
        if variant is not None and variant not in VARIANTS: raise ValueError('Unknown member variant.')
        resolved.append(dict(checkpoint=str(cp.resolve()),flip=flip,weight=float(weight),variant=variant))
    total=sum(m['weight'] for m in resolved)
    if not math.isfinite(total): raise ValueError('Invalid total weight.')
    for member in resolved: member['weight']/=total
    return dict(members=resolved,threshold=float(threshold))

def recipe_identity(value):
    from common import sha
    return dict(threshold=value['threshold'],members=[dict(checkpoint_sha256=sha(m['checkpoint']),
                flip=m['flip'],weight=m['weight'],variant=m['variant']) for m in value['members']],
                averaging='FP64 probabilities after restoring each member; native logits remapped before sigmoid')

def recipe_masks(value,image,affine,device,patch,stop_path,native_shape=None,native_affine=None):
    """One model/pass at a time; bounded memory independent of ensemble size."""
    import portable as p
    from models import InferenceAdapter
    from metrics import validate_affine
    from studies.original.tta_ensemble.probability_ops import check_flip_geometry
    prepared=np.zeros(image.shape[1:],np.float64)
    native=np.zeros(native_shape,np.float64) if native_shape is not None else None
    for index,member in enumerate(value['members'],1):
        p.check_stop(stop_path)
        if member['flip']: check_flip_geometry(affine)
        model,variant=p.load_model(member['checkpoint'],device,variant_hint=member['variant'])
        x=np.ascontiguousarray(np.flip(image,axis=1)) if member['flip'] else image
        margins=p.margin(InferenceAdapter(model,variant).eval(),x,device,patch,stop_path,
                         label=f'Member {index}/{len(value["members"])}')
        del model
        if member['flip']: margins=np.ascontiguousarray(np.flip(margins,axis=0))
        p.check_stop(stop_path)
        prepared+=member['weight']*expit(margins.astype(np.float64))
        if native is not None:
            transform=np.linalg.inv(validate_affine(affine))@validate_affine(native_affine)
            mapped=affine_transform(margins,transform[:3,:3],transform[:3,3],output_shape=native_shape,
                                    output=np.float32,order=1,mode='constant',cval=-20,prefilter=False)
            native+=member['weight']*expit(mapped.astype(np.float64))
    p.check_stop(stop_path)
    return dict(prepared=prepared>value['threshold'],
                **({'native':native>value['threshold']} if native is not None else {}))
