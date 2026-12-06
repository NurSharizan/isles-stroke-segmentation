"""Pinned upstream L plus explicitly documented shortened-decoder M adaptation."""
import ast
import hashlib
import importlib
import inspect
from pathlib import Path
import subprocess
import sys

COMMIT='803f7efed9b728ac93ae4e0d8a2602501135241f'
VARIANTS=('L_DWI_ADC','M_DWI_ADC','SegResNet_DWI_ADC','L_DWI')


def channels(variant):
    if variant not in VARIANTS:raise ValueError(variant)
    return 1 if variant=='L_DWI' else 2


def verify_repo(repo):
    repo=Path(repo).resolve()
    actual=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    if actual!=COMMIT:raise ValueError('Unexpected architecture commit.')
    if subprocess.check_output(['git','-C',str(repo),'diff','HEAD','--','networks'],text=True).strip():
        raise ValueError('Model source has tracked modifications.')
    sys.path.insert(0,str(repo))
    return repo


def find_official_m(repo):
    # This is an explicitly documented adaptation, not a nonexistent upstream _M class.
    from m_adapter import EfficientMedNeXtMAdapted
    path=repo/'networks/MedNeXt/mednextv1/EfficientMedNext.py'
    return EfficientMedNeXtMAdapted,path,'EfficientMedNeXtMAdapted'


def build_model(variant,repo):
    import torch
    repo=verify_repo(repo)
    n=channels(variant)
    if variant=='SegResNet_DWI_ADC':
        from monai.networks.nets import SegResNet
        kwargs=dict(spatial_dims=3,init_filters=32,in_channels=2,out_channels=2,
            dropout_prob=None,act=('RELU',{'inplace':True}),norm=('GROUP',{'num_groups':8}),
            use_conv_final=True,blocks_down=(1,2,2,4),blocks_up=(1,1,1),upsample_mode='nontrainable')
        model=SegResNet(**kwargs)
        info=dict(variant=variant,class_name='monai.networks.nets.SegResNet',constructor=kwargs,
            deep_supervision='none; standard SegResNet output',repo_commit=COMMIT)
    else:
        if variant=='M_DWI_ADC':cls,path,symbol=find_official_m(repo)
        else:
            from networks.MedNeXt.mednextv1.EfficientMedNext_Full import EfficientMedNeXt_L
            cls=EfficientMedNeXt_L;path=Path(inspect.getfile(cls));symbol=cls.__name__
        kwargs=dict(in_channels=n,n_channels=32,n_classes=2,kernel_sizes=[1,3,5],strides=[1,1,1],
            uniform_dec_channels=32,deep_supervision=True,do_res=True,do_res_up_down=True,
            block_counts=[3,4,4,4,4,4,4,4,3],norm_type='group',dim='3d',grn=False,
            checkpoint_style='outside_block')
        try:inspect.signature(cls).bind(**kwargs)
        except TypeError as e:
            raise RuntimeError(f'Official {symbol} constructor needs review: {inspect.signature(cls)}. '
                'No architecture settings were silently changed.') from e
        model=cls(**kwargs)
        info=dict(variant=variant,class_name=symbol,source=str(path.relative_to(repo)),
            source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),constructor=kwargs,
            repo_commit=COMMIT,deep_supervision='native heads; geometric weights normalized over returned heads')
    if variant=='M_DWI_ADC':
        info['adaptation']='Remove crrb0/up_0/dec_block_0/out_0; retain heads at 1/2,1/4,1/8,1/16 resolution.'
        info['adapter_sha256']=hashlib.sha256(Path(__file__).with_name('m_adapter.py').read_bytes()).hexdigest()
    info['parameters']=sum(p.numel() for p in model.parameters())
    if variant=='L_DWI_ADC' and info['parameters']!=2193675:raise ValueError('Unexpected L parameter count.')
    if variant=='M_DWI_ADC' and info['parameters']!=2_167_273:
        raise ValueError(f"Unexpected M parameter count {info['parameters']}; inspect official source before proceeding.")
    if variant=='L_DWI' and not 2_190_000<info['parameters']<2_193_675:raise ValueError('Unexpected DWI-only L parameter count.')
    return model,info


def output_list(out):
    import torch
    outputs=[out] if torch.is_tensor(out) else list(out)
    if not outputs or not all(torch.is_tensor(x) and x.ndim==5 and x.shape[1]==2 for x in outputs):
        raise ValueError('Expected 3D two-class logits.')
    if any(outputs[i].shape[-1]<outputs[i+1].shape[-1] for i in range(len(outputs)-1)):
        raise ValueError('Expected highest-resolution output first.')
    return outputs


def primary_logits(out,shape):
    import torch.nn.functional as F
    y=output_list(out)[0].float()
    if tuple(y.shape[2:])!=tuple(shape):
        y=F.interpolate(y,size=shape,mode='trilinear',align_corners=False)
    return y
