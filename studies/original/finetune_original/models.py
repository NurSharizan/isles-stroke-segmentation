"""The four exact stroke adaptations, with unchanged author layer definitions."""
import importlib
import sys
from functools import partial
from types import SimpleNamespace
import torch
import torch.utils.checkpoint
from common import ROOT,read_json,sha,VARIANTS

REFERENCES=read_json(ROOT/'architecture_reference.json')

def build_base(variant,checkpointing=True):
    if variant not in VARIANTS:raise ValueError(variant)
    config=read_json(ROOT/'configs'/f'{variant}.json')
    if config['variant']!=variant or config['constructor']!=REFERENCES[variant]['constructor'] or config['parameters']!=REFERENCES[variant]['parameters']:
        raise ValueError('Model configuration differs from the implemented reviewed constructor. No settings are silently ignored.')
    vendor=ROOT/'third_party/efficientmednext';source=read_json(vendor/'SOURCE.json')
    for filename,expected in source['files'].items():
        if sha(vendor/'networks/MedNeXt/mednextv1'/filename)!=expected:raise ValueError('Changed author architecture: '+filename)
    if str(vendor) not in sys.path:sys.path.insert(0,str(vendor))
    # Explicitly preserve the original implicit reentrant checkpoint semantics.
    for name in ['EfficientMedNext_Full','EfficientMedNext']:
        impl=importlib.import_module('networks.MedNeXt.mednextv1.'+name)
        impl.checkpoint=SimpleNamespace(checkpoint=partial(torch.utils.checkpoint.checkpoint,use_reentrant=True))
    if variant=='SegResNet_DWI_ADC':
        from monai.networks.nets import SegResNet
        base=SegResNet(spatial_dims=3,init_filters=32,in_channels=2,out_channels=2,dropout_prob=None,
            act=('RELU',{'inplace':True}),norm=('GROUP',{'num_groups':8}),use_conv_final=True,
            blocks_down=(1,2,2,4),blocks_up=(1,1,1),upsample_mode='nontrainable')
    else:
        if variant=='M_DWI_ADC':
            from m_adapter import EfficientMedNeXtMAdapted
            cls=EfficientMedNeXtMAdapted
        else:cls=importlib.import_module('networks.MedNeXt.mednextv1.EfficientMedNext_Full').EfficientMedNeXt_L
        base=cls(in_channels=1 if variant=='L_DWI' else 2,n_channels=32,n_classes=2,kernel_sizes=[1,3,5],strides=[1,1,1],
            uniform_dec_channels=32,deep_supervision=True,do_res=True,do_res_up_down=True,
            block_counts=[3,4,4,4,4,4,4,4,3],norm_type='group',dim='3d',grn=False,checkpoint_style='outside_block')
    if hasattr(base,'outside_block_checkpointing'):base.outside_block_checkpointing=bool(checkpointing)
    if sum(p.numel() for p in base.parameters())!=REFERENCES[variant]['parameters']:raise ValueError('Wrong architecture/parameter count.')
    return base

def channels(variant):return 1 if variant=='L_DWI' else 2

def output_list(output):
    values=[output] if torch.is_tensor(output) else list(output)
    if not values or any(x.ndim!=5 or x.shape[1]!=2 for x in values):raise ValueError('Expected two-class 3D logits.')
    return values

class InferenceAdapter(torch.nn.Module):
    def __init__(self,base,variant):
        super().__init__();self.base=base;self.variant=variant;self.input_channels=channels(variant)
        self.to_full_resolution=torch.nn.Upsample(scale_factor=2,mode='trilinear',align_corners=False) if variant=='M_DWI_ADC' else torch.nn.Identity()
        self.outside_block_checkpointing=False
        if hasattr(base,'outside_block_checkpointing'):base.outside_block_checkpointing=False

    def forward(self,x):
        logits=output_list(self.base(x[:,:self.input_channels]))[0].float();logits=self.to_full_resolution(logits)
        if tuple(logits.shape[2:])!=tuple(x.shape[2:]):raise ValueError('Primary output does not match inference patch.')
        return [logits]
