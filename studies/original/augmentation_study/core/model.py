"""Unchanged, checksum-verified author architecture; same project adaptation as prior L."""
import sys
from common import ROOT, read_json, sha

def build_model():
    vendor=ROOT/'third_party/efficientmednext';source=read_json(vendor/'SOURCE.json')
    for name,expected in source['files'].items():
        if sha(vendor/'networks/MedNeXt/mednextv1'/name)!=expected: raise ValueError('Architecture source changed.')
    sys.path.insert(0,str(vendor))
    import importlib
    from functools import partial
    from types import SimpleNamespace
    import torch.utils.checkpoint
    impl=importlib.import_module("networks.MedNeXt.mednextv1.EfficientMedNext_Full")
    # Preserve the author's legacy reentrant behavior explicitly on newer PyTorch.
    # This replaces only the architecture module's local checkpoint namespace.
    impl.checkpoint=SimpleNamespace(checkpoint=partial(torch.utils.checkpoint.checkpoint,use_reentrant=True))
    EfficientMedNeXt_L=impl.EfficientMedNeXt_L
    model=EfficientMedNeXt_L(in_channels=2,n_channels=32,n_classes=2,
        kernel_sizes=[1,3,5],strides=[1,1,1],uniform_dec_channels=32,
        deep_supervision=True,do_res=True,do_res_up_down=True,
        block_counts=[3,4,4,4,4,4,4,4,3],norm_type='group',dim='3d',grn=False,
        checkpoint_style='outside_block')
    if sum(p.numel() for p in model.parameters())!=2193675: raise ValueError('Unexpected L architecture.')
    return model
