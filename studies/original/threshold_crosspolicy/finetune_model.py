"""Parameter-compatible bottleneck dropout, including the author's checkpoint path."""
import torch
from models import build_base, InferenceAdapter
from common import torch_load


class CheckpointDropout3d(torch.nn.Dropout3d):
    def forward(self, x, dummy_tensor=None):
        # iterative_checkpoint passes its auxiliary tensor to EVERY sequential layer.
        # Dropout has no parameters/buffers: all original state_dict keys stay intact.
        return super().forward(x)


def build_finetune(dropout=0., checkpointing=True):
    if dropout not in (0., .1):
        raise ValueError('Only the predeclared p=0 or p=0.1 conditions are supported.')
    base = build_base('L_DWI_ADC', checkpointing=checkpointing)
    if dropout:
        base.bottleneck.add_module('finetune_dropout', CheckpointDropout3d(dropout))
    return base


def load_base(checkpoint, dropout=0., checkpointing=True, device='cuda'):
    payload = torch_load(checkpoint)
    base = build_finetune(dropout, checkpointing)
    base.load_state_dict(payload['model'], strict=True)
    del payload
    return base.to(device)


def load_inference(checkpoint, dropout=0., device='cuda'):
    return InferenceAdapter(load_base(checkpoint, dropout, False, device), 'L_DWI_ADC').eval()
