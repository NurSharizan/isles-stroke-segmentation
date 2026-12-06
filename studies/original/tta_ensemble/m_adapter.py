"""Project M adaptation of the reviewed upstream EfficientMedNeXt.

Delete full-resolution decoder modules, preserve the four remaining native
supervision heads, and use the shortened path in both train and eval modes.
Upstream constructor mode='train' creates all heads before stage removal.
The original upstream forward(mode='test') returns only one head, so the
forward below explicitly retains the intermediate heads for supervision.
"""
import torch
from networks.MedNeXt.mednextv1.EfficientMedNext import EfficientMedNeXt

class EfficientMedNeXtMAdapted(EfficientMedNeXt):
    def __init__(self, **kwargs):
        super().__init__(**kwargs, mode='train')
        for name in ('crrb0', 'up_0', 'dec_block_0', 'out_0'):
            delattr(self, name)

    def _block(self, module, x):
        if self.outside_block_checkpointing:
            # Match the upstream reentrant checkpoint semantics explicitly.
            return torch.utils.checkpoint.checkpoint(
                module, x, self.dummy_tensor, use_reentrant=True)
        return module(x)

    def _sequence(self, module, x):
        for layer in module:
            x = self._block(layer, x)
        return x

    def forward(self, x):
        x = self.stem(x)
        skips = []
        for level in range(4):
            x = self._sequence(getattr(self, f'enc_block_{level}'), x)
            if level > 0:
                skips.append(x)
            x = self._block(getattr(self, f'down_{level}'), x)
        skips = [self._block(getattr(self, f'crrb{level}'), skip)
                 for level, skip in zip((1, 2, 3), skips)]
        x = self._block(self.crrb4, x)
        x = self._sequence(self.bottleneck, x)
        outputs = [self._block(self.out_4, x)] if self.do_ds else []
        for level in (3, 2, 1):
            x = self._block(getattr(self, f'up_{level}'), x) + skips[level-1]
            x = self._sequence(getattr(self, f'dec_block_{level}'), x)
            if self.do_ds or level == 1:
                outputs.append(self._block(getattr(self, f'out_{level}'), x))
        return outputs[::-1] if self.do_ds else outputs[-1]
