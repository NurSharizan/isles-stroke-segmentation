"""Shape-exact analytic operation model, not hardware instruction counting.

FMA=2. Bias/elementwise/ReLU cost one per output, GELU-erf five, GroupNorm
7 per element +4 per group, trilinear 21 per output. Transcendentals count
as one; address/coordinate calculation, copies and padding count zero.
These declared conventions supplement exact convolution MACs and fvcore.
"""
import math
from collections import Counter
import torch
from torch.utils._python_dispatch import TorchDispatchMode

def tensors(x):
    if torch.is_tensor(x):return [x]
    if isinstance(x,(list,tuple)):return sum((tensors(v) for v in x),[])
    if isinstance(x,dict):return sum((tensors(v) for v in x.values()),[])
    return []

class ArithmeticCounter(TorchDispatchMode):
    def __init__(self):super().__init__();self.cost=Counter();self.calls=Counter();self.unknown=Counter()
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {};out=func(*args,**kwargs);name=str(func).split('.')[1];key=str(func)
        ts=[x for x in tensors(out) if x.is_floating_point()];n=ts[0].numel() if ts else 0;flops=0
        if name in ['convolution','_convolution']:
            x,w=args[0],args[1];transposed=bool(args[6]);groups=int(args[8]);kernel=math.prod(w.shape[2:])
            macs=x.numel()*w.shape[1]*kernel if transposed else ts[0].numel()*w.shape[1]*kernel
            flops=2*int(macs)+(int(ts[0].numel()) if args[2] is not None else 0)
        elif name=='native_group_norm':flops=7*int(n)+4*int(args[3])*int(args[6])
        elif name=='native_layer_norm':flops=7*int(n)+4*int(n//math.prod(args[1]))
        elif name in ['add','add_','sub','sub_','mul','mul_','div','div_','relu','relu_','sigmoid','tanh','rsqrt','sqrt','exp','log','neg','abs']:flops=int(n)
        elif name=='gelu':flops=(9 if kwargs.get('approximate',args[1] if len(args)>1 else 'none')=='tanh' else 5)*int(n)
        elif name=='upsample_trilinear3d':flops=21*int(n)
        elif name.startswith('upsample_nearest'):flops=0
        elif name in ['sum','mean']:flops=int(args[0].numel())+(int(n) if name=='mean' else 0)
        elif name in ['slice','view','_unsafe_view','reshape','detach','transpose','permute','expand','expand_as','squeeze','unsqueeze','select',
            'clone','contiguous','alias','empty','empty_like','empty_strided','new_empty','new_empty_strided','zeros','zeros_like','full','full_like',
            'constant_pad_nd','copy_','to','_to_copy','cat','split','split_with_sizes','as_strided','lift_fresh','_local_scalar_dense']:flops=0
        elif n:self.unknown[key]+=1
        self.calls[key]+=1;self.cost[key]+=int(flops);return out

def count_arithmetic(model,input_channels,size=96):
    counter=ArithmeticCounter()
    with torch.no_grad(),counter:model(torch.empty((1,input_channels,size,size,size),device='meta'))
    return dict(arithmetic_gflops_fma2=sum(counter.cost.values())/1e9,arithmetic_unsupported_ops=dict(counter.unknown),
        arithmetic_operator_flops=dict(counter.cost),arithmetic_operator_calls=dict(counter.calls),
        arithmetic_convention='FMA=2; bias/pointwise/ReLU=1 per element; GELU-erf=5; GroupNorm=7N+4*groups*batch; trilinear=21 per output. Transcendentals=1; shape/address/coordinate operations/copies/padding=0. Analytic estimate, not exact device instructions.',
        arithmetic_complete_under_declared_convention=not bool(counter.unknown))
