"""Low-RAM, shape-aware FLOP estimates with explicit unsupported operators."""
import argparse
from pathlib import Path
import torch
from common import write_json
from model import build_model

def shape_counts(model,size):
    units={};convolutions={};handles=[]
    def hook(name):
        def record(module,inputs,output):
            if isinstance(module,torch.nn.ConvTranspose3d):
                macs=inputs[0].numel()*(module.out_channels//module.groups)*int(torch.tensor(module.kernel_size).prod())
                units[name]=int(macs);convolutions[name]=int(macs)
            elif isinstance(module,torch.nn.Conv3d):
                macs=output.numel()*(module.in_channels//module.groups)*int(torch.tensor(module.kernel_size).prod())
                units[name]=int(macs);convolutions[name]=int(macs)
            else:units[name]=output.numel()
        return record
    for name,module in model.named_modules():
        if not list(module.children()):handles.append(module.register_forward_hook(hook(name)))
    try:
        with torch.no_grad():model(torch.empty((1,2,size,size,size),device='meta'))
    finally:
        for h in handles:h.remove()
    return units,convolutions

def profile_model(out):
    torch.set_num_threads(min(4,torch.get_num_threads()))
    model=build_model().eval().to('meta');model.outside_block_checkpointing=False
    full_units,conv=shape_counts(model,96);small_units,_=shape_counts(model,48)
    result=dict(parameters=sum(p.numel() for p in model.parameters()),input_shape=[1,2,96,96,96],
        architecture='EfficientMedNeXt-L DWI+ADC',convolution_gmacs=sum(conv.values())/1e9,
        convolution_only_gflops_fma2=2*sum(conv.values())/1e9,
        note='Conv-only count excludes normalization, GELU and elementwise ops. All five returned heads are included, matching the executed inference code.')
    try:
        from fvcore.nn import FlopCountAnalysis
        trace_model=build_model().eval();trace_model.outside_block_checkpointing=False
        trace_x=torch.zeros((1,2,48,48,48))
        with torch.no_grad():
            trace=FlopCountAnalysis(trace_model,trace_x).unsupported_ops_warnings(False).uncalled_modules_warnings(False)
            total48=trace.total();by_module=trace.by_module_and_operator()
        leaves=[name for name,module in trace_model.named_modules() if not list(module.children())]
        covered48=sum(sum(by_module[name].values()) for name in leaves)
        if abs(covered48-total48)>1e-5:raise ValueError('Supported operations outside leaf modules; cannot safely rescale.')
        total96=0.
        for name in leaves:
            cost=sum(by_module[name].values())
            if cost:
                if name not in full_units or not small_units.get(name):raise ValueError(f'Missing shape scale: {name}')
                total96+=cost*full_units[name]/small_units[name]
        result.update(fvcore_gflops_fma1=float(total96/1e9),fvcore_reference_input_shape=list(trace_x.shape),
            rescaling_method='Per-leaf exact 96/48 meta-shape ratios: convolution MACs or norm output elements. Not uniform eightfold scaling; transposed-convolution borders differ.',
            fvcore_unsupported_ops=dict(trace.unsupported_ops()),
            fvcore_complete_supported_ops=not bool(trace.unsupported_ops()),
            fvcore_convention='One fused multiply-add counts as one operation. Unsupported ops make this a partial estimate.')
    except Exception as error:result['fvcore_error']=f'{type(error).__name__}: {error}'
    write_json(out,result);print(result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    profile_model(p.parse_args().out)
