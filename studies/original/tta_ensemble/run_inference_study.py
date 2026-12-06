"""No training: baseline, flip TTA and two fixed probability ensembles on ISLES2022."""
import argparse
from pathlib import Path
import zipfile
from common import ROOT,read_json,write_json
from study_utils import guard_paths
from run_lock import claim_lock

def export_results(out):
    out=Path(out);target=out/'NEW_NOAUG_NODUP_INFERENCE_RESULTS.zip';temp=out/'NEW_NOAUG_NODUP_INFERENCE_RESULTS.zip.tmp'
    excluded={'cache','inputs'}
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(out.rglob('*')):
            if not p.is_file() or p in [target,temp] or p.name=='RUNNING.lock':continue
            relative=p.relative_to(out)
            if relative.parts[0] in excluded or '__pycache__' in relative.parts:continue
            z.write(p,relative.as_posix())
    temp.replace(target);print('Share this results file:',target,flush=True);return target

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,help='Original complete preprocessed_all folder containing cases/ and split.json.')
    p.add_argument('--trained',type=Path,help='New16GB noaug/nodup results root OR dedicated folder holding ALL FOUR abacktools result ZIP parts.')
    p.add_argument('--out',type=Path,required=True,help='NEW inference-results folder outside inputs and source code.')
    p.add_argument('--stage',choices=['preflight','smoke','validate','freeze','test','all','analyze','export'],default='validate')
    p.add_argument('--precision',choices=['bf16','fp16','fp32'],default='bf16',help='Default matches the uploaded models. For a GPU without BF16, explicitly use fp16 with a NEW output.')
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda',help='CPU is allowed only for technical smoke.')
    p.add_argument('--max-gpu-gib',type=float,default=8.,help='PyTorch allocator budget, not total driver/display VRAM; default8GiB.')
    p.add_argument('--save-probabilities',action='store_true',help='Optional large NIfTI probabilities; continuous margin caches are retained by default.')
    a=p.parse_args(argv);out=a.out.resolve()
    if not 0<a.max_gpu_gib<=100:p.error('Invalid GPU budget.')
    if a.stage in ['analyze','export']:
        from analyze_study import analyze
        from study_utils import source_hashes
        if out==ROOT or ROOT in out.parents:p.error('Results must be outside source code.')
        saved=read_json(out/'STUDY_PROTOCOL.json')
        if saved['source_hashes']!=source_hashes():raise ValueError('Source changed since inference. Use the saved source_snapshot to analyze/export these results.')
        found=False
        for partition in ['val','test']:
            if (out/'evaluations'/partition/'COMPLETE.json').exists():analyze(out,partition);found=True
        if not found:raise FileNotFoundError('No completed validation or test comparison in this output folder.')
        if a.stage=='export':export_results(out)
        return
    if a.data is None or a.trained is None:p.error('--data and --trained are required for this stage.')
    if a.device=='cpu' and (a.stage!='smoke' or a.precision!='fp32'):
        p.error('CPU requires --stage smoke --device cpu --precision fp32; it is not a scientific comparison run.')
    if a.stage=='smoke':out=out/'smoke'
    data,trained,out=guard_paths(a.data,a.trained,out);out.mkdir(parents=True,exist_ok=True)
    lock=claim_lock(out,resume=True)
    try:
        import torch
        if a.device=='cuda':
            if not torch.cuda.is_available():raise RuntimeError('No NVIDIA CUDA device. Run install_gpu.py in your working GPU environment.')
            total=torch.cuda.get_device_properties(0).total_memory
            budget=min(a.max_gpu_gib*1024**3,.9*total)
            torch.cuda.set_per_process_memory_fraction(budget/total,0)
            print(f'GPU: {torch.cuda.get_device_name(0)}; PyTorch allocator cap {budget/1024**3:.2f}GiB. Driver/display allocations are outside this cap.',flush=True)
        from study_protocol import create,verify_partition,freeze
        from component_inference import preflight,run_components
        from evaluate_recipes import evaluate_recipes
        from analyze_study import analyze
        protocol,config=create(data,trained,out,a.precision,a.device,a.save_probabilities,a.stage=='smoke',a.max_gpu_gib)
        if a.stage=='freeze':freeze(out,protocol);return
        if a.stage=='test':
            previous=read_json(out/'FROZEN_TEST_PROTOCOL.json')
            if freeze(out,protocol)!=previous:raise ValueError('Test protocol changed.')
        if a.stage in ['preflight','smoke','validate','all']:
            checked=verify_partition(data,out,protocol,'val');preflight(data,out,protocol,config)
        if a.stage=='preflight':return
        partitions=['val','test'] if a.stage=='all' else ['test'] if a.stage=='test' else ['val']
        for partition in partitions:
            if partition=='test':
                freeze(out,protocol)
                checked=verify_partition(data,out,protocol,'test')
                preflight(data,out,protocol,config)
            ids=protocol[partition+'_ids'][:1] if a.stage=='smoke' else protocol[partition+'_ids']
            stats=run_components(data,out,protocol,config,partition,ids,checked['fingerprint'])
            evaluate_recipes(data,out,protocol,partition,ids,checked['fingerprint'],stats)
            analyze(out,partition)
        export_results(out)
    except RuntimeError as error:
        if not isinstance(error,torch.cuda.OutOfMemoryError):raise
        write_json(out/'GPU_MEMORY_FAILURE.json',dict(stage=a.stage,reason='CUDA memory exhausted; completed per-case caches preserved. No automatic patch/model/precision change.'))
        raise RuntimeError('GPU memory exhausted. Close other GPU applications and rerun the SAME command. Completed patients are recoverable. Do not reduce the96-cubed patch or silently change precision.') from None
    finally:
        if lock.exists():lock.unlink()

if __name__=='__main__':main()
