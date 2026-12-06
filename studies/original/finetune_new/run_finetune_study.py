"""Four5000-update L DWI+ADC fine-tuning arms on ONE NVIDIA GPU."""
import argparse
import subprocess
import sys
import zipfile
from pathlib import Path
from common import ROOT,read_json,write_json
from finetune_utils import ARMS,METHODS,source_hashes,guard_paths
from run_lock import claim_lock


def export_results(out,include_last=False):
    out=Path(out);target=out/'NEW_NOAUG_NODUP_AD_RESULTS.zip';temp=out/'NEW_NOAUG_NODUP_AD_RESULTS.zip.tmp'
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(out.rglob('*')):
            if not p.is_file() or p in [target,temp] or p.name=='RUNNING.lock':continue
            rel=p.relative_to(out)
            if rel.parts[0]=='inputs' or '__pycache__' in rel.parts:continue
            if p.name=='last.pt' and not include_last:continue
            if p.suffix=='.tmp':continue
            z.write(p,rel.as_posix())
    temp.replace(target);print('Results ZIP:',target,flush=True);return target


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,help='Original full preprocessed_all folder, containing cases/ and split.json.')
    p.add_argument('--trained',type=Path,help='Completed noaug/nodup results root or the directory containing all four new abacktools result ZIP parts. Only L DWI+ADC is required.')
    p.add_argument('--out',type=Path,required=True,help='New results folder outside inputs/code.')
    p.add_argument('--stage',choices=['preflight','smoke','train','validate','freeze','test','analyze','export'],default='train')
    p.add_argument('--arm',choices=['all']+list(ARMS),default='all',help='Default sequentially trains all four. Selecting one allows a separate/resumed arm.')
    p.add_argument('--precision',choices=['bf16','fp16'],default='bf16',help='Default matches original training. Same explicit choice for ALL commands.')
    p.add_argument('--max-gpu-gib',type=float,default=12.,help='PyTorch allocator cap for a16GB card; driver/display memory is separate.')
    p.add_argument('--include-last',action='store_true',help='For export: also include all resumable last.pt optimizer/RNG states. Default ZIP includes best.pt only.')
    a=p.parse_args(argv);out=a.out.resolve()
    if not 0<a.max_gpu_gib<=100:p.error('Invalid GPU memory budget.')
    if a.stage in ['analyze','export','freeze']:
        if out==ROOT or ROOT in out.parents or out in ROOT.parents:p.error('Output must be outside source.')
        protocol=read_json(out/'STUDY_PROTOCOL.json')
        if protocol['source_hashes']!=source_hashes():raise ValueError('Source changed. Use the saved source_snapshot to analyze/export.')
        lock=claim_lock(out,True)
        try:
            if a.stage=='freeze':
                from finetune_protocol import freeze
                freeze(out,protocol)
            else:
                from finetune_analysis import analyze
                for partition in ['val','test']:
                    if all((out/'evaluations'/partition/m/'COMPLETE.json').exists() for m in METHODS):analyze(out,protocol,partition)
                if a.stage=='export':export_results(out,a.include_last)
        finally:
            if lock.exists():lock.unlink()
        return
    if a.data is None or a.trained is None:p.error('--data and --trained are required.')
    if a.stage=='smoke':out=out/'smoke'
    data,trained,out=guard_paths(a.data,a.trained,out);out.mkdir(parents=True,exist_ok=True)
    lock=claim_lock(out,True)
    try:
        import torch
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable. Activate the working16GB NVIDIA GPU environment.')
        total=torch.cuda.get_device_properties(0).total_memory;budget=min(a.max_gpu_gib*1024**3,.90*total)
        torch.cuda.set_per_process_memory_fraction(budget/total,0)
        print(f'GPU:{torch.cuda.get_device_name(0)}; PyTorch allocator cap:{budget/1024**3:.2f}GiB. One model at a time.',flush=True)
        from finetune_protocol import create,verify_partition,freeze,check_completed
        from finetune_preflight import preflight
        from finetune_eval import evaluate_method,profile
        from finetune_train import run_arm
        from finetune_analysis import analyze
        protocol=create(data,trained,out,a.precision,a.max_gpu_gib,a.stage=='smoke')
        if not (out/'environment.txt').exists():
            with (out/'environment.txt').open('w',encoding='utf-8') as f:subprocess.run([sys.executable,'-m','pip','freeze'],stdout=f,check=True)
        if a.stage in ['preflight','smoke','train']:
            record=verify_partition(data,out,protocol,'train_val');preflight(data,out,protocol);profile(out)
            if a.stage=='preflight':return
            initial=evaluate_method(data,out,protocol,'baseline','val',record)
            arms=list(ARMS) if a.arm=='all' else [a.arm]
            for arm in arms:
                run_arm(data,out,protocol,arm,initial)
                evaluate_method(data,out,protocol,arm,'val',record)
            if all((out/'runs'/arm/'completed.json').exists() for arm in ARMS):
                for arm in ARMS:evaluate_method(data,out,protocol,arm,'val',record)
                analyze(out,protocol,'val')
            export_results(out)
        elif a.stage=='validate':
            for arm in ARMS:check_completed(out,protocol,arm)
            record=verify_partition(data,out,protocol,'val')
            for method in METHODS:evaluate_method(data,out,protocol,method,'val',record)
            analyze(out,protocol,'val');export_results(out)
        elif a.stage=='test':
            existing=read_json(out/'FROZEN_TEST_PROTOCOL.json')
            if freeze(out,protocol)!=existing:raise ValueError('Frozen protocol changed.')
            record=verify_partition(data,out,protocol,'test')
            for method in METHODS:evaluate_method(data,out,protocol,method,'test',record)
            analyze(out,protocol,'test');export_results(out)
    except KeyboardInterrupt:
        print('Interrupted. Rerun the SAME command. Training resumes from last.pt; up to100 unsaved updates may repeat. Completed evaluation patients are preserved.',flush=True)
        raise
    except RuntimeError as error:
        if not isinstance(error,torch.cuda.OutOfMemoryError):raise
        write_json(out/'GPU_MEMORY_FAILURE.json',dict(stage=a.stage,reason='CUDA memory exhausted; saved checkpoints retained. No patch/model/precision change.'))
        raise RuntimeError('CUDA memory exhausted. Close other GPU applications and rerun the same command. Use a new output only if explicitly changing the declared precision/memory budget.') from None
    finally:
        if lock.exists():lock.unlink()


if __name__=='__main__':main()
