"""One command: check, smoke, all four full runs, freeze, 50-case test and analysis ZIP."""
import argparse,subprocess,sys
from pathlib import Path
from common import ROOT


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--precision',choices=['auto','fp16','bf16'],default='auto');p.add_argument('--skip-smoke',action='store_true')
    p.add_argument('--train-only',action='store_true',help='Finish after training/validation; run freeze/test later.')
    p.add_argument('--recover-previous-runtime',action='store_true');p.add_argument('--documents',action='store_true',help='Also generate final PDF/slides/video and strict submission ZIP; fill team.json and install LaTeX first.')
    a=p.parse_args()
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA GPU unavailable; activate the installed GPU environment.')
    from runtime import native_bf16_supported
    if a.precision=='auto':a.precision='bf16' if native_bf16_supported() else 'fp16'
    print('Resolved precision:',a.precision,'| all four models | same-microbatch FP32 numerical retries recorded.',flush=True)
    base=[sys.executable,str(ROOT/'run_project.py'),'--data',str(a.data),'--out',str(a.out),'--precision',a.precision]
    if a.recover_previous_runtime:base.append('--recover-previous-runtime')
    stages=['check','preview']+([] if a.skip_smoke else ['smoke'])+['train']
    if not a.train_only:stages+=['freeze','test','analysis-zip']
    if a.documents and not a.train_only:
        from common import read_json
        names=read_json(ROOT/'team.json')['authors']
        if not 1<=len(names)<=3 or any('FILL_' in n or not n.strip() for n in names):raise ValueError('Fill actual team names in team.json before --documents, or generate documents after training.')
        stages+=['report','audit','package']
    print('Protocol: NO augmentation; 0090/0169 excluded; 173 train / 25 validation / 50 test; four fresh 45k runs.',flush=True)
    print('Requested stages:',', '.join(stages),flush=True)
    for stage in stages:subprocess.run(base+['--stage',stage],cwd=ROOT,check=True)

if __name__=='__main__':main()
