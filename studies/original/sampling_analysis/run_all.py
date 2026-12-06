"""Single launcher for offline analyses, S0-S3 and an optional full45k factorial."""
import argparse,json,subprocess,sys,zipfile
from pathlib import Path
from result_io import ROOT,read,write,external_output,sha
from study_summary import freeze_study,summarize_study,jobs,CELLS

def command(script,*args,cwd=None):
    cmd=[sys.executable,str(script),*map(str,args)]
    print('Running:',subprocess.list2cmdline(cmd),flush=True)
    subprocess.run(cmd,cwd=str(cwd or ROOT),check=True)

def worker(c,stage,mode='screen',arm=None):
    base=Path(c['output'])/('sampling_loss_study'if mode=='screen'else'factorial_45k')
    if stage=='smoke':base=base/'technical_smoke'
    for folder,seed in jobs(base,mode):
        if mode=='factorial'and c.get('factorial_cells')and folder.name not in c['factorial_cells']:continue
        args=['--data',c['prepared_data'],'--out',folder,'--stage',stage,'--seed',seed,'--max-gpu-gib',c.get('max_gpu_gib',12.)]
        if mode=='screen':args+=['--trained',c['trained_results']]
        else:args+=['--factorial-cell',folder.name]
        if arm:args+=['--arm',arm]
        command(ROOT/'gpu_core/worker.py',*args,cwd=ROOT/'gpu_core')
    if stage in ['train','validate','test']:
        try:summarize_study(base,mode,'test'if stage=='test'else'val')
        except FileNotFoundError:
            if arm or(mode=='factorial'and c.get('factorial_cells')):
                print('Remaining conditions incomplete; summary/freeze waits for all predeclared jobs.',flush=True)
            else:raise

def coverage(c):
    out=Path(c['output']);checks={}
    checks['four_model_native_small_lesion_and_statistics']=(out/'analysis/four_models/STATUS.json').is_file()and read(out/'analysis/four_models/STATUS.json')['status']=='COMPLETE'
    checks['empty_validation_sensitivity']=bool(list((out/'analysis/empty_masks').glob('*/STATUS.json')))
    for name,folder in [('sampling_loss','sampling_loss_study'),('independent_aug_duplicate_effects_at_45k','factorial_45k')]:
        path=out/folder/'comparison/val/STATUS.json';checks[name]=path.exists()and read(path)['status']=='COMPLETE'
        checks[name+'_test']=(out/folder/'comparison/test/STATUS.json').exists()
    write(out/'REQUIREMENTS_COVERAGE.json',dict(checks=checks,note='False means work/input still required. No synthetic scores or silent imputation. Clinical annotation correctness and independent external validation are outside what this code can establish.'))
    for k,v in checks.items():print(('COMPLETE 'if v else'PENDING  ')+k)
    return checks

def export(c):
    import shutil
    out=Path(c['output']);coverage(c)
    # Include the actual validation-selected deployment weights even if the
    # unchanged baseline wins and its original location is an excluded input.
    for mode,dirname in [('screen','sampling_loss_study'),('factorial','factorial_45k')]:
        frozen=out/dirname/'FROZEN_TEST_PROTOCOL.json'
        if not frozen.exists():continue
        obj=freeze_study(out/dirname,mode,write=False);method=obj['validation_selected_condition']
        run=out/dirname/'seed_2026'
        if mode=='factorial':run=run/method
        cp=run/('inputs/runs/L_DWI_ADC/best.pt'if method=='baseline'else f'runs/{method}/best.pt')
        target=out/'deployment'/f'{mode}_selected.pt';target.parent.mkdir(exist_ok=True)
        if target.exists()and sha(target)!=sha(cp):raise ValueError('Existing deployment weights differ from frozen selection.')
        if not target.exists():shutil.copyfile(cp,target)
        write(out/'deployment'/f'{mode}_selected.json',dict(method=method,seed=2026,checkpoint_sha256=sha(target),precision='bf16',selection_source=str(frozen.relative_to(out))))
    dest=out/'ISLES_FINAL_STUDY_RESULTS.zip';tmp=Path(str(dest)+'.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6)as z:
        for f in sorted(out.rglob('*')):
            if not f.is_file()or f in [dest,tmp]or f.name=='RUNNING.lock' or f.suffix in ['.tmp','.copying']:continue
            rel=f.relative_to(out)
            if any(p in ['inputs','imported','__pycache__']for p in rel.parts):continue
            if f.name=='last.pt':continue
            z.write(f,rel.as_posix())
    tmp.replace(dest);print('Results ZIP:',dest,'SHA256:',sha(dest),flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--config',type=Path,default=ROOT/'paths.json')
    stages=['tests','analyses','screen-preflight','screen-smoke','screen-train','screen-validate','screen-freeze','screen-test','screen-summary',
        'factorial-preflight','factorial-smoke','factorial-train','factorial-validate','factorial-freeze','factorial-test','factorial-summary','audit','export','all']
    ap.add_argument('--stage',choices=stages,required=True);ap.add_argument('--include-factorial45k',action='store_true',help='For all: ALSO launch 4 fresh L runs,180000 updates. Expensive; not silently included.')
    ap.add_argument('--arm',help='For screen-train only, one predeclared condition to run/resume.');a=ap.parse_args()
    if a.stage=='tests':command('-m','unittest','discover','-s',ROOT/'tests','-v');return
    c=read(a.config);required=['prepared_data','trained_results','output']
    if any(not c.get(k)or str(c[k]).startswith('EDIT_')for k in required):raise ValueError('Edit paths.json with actual data, NEW full45k results and output paths first.')
    out=external_output(c['output'],[c['prepared_data'],c['trained_results']]+[x['path']for x in c.get('fine_tuning_results',[])if x.get('path')]);out.mkdir(parents=True,exist_ok=True)
    if a.arm and a.stage!='screen-train':ap.error('--arm is only for screen-train.')
    if a.stage=='analyses':
        if not any(x.get('path')for x in c.get('fine_tuning_results',[])):raise ValueError('Add at least the new step33500 A-D result path for empty-mask selection analysis.')
        command(ROOT/'analyze_project.py','--config',a.config.resolve())
    elif a.stage.startswith(('screen-','factorial-')):
        mode='screen'if a.stage.startswith('screen-')else'factorial';stage=a.stage.split('-',1)[1];base=out/('sampling_loss_study'if mode=='screen'else'factorial_45k')
        if stage=='freeze':freeze_study(base,mode);print('Global validation/model freeze saved. No test arrays opened.')
        elif stage=='summary':
            summarize_study(base,mode,'val')
            if (base/'comparison/test/STATUS.json').exists():summarize_study(base,mode,'test')
        else:worker(c,stage,mode,a.arm)
    elif a.stage=='audit':coverage(c)
    elif a.stage=='export':export(c)
    elif a.stage=='all':
        command(ROOT/'run_all.py','--stage','tests')
        command(ROOT/'run_all.py','--config',a.config.resolve(),'--stage','analyses')
        for mode in ['screen']+(['factorial']if a.include_factorial45k else[]):
            for st in ['train','freeze','test']:command(ROOT/'run_all.py','--config',a.config.resolve(),'--stage',f'{mode}-{st}')
        export(c)

if __name__=='__main__':main()
