"""Ten fixed inference settings; no training; BF16 only; validation before test."""
import argparse,subprocess,sys,zipfile,shutil
from pathlib import Path
from common import ROOT,read_json,write_json,sha
from study_utils import guard_paths,METHODS,BASELINE
from run_lock import claim_lock

def export(out,p):
    out=Path(out);target=out/'ISLES_TTA_THRESHOLD_CROSSPOLICY_RESULTS.zip';temp=Path(str(target)+'.tmp')
    # Bundled weights permit reconstruction even if the source code ZIP is moved.
    for role,ref in p['models'].items():
        dst=out/'deployment'/ref['filename'];dst.parent.mkdir(parents=True,exist_ok=True)
        if dst.exists()and sha(dst)!=ref['sha256']:raise ValueError('Changed deployment checkpoint.')
        if not dst.exists():shutil.copyfile(ROOT/ref['filename'],dst)
    if(out/'FROZEN_TEST_PROTOCOL.json').exists():
        frozen=read_json(out/'FROZEN_TEST_PROTOCOL.json');write_json(out/'deployment/selected_method.json',dict(method=frozen['selected_method'],setting=METHODS[frozen['selected_method']],precision='bf16',selection='validation only'))
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=6)as z:
        for f in sorted(out.rglob('*')):
            if not f.is_file()or f in [target,temp]or f.name=='RUNNING.lock' or f.suffix=='.tmp':continue
            rel=f.relative_to(out)
            if rel.parts[0]=='cache'or'__pycache__'in rel.parts:continue
            z.write(f,rel.as_posix())
    temp.replace(target);print('Share results ZIP:',target,flush=True);return target

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--config',type=Path,default=ROOT/'paths.json')
    ap.add_argument('--stage',choices=['tests','preflight','smoke','cache-val','score-val','validate','freeze','cache-test','score-test','test','analyze','export','all'],required=True)
    a=ap.parse_args()
    if a.stage=='tests':
        subprocess.run([sys.executable,'-m','unittest','discover','-s',str(ROOT/'tests'),'-v'],cwd=ROOT,check=True);return
    c=read_json(a.config)
    if any(not c.get(k)or str(c[k]).startswith('EDIT_')for k in ['prepared_data','output']):raise ValueError('Edit paths.json with actual original prepared data and new output paths.')
    data,out=guard_paths(c['prepared_data'],c['output']);smoke=a.stage=='smoke'
    if smoke:out=out/'technical_smoke'
    out.mkdir(parents=True,exist_ok=True);lock=claim_lock(out,True)
    try:
        from study_protocol import create,load,verify_partition,freeze
        from analyze_calibration import analyze
        from score_methods import score,baseline_reproduction
        gpu_stages=['preflight','smoke','cache-val','validate','cache-test','test','all']
        if a.stage in gpu_stages:
            p,cfg=create(data,out,c.get('max_gpu_gib',8.),smoke)
            if not(out/'environment.txt').exists():
                with(out/'environment.txt').open('w',encoding='utf-8')as f:subprocess.run([sys.executable,'-m','pip','freeze'],stdout=f,check=True)
        else:p=load(out)
        if a.stage=='freeze':
            f=freeze(out,p);print('Frozen validation selection:',f['selected_method'],'(no test arrays opened)',flush=True);return
        if a.stage in ['analyze','export']:
            for partition in ['val','test']:
                if(out/'evaluations'/partition/'COMPLETE.json').exists():analyze(out,p,partition)
            if a.stage=='export':export(out,p)
            return
        partition='test'if'test'in a.stage else'val'
        partitions=['val','test']if a.stage=='all'else[partition]
        for partition in partitions:
            if partition=='test':
                previous=read_json(out/'FROZEN_TEST_PROTOCOL.json')if a.stage!='all'else freeze(out,p)
                if freeze(out,p)!=previous:raise ValueError('Frozen choices changed.')
            record=verify_partition(data,out,p,partition)
            if a.stage in gpu_stages:
                from inference_cache import preflight,run_components,prepare_probabilities
                if not(out/'GPU_PREFLIGHT.json').exists():
                    # Preflight always uses first VALIDATION case, including a fresh test-only runtime.
                    preflight(data,out,p)
                else:preflight(data,out,p)
                if a.stage=='preflight':return
                run_components(data,out,p,record,partition);prepare_probabilities(data,out,p,record,partition)
            if a.stage.startswith('cache-'):continue
            score(data,out,p,record,partition)
            if not smoke:baseline_reproduction(out,p,partition)
            analyze(out,p,partition)
            if a.stage=='all'and partition=='val':freeze(out,p)
        if a.stage not in ['cache-val','cache-test']:export(out,p)
    except KeyboardInterrupt:
        print('Interrupted. Rerun the SAME command and paths; completed verified component/patient outputs are reused.',flush=True);raise
    except Exception as error:
        write_json(out/'LAST_ERROR.json',dict(stage=a.stage,type=type(error).__name__,error=str(error),note='No automatic precision/model/patch change; original weights/data untouched.'))
        raise
    finally:
        if lock.exists():lock.unlink()

if __name__=='__main__':main()
