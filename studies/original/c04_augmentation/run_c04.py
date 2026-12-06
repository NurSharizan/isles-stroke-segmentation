"""One from-scratch45k C04 L DWI+ADC run; BF16 only; no test until freeze."""
import argparse,subprocess,sys,zipfile,socket
from pathlib import Path
from common import ROOT,read_json,write_json,settings,sha,digest,code_hashes
from run_lock import claim_lock

def invoke(script,*args):
    subprocess.run([sys.executable,str(ROOT/script),*map(str,args)],cwd=ROOT,check=True)

def export(out):
    out=Path(out);dest=out/'ISLES_C04_AUG_NODUP_L_45K_RESULTS.zip';tmp=Path(str(dest)+'.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6)as z:
        for f in sorted(out.rglob('*')):
            if not f.is_file()or f in [dest,tmp]or f.name=='RUNNING.lock'or f.suffix=='.tmp'or'__pycache__'in f.parts:continue
            z.write(f,f.relative_to(out).as_posix())
    tmp.replace(dest);print('Share:',dest,flush=True);return dest

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--config',type=Path,default=ROOT/'paths.json')
    a.add_argument('--stage',required=True,choices=['tests','check','preview','smoke','train','validate','freeze','test','analyze','audit','export','all'])
    a.add_argument('--recover-previous-runtime',action='store_true',help='Use only after confirming the old job has ended; permits foreign-host stale-lock recovery.')
    args=a.parse_args()
    if args.stage=='tests':subprocess.run([sys.executable,'-m','unittest','discover','-s',str(ROOT/'tests'),'-v'],cwd=ROOT,check=True);return
    paths=read_json(args.config)
    if any(not paths.get(k)or str(paths[k]).startswith('EDIT_')for k in ['prepared_data','output']):raise ValueError('Edit the two paths in paths.json first.')
    data=Path(paths['prepared_data']).resolve();out=Path(paths['output']).resolve()
    for source in [ROOT,data]:
        if out==source or source in out.parents or out in source.parents:raise ValueError('Use a NEW output folder outside code and data.')
    smoke=args.stage=='smoke'
    if smoke:out=out/'technical_smoke'
    out.mkdir(parents=True,exist_ok=True)
    if (out/'RUNNING.lock').exists()and args.recover_previous_runtime:
        previous=read_json(out/'RUNNING.lock')
        if previous.get('host')!=socket.gethostname():write_json(out/'previous_runtime_lock.json',previous);(out/'RUNNING.lock').unlink()
    lock=claim_lock(out,True)
    try:
        from experiment import create,load,freeze,VARIANT
        stage=args.stage
        gpu=stage in ['check','smoke','train','validate','test','all']
        if gpu:
            from runtime import configure
            configure(settings());p=create(data,out,paths.get('allow_runtime_difference',False),smoke)
        else:p=load(out)
        if stage in ['check','smoke','train','all']:
            from data_checks import verify_data
            manifest=out/'verification/train_val.json';record=verify_data(data)
            if record['metadata_hashes']!=p['metadata_hashes']:raise ValueError('Wrong prepared data.')
            if manifest.exists()and read_json(manifest)!=record:raise ValueError('Training inputs changed.')
            write_json(manifest,record)
            if not (out/'GPU_PREFLIGHT.json').exists():invoke('preflight.py','--data',data,'--manifest',manifest,'--out',out/'GPU_PREFLIGHT.json')
            check=read_json(out/'GPU_PREFLIGHT.json')
            if check['status']!='pass'or check['settings_digest']!=digest(settings())or check['source_hashes']!=code_hashes()or check['numerical_contract']!=p['environment']or check['data_fingerprint']!=record['fingerprint']:raise ValueError('Incompatible GPU preflight.')
            profile=out/'profiles/L_DWI_ADC.json'
            if not profile.exists():invoke('profile_models.py','--variant',VARIANT,'--out',profile)
            counted=read_json(profile)
            if counted.get('fvcore_error')or counted['arithmetic_unsupported_ops']or counted['parameters']!=2193675:raise ValueError('Incomplete efficiency profile.')
            if stage=='check':return
        if stage in ['preview','smoke','all']:invoke('preview.py','--data',data,'--out',out/'augmentation_previews')
        if stage in ['train','smoke','all']:
            run=out/'runs'/VARIANT;cmd=['--data',data,'--manifest',out/'verification/train_val.json','--out',run,'--variant',VARIANT]
            if smoke:cmd.append('--smoke')
            if(run/'last.pt').exists():cmd.append('--resume')
            if args.recover_previous_runtime:cmd.append('--recover-previous-runtime')
            invoke('train.py',*cmd)
        if stage in ['train','smoke','validate','all']:invoke('evaluation.py','--data',data,'--out',out,'--partition','val')
        if stage in ['freeze','all']:freeze(out)
        if stage in ['test','all']:invoke('evaluation.py','--data',data,'--out',out,'--partition','test')
        if stage in ['train','validate','test','analyze','all']:
            from analysis import analyze
            analyze(out)
        if stage in ['audit','all']:
            from audit import audit
            audit(out)
        if stage in ['export','all']:export(out)
        print('Finished:',stage,flush=True)
    except Exception as error:
        write_json(out/'LAST_ERROR.json',dict(stage=args.stage,error=str(error),type=type(error).__name__,precision_changed=False,data_changed=False));raise
    finally:
        if lock.exists():lock.unlink()

if __name__=='__main__':main()
