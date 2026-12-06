"""Synthetic reporting fixture only. Never distributed as scientific experiment results."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from common import ROOT,VARIANTS,settings,read_json,write_json,write_csv,sha,aggregate
from metrics import compute_metrics
from models import REFERENCES

def make_fixture(root):
    root=Path(root);work=root/'evaluations/test';ids=read_json(ROOT/'reference_split.json')['test'];cfg=settings();configs={}
    write_json(work/'protocol.json',dict(split='test',ids=ids,precision='bf16',smoke=False,primary_grid='native',test_protocol_signature='SYNTHETIC',evaluation=cfg['evaluation']))
    write_json(root/'FROZEN_TEST_PROTOCOL.json',dict(signature='SYNTHETIC',ids=ids))
    card=Image.new('RGB',(720,720),'white');d=ImageDraw.Draw(card);d.text((50,50),'SYNTHETIC SOFTWARE TEST - NOT PATIENT RESULTS',fill='black');d.rectangle((180,180,540,540),outline='blue',width=7)
    for variant in VARIANTS:
        folder=work/variant;folder.mkdir(parents=True);summaries={}
        for grid in ['prepared','native']:
            rows=[];lesions=[]
            for i,cid in enumerate(ids):
                truth=np.zeros((24,24,24),bool)
                if i%4==0:truth[3:5,3:5,3:5]=1
                elif i%4==1:truth[3:6,3:6,3:6]=1;truth[14:17,14:17,14:17]=1
                elif i%4==2:truth[3:16,3:16,3:16]=1
                pred=truth.copy()
                if variant=='M_DWI_ADC' and i%4==0:pred[:]=False
                if variant=='L_DWI' and i%4!=3:pred[0,0,0]=1
                row,ls=compute_metrics(pred,truth,np.diag([2.,2.,2.,1.]) if grid=='native' else np.eye(4))
                row.update(case_id=cid,step=45000,grid=grid,inference_seconds=1.,gpu_peak_allocated_gib=1.,gpu_peak_reserved_gib=2.)
                rows.append(row);lesions.extend(dict(case_id=cid,step=45000,grid=grid,**x) for x in ls)
                (folder/'overlays').mkdir(exist_ok=True);card.save(folder/'overlays'/f'{cid}.png')
            write_csv(folder/f'{grid}_per_case.csv',rows);write_csv(folder/f'{grid}_per_lesion.csv',lesions);summaries[grid]=aggregate(rows)
        write_json(folder/'COMPLETE.json',dict(ids=ids,split='test',smoke=False,data_fingerprint='SYNTHETIC FIXTURE',environment={'device':'cpu','gpu':'SYNTHETIC SOFTWARE TEST'},
            source_hashes={},output_hashes={p.name:sha(p) for p in folder.glob('*.csv')},precision='bf16',parameters=REFERENCES[variant]['parameters'],checkpoint_step=45000,
            checkpoint_comparison={'directly_comparable':False},summary=summaries,artifact_hashes={}))
        write_json(folder/'efficiency_profile.json',dict(parameters=REFERENCES[variant]['parameters'],convolution_gmacs=1.,convolution_only_gflops_fma2=2.,arithmetic_gflops_fma2=3.,
            fvcore_gflops_fma1=1.,fvcore_complete_supported_ops=False,fvcore_unsupported_ops={'synthetic':1},synthetic_fixture_not_measurement=True))
        run=root/'runs'/variant;run.mkdir(parents=True)
        write_json(run/'config.json',dict(settings=cfg,seed=2026,constructor=read_json(ROOT/'configs'/f'{variant}.json'),environment={'gpu':'SYNTHETIC CPU FIXTURE'}))
        write_json(run/'completed.json',dict(successful_optimizer_steps=45000,attempted_updates=45000,skipped_updates=0,best_step=45000,best_prepared_dice=summaries['prepared']['dice'],
            training_active_wall_seconds=1.,total_logged_update_seconds=1.,training_peak_allocated_gib=0.,training_peak_reserved_gib=0.,smoke=False,synthetic_fixture_not_training=True))
        write_csv(run/'training_loss.csv',[dict(step=i,loss=1/i) for i in [1,500,45000]])
        write_csv(run/'validation_history.csv',[dict(step=i,prepared_dice=summaries['prepared']['dice'],native_dice=summaries['native']['dice']) for i in [500,45000]])
    docs=root/'fixture_document_source';(docs/'report_template').mkdir(parents=True)
    import shutil
    shutil.copyfile(ROOT/'report_template/IEEEtran.cls',docs/'report_template/IEEEtran.cls')
    write_json(docs/'team.json',dict(title='SYNTHETIC SOFTWARE TEST: NOT EXPERIMENTAL RESULTS',authors=['Synthetic Test'],affiliation='Software QA only',course='Synthetic fixture'))
    return work,docs
