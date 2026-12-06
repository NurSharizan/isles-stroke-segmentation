"""CPU summaries and global freeze: all training and validation must precede test."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from result_io import ROOT,read,write,sha,frame,verify_evaluation
from statistics_tools import paired

SCREEN=['S0_control','S1_components','S2_tversky','S3_combination']
CELLS=['F0_aug_on_keep','F1_aug_off_keep','F2_aug_on_drop','F3_aug_off_drop']
METRICS=['dice','lesion_f1','avd_ml','ald','hd95_mm']

def jobs(root,mode):
    root=Path(root)
    if mode=='screen':return[(root/f'seed_{s}',s)for s in [2026,2027]]
    return[(root/f'seed_2026/{c}',2026)for c in CELLS]

def validated(root,mode):
    result={};split=read(ROOT/'reference_split.json');contracts=[]
    for folder,seed in jobs(root,mode):
        p=read(folder/'STUDY_PROTOCOL.json')
        import json
        raw={k:v for k,v in p.items()if k!='signature'}
        if hashlib.sha256(json.dumps(raw,sort_keys=True).encode()).hexdigest()!=p['signature']:raise ValueError('Study protocol content/signature changed.')
        if p['smoke']or p['config']['precision']!='bf16':raise ValueError('Only non-smoke BF16 studies can unlock testing.')
        nuisance_keys=['optimizer_steps','validation_interval','checkpoint_interval','effective_batch_size','microbatch_size','precision','optimizer','learning_rate_schedule','loss','spatial','evaluation','numerical']
        env={k:v for k,v in p['environment'].items()if k not in ['gpu_uuid','platform','cuda_visible_devices','torch_num_interop_threads']}
        contracts.append(dict(config={k:p['config'][k]for k in nuisance_keys},environment=env,metadata=p['metadata_hashes'],source=p['source_hashes']))
        expected=SCREEN if mode=='screen'else[folder.name]
        if list(p['arms'])!=expected or p['seed']!=seed:raise ValueError('Wrong conditions/seeds.')
        expected_steps=3000 if mode=='screen' else 45000
        if p['config']['optimizer_steps']!=expected_steps:raise ValueError('Budget differs from predeclared study.')
        items={}
        for arm in ['baseline']+expected:
            if arm!='baseline':
                done=read(folder/'runs'/arm/'completed.json')
                if done['steps']!=expected_steps or done['study_signature']!=p['signature']:raise ValueError('Incomplete run '+arm)
                for name,key in [('best.pt','best_sha256'),('last.pt','last_sha256'),('sample_log.csv','sample_log_sha256')]:
                    if sha(folder/'runs'/arm/name)!=done[key]:raise ValueError('Changed completed training artifact.')
            cf=folder/'evaluations/val'/arm;obj=read(cf/'COMPLETE.json')
            if obj['identity']['study_signature']!=p['signature']or obj['identity']['ids']!=split['val']:raise ValueError('Wrong validation identity.')
            audit=verify_evaluation(cf)
            if audit['receipt_files_unavailable']:raise ValueError('Complete validation artifacts required before freeze.')
            cp=folder/('inputs/runs/L_DWI_ADC/best.pt'if arm=='baseline'else f'runs/{arm}/best.pt')
            if sha(cp)!=obj['identity']['checkpoint_sha256']:raise ValueError('Checkpoint changed after validation.')
            items[arm]=dict(checkpoint_sha256=sha(cp),validation_complete_sha256=sha(cf/'COMPLETE.json'),
                            native_val_dice=float(obj['summary']['native']['dice']))
        result[str(folder.relative_to(root))]=dict(study_signature=p['signature'],seed=seed,items=items,
            initial_state_sha256=p.get('initial_state_sha256'),source_hashes=p['source_hashes'])
    if any(c!=contracts[0]for c in contracts):raise ValueError('Nuisance settings, source, data, GPU type or software differ between conditions/seeds.')
    if mode=='screen':
        if len({v['items']['baseline']['checkpoint_sha256']for v in result.values()})!=1:raise ValueError('Different screen starting weights.')
    else:
        if len({v['initial_state_sha256']for v in result.values()})!=1:raise ValueError('Factorial initialization differs.')
        if len({str(sorted(v['source_hashes'].items()))for v in result.values()})!=1:raise ValueError('Factorial source differs.')
    return result

def freeze_study(root,mode='screen',write=True):
    from result_io import write as save
    root=Path(root);v=validated(root,mode)
    order=['baseline']+SCREEN if mode=='screen'else CELLS
    scores={m:[]for m in order}
    for run in v.values():
        for m,record in run['items'].items():
            if m in scores:scores[m].append(record['native_val_dice'])
    means={m:float(np.mean(x))for m,x in scores.items()}
    winner=max(order,key=lambda m:means[m])
    result=dict(analysis_code_sha256={name:sha(ROOT/name)for name in ['study_summary.py','result_io.py','statistics_tools.py']},mode=mode,precision='bf16',validation_records=v,mean_validation_native_dice=means,
        validation_selected_condition=winner,deployment_seed=2026,
        selection='Mean native validation Dice across two sampling seeds; baseline wins exact ties; deploy seed2026 predeclared, not best seed.'if mode=='screen'else'Native validation Dice across four fresh45k L-only policies; declared order wins ties.',
        evaluated_methods='All predeclared selected checkpoints; test comparisons exploratory after prior test exposure.',
        test_ids=read(ROOT/'reference_split.json')['test'])
    path=root/'FROZEN_TEST_PROTOCOL.json'
    if path.exists()and read(path)!=result:raise ValueError('Frozen validation/model identity changed.')
    if write:save(path,result)
    return result

def summarize_study(root,mode='screen',partition='val'):
    root=Path(root);dest=root/'comparison'/partition;dest.mkdir(parents=True,exist_ok=True)
    records=validated(root,mode);ids=read(ROOT/'reference_split.json')[partition];rows=[];tables={};terminal={};audits=[]
    training=[]
    for folder,seed in jobs(root,mode):
        p=read(folder/'STUDY_PROTOCOL.json');arms=list(p['arms']);logs={}
        for arm in ['baseline']+arms:
            cf=folder/'evaluations'/partition/arm;obj=read(cf/'COMPLETE.json');verify_evaluation(cf)
            df=frame(cf/'native_per_case.csv',ids);tables[(seed,arm)]=df
            ep=read(cf/'efficiency_profile.json')
            rows.append(dict(seed=seed,condition=arm,n_cases=len(df),**{k:float(df[k].mean())for k in METRICS},
                hd95_n_defined=int(df.hd95_mm.notna().sum()),parameters=ep['parameters'],FLOPs_96cubed_FMA2=ep['arithmetic_gflops_fma2']*1e9,
                inference_seconds=float(df.inference_seconds.mean()),peak_inference_allocated_gib=float(df.gpu_peak_allocated_gib.max())))
            if arm!='baseline':
                run=folder/'runs'/arm;done=read(run/'completed.json');logs[arm]=pd.read_csv(run/'sample_log.csv')
                terminal[(seed,arm)]=frame(run/'validation'/f'step_{p["config"]["optimizer_steps"]}'/'native_per_case.csv',read(ROOT/'reference_split.json')['val'])
                training.append(dict(seed=seed,condition=arm,steps=done['steps'],selected_step=done['best_additional_step'],
                    selected_step_is_additional=(mode=='screen'),training_hours=done['active_wall_seconds']/3600,
                    training_peak_allocated_gib=done['training_peak_allocated_gib'],training_peak_reserved_gib=done['training_peak_reserved_gib'],
                    skipped=done['skipped_updates'],forward_precision='bf16',FP32_forward_retries=done['fp32_retry_microbatches_successful_updates']))
        if mode=='screen':
            case_mode_cols=['step','draw_index','case_id','sampling_mode']
            assert all(logs[arm][case_mode_cols].equals(logs[arms[0]][case_mode_cols])for arm in arms), 'Patient/mode streams differ.'
            for a,b in [('S0_control','S2_tversky'),('S1_components','S3_combination')]:
                if not logs[a].equals(logs[b]):raise ValueError('Loss-only arms did not receive identical patches.')
            audits.append(dict(seed=seed,matched_patient_and_mode_streams=True,matched_loss_only_patch_streams=True))
    df=pd.DataFrame(rows);df.to_csv(dest/'selected_metrics_by_seed.csv',index=False)
    df.groupby('condition')[METRICS].agg(['mean','std']).to_csv(dest/'condition_means_and_seed_SD.csv')
    pd.DataFrame(training).to_csv(dest/'training_efficiency.csv',index=False);write(dest/'sampling_comparability.json',audits)
    effects=[]
    pairs=([('S1_components','S0_control','sampling'),('S2_tversky','S0_control','loss'),('S3_combination','S2_tversky','sampling_with_Tversky'),('S3_combination','S1_components','loss_with_components')]
        if mode=='screen'else[('F0_aug_on_keep','F1_aug_off_keep','augmentation_with_duplicates'),('F2_aug_on_drop','F3_aug_off_drop','augmentation_without_duplicates'),('F0_aug_on_keep','F2_aug_on_drop','duplicate_retention_with_augmentation'),('F1_aug_off_keep','F3_aug_off_drop','duplicate_retention_without_augmentation')])
    available_seeds=[2026,2027]if mode=='screen'else[2026]
    for stage,tab in [('selected_'+partition,tables),('fixed_terminal_validation',terminal)]:
        for a,b,label in pairs:
            for seed in available_seeds:
                for metric in METRICS:effects.append(dict(stage=stage,seed=seed,factor=label,A=a,B=b,metric=metric,**paired(tab[seed,a][metric],tab[seed,b][metric])))
        for seed in available_seeds:
            a,b,c,d=SCREEN if mode=='screen'else CELLS
            for metric in METRICS:
                # Screen S3-S2-S1+S0; factorial F0-F1-F2+F3.
                delta=(tab[seed,d][metric]-tab[seed,c][metric]-tab[seed,b][metric]+tab[seed,a][metric])
                effects.append(dict(stage=stage,seed=seed,factor='interaction',A='difference of differences',B='zero',metric=metric,**paired(delta,np.zeros(len(delta)))))
    pd.DataFrame(effects).to_csv(dest/'controlled_effects_and_interactions.csv',index=False)
    note=('Two sampling seeds share the SAME pretrained weights. They measure branch/patch-stream variability, not independent full-training reproduction. '
          'S0 and S2 see identical ordered crops, as do S1 and S3. Every arm shares patient/mode draws within seed; component-centre changes are intentional. '
          if mode=='screen'else'Four fresh45000-update L-only policies, same initialization/seed/software/BF16/optimizer/evaluator. Retained duplicates have0.5 weight each; excluded policy has173 active records. '
          'This independently tests augmentation and duplicate effects for L DWI+ADC; it does not establish the effect for every architecture or multiple seeds. ')
    (dest/'REPORT.md').write_text('# '+mode+' study\n\n'+note+'\n\nSelected checkpoints use prepared validation Dice; final condition uses native validation Dice. Fixed-terminal comparisons isolate equal training budget and are reported separately. Patient bootstrap does not capture full-training uncertainty. HD95 undefined coverage is explicit. No thresholds or postprocessing tuned.\n\n'+df.to_string(index=False)+'\n',encoding='utf-8')
    write(dest/'STATUS.json',dict(status='COMPLETE',mode=mode,partition=partition))
    return rows
