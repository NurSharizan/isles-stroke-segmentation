# Start here: four fresh45k runs on one16GB NVIDIA GPU

Read the paths carefully. This package does **not** load your earlier trained weights: all four models start from seed2026 and train from scratch for45,000 successful updates each.

| Setting | Fixed value |
|---|---|
| Models | L DWI+ADC, M DWI+ADC, L DWI-only,3D SegResNet DWI+ADC |
| Budget | 45,000 successful optimizer updates/model;180,000 total |
| Training patients | 173 after excluding BOTH0090 and0169 |
| Validation/test | Original25/50,unchanged;patient-disjoint |
| Empty masks | Retained:0150/0170 training,0151 validation |
| Augmentation | Completely OFF: flips,rotation,scale,intensity shifts/gains,noise |
| Crops | Lesion-aware96³ patches;random crop choice/center jitter retained |
| Optimizer/loss | AdamW LR0.001,WD0.08;constant LR;Dice+cross-entropy/deep supervision |
| Effective batch | 2 via accumulation of two microbatches1 |
| Precision | Launcher automatically chooses BF16 on supported GPUs,otherwise FP16;fixed across all four |
| Numerical safety | Same-input FP32 retry if AMP logits/loss nonfinite;all retries counted,no cases removed |
| Checkpoints | Initial,last every100,emergency before invalid forward/gradient update,best validation Dice |
| Validation cadence | Every500 updates;all25 patients;best prepared-grid mean Dice,first tie retained |
| Final test | All four selected best.pt;identical50 patients/evaluator;native grid primary |
| Memory target | PyTorch allocator cap12GiB on16GB card;actual all-model preflight required |

**Assignment distinction:** your instructions deliberately disable augmentation and reduce active training from175 to173. This is a declared ablation. The code retains the remaining assignment requirements and marks these two deviations in every final audit/report. Include the existing augmented baseline separately in the overall project report.

## 1. Copy the data and extract the code

Copy your original **preprocessed_all** folder to your friend's computer. It must directly contain:

```text
preprocessed_all/
  cases/                 (all original250 prepared .npz cases)
  split.json
  training_sampling_weights.json
  quality_summary.csv
  summary.json
  COMPLETE.json
```

Keep the original cache/split/weight files unchanged. The code excludes0090/0169 at sampling time and writes effective_split.json and ACTIVE_DATA_POLICY.json. It verifies the original250-record metadata,training/validation caches and supplied geometry. It does not physically delete data or alter annotations. All active training weights are1.

Extract this code to a separate folder. Put outputs outside both the code and data folders. Use a **NEW output folder** for this version; old HPC checkpoints have different provenance and cannot be silently resumed here.

You do not need the old checkpoints or the failed HPC run. If you only have raw ISLES data,use optional preprocessing in step10.

## 2. Install once in Anaconda Prompt

Open Anaconda Prompt and change into the extracted code folder. Example only;replace with your actual location:

```bat
cd /d "D:\stroke_code\ISLES_NoAug_NoDup_45k_16GB"
conda env create -f environment.yml
conda activate stroke_noaug_nodup45k_16gb
python install_environment.py
python verify_package.py
```

Use Python3.10–3.12,preferably3.11. If you already have a working CUDA environment,activate it and run install_environment.py instead of creating another. A working CUDA PyTorch is preserved;an absent installation uses Torch2.8/cu128. CPU-only PyTorch is rejected visibly. Internet is required for dependency installation. A full MiKTeX/TeX Live installation is needed only for final PDF generation,not GPU training.

## 3. Set the two real paths

Replace the examples with paths on the GPU computer:

```bat
set "STROKE_DATA=D:\stroke_data\preprocessed_all"
set "STROKE_RUNS=D:\stroke_results\noaug_nodup_45k_16gb"
dir "%STROKE_DATA%\split.json"
dir "%STROKE_DATA%\cases"
```

If either dir command cannot find its target,correct STROKE_DATA before training. The output folder must be new and must be outside code/data. Keep enough free disk space for all checkpoints,predictions,logs and figures.

## 4. Run the entire numerical study

```bat
python -u run_full_gpu.py --data "%STROKE_DATA%" --out "%STROKE_RUNS%"
```

This performs,in order:

1. Cache/split/policy checks and the CPU regression suite.
2. Real96³ GPU forward/backward/AdamW checks for all four models. SegResNet additionally runs128 temporary updates to cover the previously observed failure region. Those temporary weights are discarded.
3. Parameter/FLOP profiling and unaugmented patch previews.
4. Technical smoke training/evaluation,clearly separate from scientific results.
5. Four full45k runs,sequentially on the same GPU,with full validation and best checkpoints.
6. Freeze checkpoint hashes,evaluation rules and50 test IDs.
7. Evaluate all50 test patients for all four models,generate comparisons/galleries/curves,and export analysis_results.zip.

Automatic precision is printed before any model runs. To choose explicitly,add --precision bf16 or --precision fp16 consistently. A precision change requires a NEW output folder. BF16 is only used if supported. The FP32 retry rule is common to all models and part of this version's fixed numerical protocol;it is not an unreported baseline change.

The GPU preflight prints actual memory and a training-only runtime estimate. Whole-volume validation every500 updates can add substantial time. No fixed completion-time guarantee is made. A preflight pass tests hardware and a limited patch sequence,not every future update.

Add --train-only to stop after training/validation and run freeze/test later. Add --skip-smoke only if this exact version's smoke already passed.

For Linux/HPC,use the same Python command with absolute paths or exported shell variables. Run inside a GPU allocation. Colab is not required. Avoid running directly from an actively synchronizing cloud folder;local SSD data/output is preferable.

## 5. Optional manual stages and individual models

Use the resolved precision printed by step4. Below assumes BF16;replace it consistently with FP16 if that is your selected setting.

```bat
python run_project.py --data "%STROKE_DATA%" --out "%STROKE_RUNS%" --precision bf16 --stage check
python run_project.py --data "%STROKE_DATA%" --out "%STROKE_RUNS%" --precision bf16 --stage smoke
python run_project.py --data "%STROKE_DATA%" --out "%STROKE_RUNS%" --precision bf16 --stage train
```

To train one model,add --variant L_DWI_ADC, M_DWI_ADC, L_DWI or SegResNet_DWI_ADC. All four still need45,000 updates. Run sequentially into the shared study output;do not launch overlapping processes there. Locks reject concurrent writes.

Explicit later evaluation:

```bat
python run_project.py --data "%STROKE_DATA%" --out "%STROKE_RUNS%" --precision bf16 --stage validate
python run_project.py --data "%STROKE_DATA%" --out "%STROKE_RUNS%" --precision bf16 --stage freeze
python run_project.py --data "%STROKE_DATA%" --out "%STROKE_RUNS%" --precision bf16 --stage test
```

Training/checkpoint selection uses25 validation patients. Test really uses50 patients. No test threshold fitting,TTA or ensemble is added. The same50 patients were examined in earlier project experiments:describe this as follow-up evaluation,not a pristine first test set.

## 6. Resume and numerical failure handling

Rerun the SAME launcher command with the same code,data,output,precision and compatible GPU/software. Completed matching models/evaluations are verified and skipped. Training restores model,optimizer,scaler,RNG and sampler;CSV rows beyond the saved step are rolled back.

- Initial last.pt is saved before update1.
- Periodic last.pt every100 successful updates;up to99 uncommitted updates may repeat after a general interruption.
- If an AMP forward/loss is nonfinite,the identical microbatch is retried in FP32 before any optimizer step. It is logged in fp32_retries.csv;no label/patient is dropped and no loss is replaced byzero.
- If FP32 also fails,an emergency pre-update last.pt is saved with the sampler/RNG restored;inspect numerical_failure.json. An unchanged failing run may fail again and needs diagnosis;the code does not hide it.
- FP16 gradient overflow skips the optimizer update,reduces the scale and replays both microbatches/RNG. It does not count toward45k.
- Inference follows the same AMP-first/FP32-window-retry rule and records retries,timing and memory.
- If an optimizer produces invalid weights,the code stops and preserves the previous committed checkpoint instead of saving corrupted weights.
- Evaluation commits per-patient receipts bound to input/model hashes,predictions and overlays;interrupted exports reuse verified patients.

Do not edit source/configs mid-run or move old results into this new study. Keep your whole output folder for recovery. If an old host died and left a foreign-host lock,first ensure its job ended,then use --recover-previous-runtime. Never run two processes against one study folder.

## 7. Where every requested measurement is saved

| Measurement/deliverable | Output |
|---|---|
| Each45k run,best/last checkpoint,full config | runs/MODEL/ |
| Train losses,timing,memory,AMP scales | training_loss.csv |
| Every sampled patient/draw/identity transform | sample_log.csv:90,000 successful patch draws/model |
| Numerical retries/failures | fp32_retries.csv when needed,completed.json,numerical_failure.json if an unrecovered failure occurred |
| Validation curves/training efficiency | training_summary/learning_curves.png,training_efficiency.csv |
| Exact environment/source/split | environment.txt,runtime_segments.json,source_snapshot/,effective_split.json,ACTIVE_DATA_POLICY.json |
| Final selected checkpoints and50IDs | FROZEN_TEST_PROTOCOL.json |
| Dice,lesion F1,AVD mL,ALD,HD95 mm | evaluations/val/MODEL/ and evaluations/test/MODEL/:native_per_case.csv,prepared_per_case.csv,summary.json |
| Precision/recall/IoU,small-component recall | Same per-case files and comparison tables |
| Components and size groups | native_per_lesion.csv,prepared_per_lesion.csv,lesion_size_recall.csv |
|96³ parameters/FLOPs | preflight_profiles/ and per-model efficiency_profile.json;complete declared analytic arithmetic and separately labelled partial fvcore counts |
| Training/inference peak memory | Allocated/reservedGiB in logs,summary/profile tables |
| Mean inference seconds/patient | All per-case values plus comparison mean;network and native-postprocessing times separate |
| Small,multifocal,large qualitative examples | Per-case overlays/,reference-only same-case gallery,QUALITATIVE_GALLERY.md |
| Spatial predictions | Native/prepared binary NIfTI files in predictions/ |
| Four-model comparisons | evaluations/test/comparison/:model_summary.csv,all_models_per_case.csv,paired_differences.csv,REPORT.html/REPORT.md,plots |
| Decoder small-infarct F1 conclusion | cohort_metrics.csv,decoder_small_infarct_paired.csv,reference_cohorts.json |
| Final report/slides/video | submission_materials/ after step8 |
| Missing-output check | SUBMISSION_AUDIT.json after --stage audit |
| Final hand-in archive | OUTPUT_NAME_SUBMISSION.zip after strict audit passes |

Native original-mask geometry is the primary final grid. Prepared1mm metrics are supplementary. Masks staybinary;continuous logit margins are mapped before thresholding. Both-empty Dice/F1=1,HD95=0. One-empty Dice/F1=0 and ordinaryHD95 undefined:always report coverage and missed-case counts. The separately labelled diagonal-penalty result is a sensitivity analysis.

Size thresholds are predeclared:small nonempty native TOTAL lesion volume≤1mL,medium>1–10mL,large>10mL,multifocal>1 reference component. Component≤1mL recall is a separate measure. These cutoffs are project-defined. Lesion metrics match the official-reference26-connected,any-overlap convention. Patient-bootstrap intervals describe fixed checkpoints,not training-seed variability.

Timing includes window extraction/transfers/network/CPU stitching plus native remapping/decisions. It excludes model/data I/O,warmup,metric calculations and plots;per-case values are preserved. Memory includes actual allocated/reserved peaks,not display/driver allocations. FLOPs describe a normal96³ network forward under an explicit convention,excluding extra diagnostic/retry work;retry counts/time are measured separately.

## 8. Generate report,slides,video and submission ZIP

After training/testing,fill actual author names(maximum3) in team.json. Team metadata may be filled later;it is not a model-training change.

```bat
python run_project.py --data "%STROKE_DATA%" --out "%STROKE_RUNS%" --stage report
python run_project.py --data "%STROKE_DATA%" --out "%STROKE_RUNS%" --stage audit
python run_project.py --data "%STROKE_DATA%" --out "%STROKE_RUNS%" --stage package
```

These create an actual-results eight-page IEEE report.tex/PDF,final PPTX with notes,and an MP4 metrics/overlay demonstration. You must review the generated scientific wording,conclusions,references and author details before submission. Code cannot guarantee a scientifically polished final report without that review.

A complete MiKTeX/TeX Live installation with pdflatex is required for the IEEE PDF. The package does not fetch a remote TeX bundle. Missing LaTeX assets produce a visible failure;training/results remain intact. Source,slides and video are generated before PDF compilation. Use `python make_report.py --out "%STROKE_RUNS%" --source-only` if you want only editable LaTeX now. After editing report.tex,recompile it with `python finalize_report.py --out "%STROKE_RUNS%"` rather than regenerating over edits.

The strict audit checks all budgets,90k sampled patches/model,policy,checkpoints,25/50coverage,metrics/HD95 coverage,FLOPs,memory/timing,predictions,galleries,environment/source and final documents. It refuses a submission-ready ZIP if anything required is missing or invalid. Eight pages are enforced;overflowing edits require shortening/recompilation. `exact_original_assignment_protocol` remains false because augmentation/exclusions intentionally differ.

To include documents in the launcher,fill team names/install LaTeX first,then add --documents. The full output folder is your recovery backup;submission ZIP omits large last.pt optimizer states and MRI inputs,but includes best.pt files.

## 9. Send results back for analysis

```bat
python run_project.py --data "%STROKE_DATA%" --out "%STROKE_RUNS%" --stage analysis-zip
```

Send analysis_results.zip. It includes logs,metrics,profiles and overlays,but excludes MRI inputs,large checkpoint files and prediction volumes. Preserve the complete output folder.

## 10. Inference and optional raw preprocessing

Reproducible label-free inference on a prepared case:

```bat
python infer.py --checkpoint "%STROKE_RUNS%\runs\L_DWI_ADC\best.pt" --input "%STROKE_DATA%\cases\sub-strokecase0001.npz" --output "D:\stroke_results\case0001_prediction.nii.gz"
```

Reads image/affine only,not mask values;the saved model determines input channels. Prediction is in prepared1mm space. Native-space predictions are produced during evaluation using preserved geometry. Do not use extra test predictions to tune the model.

Optional rebuild from raw data,only if needed:

```bat
python prepare_data.py --raw "D:\stroke_data\ISLES-2022" --centers "D:\stroke_data\center_ids.xlsx" --out "D:\stroke_data\preprocessed_rebuilt"
```

This preserves originals,checks known exceptions,normalizes DWI/ADC separately,resamples to1mm with linear images/nearest labels,and stores native annotations/affines. Original175/25/50 metadata remains archived;training independently applies the173-case policy. Unexpected annotation/geometry issues stop for review. A rebuilt data identity needs a new results folder.

## Verification limits

See docs/VALIDATION.md for checks actually run here. No actual45k GPU training or clinical validation is claimed just by creating this ZIP. Actual16GB fit and timings must pass your GPU preflight. Strict file audits do not medically verify supplied masks or guarantee high Dice.
