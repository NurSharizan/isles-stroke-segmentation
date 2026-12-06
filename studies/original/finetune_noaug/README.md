# A–D fine-tuning: no augmentation, no duplicate records

Four controlled branches of **EfficientMedNeXt-L DWI+ADC**, on **one 16 GB NVIDIA GPU**, sequentially. This follows your HPC noaug/nodup experiment. **SegResNet and the other architectures are not needed.**

All branches start from the exact same verified **noaug/nodup best.pt**, selected at original update **23,000** within the completed 45,000-update run. Each performs **5,000 successful additional optimizer updates**: **20,000 new updates total**, plus validation/inference. Fresh AdamW and AMP scaler in every branch; no imported optimizer moments or scheduler. These are branches from selected weights, not 45,000→50,000 continuation runs.

| Branch | Learning rate | Weight decay | Bottleneck Dropout3d |
|---|---:|---:|---:|
| A_control | 0.001 | 0.08 | 0 |
| B_lower_lr | 0.0001 | 0.08 | 0 |
| C_dropout | 0.0001 | 0.08 | 0.1 |
| D_lower_wd | 0.0001 | 0.01 | 0 |

B−A isolates LR; C−B isolates dropout; D−B isolates weight decay. One-seed screening does not establish a universal optimum.

## 1. Required inputs

- The **original complete preprocessed_all** folder: cases/, split.json, training_sampling_weights.json, quality_summary.csv, summary.json, COMPLETE.json. Caches must include original masks/geometry for native-space scoring. Leave these files unchanged.
- **three_models_results_20261123.zip**, or its extracted results root containing runs/L_DWI_ADC/{best.pt,config.json,completed.json}. A directory containing this ZIP also works. Only these three L DWI+ADC files are copied; no SegResNet or other checkpoint is required.
- This code extracted outside the inputs, with a **NEW output folder** outside both code and inputs. Do not reuse the augmentation-on fine-tuning output.

Checkpoint/provenance/data checks deliberately reject the previous augmentation-on/keep-duplicates model. Expected best.pt SHA256: `ceeb2ad3c5aedbf2d3c5a395498d6d820b6f21607e5a149d8a1198185a20f54d`.

**Fixed policy:** original 175/25/50 split; **173 active training records**, excluding BOTH0090 and0169. All remaining training sampling weights are1 before normalization. Empty masks stay in their original partitions:0150/0170 training;0151 validation. The original caches/split/weights remain unchanged. effective_split.json and ACTIVE_DATA_POLICY.json record the active study policy. Integrity verification checks all original175 train+25val caches; training samples only173.

**Augmentation OFF:** no flips, rotations, scale changes, intensity shifts/gains or noise. Lesion-aware crop selection remains: lesion0.5, non-lesion foreground0.4, background0.1; empty targets sample image foreground. Original center jitter/rejection/fallback stay unchanged. Patches remain96×96×96 on1mm axes. This package does not redo preprocessing.

## 2. GPU environment

Windows Anaconda Prompt, from the extracted code folder:

```bat
conda env create -f environment.yml
conda activate isles_noaug_finetune
python install_gpu.py
python verify_package.py
```

Alternatively activate an existing working CUDA environment and run `python install_gpu.py`. The installer preserves working CUDA PyTorch and installs pinned supporting dependencies. Use Python3.10–3.12, preferably3.11. Internet is needed for first installation. Do not use CPU-only PyTorch on the GPU machine.

Default **FP16 matches the source HPC experiment**. Use the same precision/software/GPU throughout. BF16 is an explicit alternative only on supported hardware in a NEW output folder; add `--precision bf16` to every GPU-stage command. Exact hardware/environment are saved; document changes relative to the original HPC run.

## 3. Set your paths

Replace these examples with the paths on your friend's GPU computer:

```bat
set "FT_DATA=D:\stroke_project\preprocessed_all"
set "FT_TRAINED=D:\stroke_project\three_models_results_20261123.zip"
set "FT_OUT=D:\stroke_results\noaug_nodup_finetune"
```

DATA must directly contain cases/ and split.json. TRAINED can be the ZIP or extracted results root. OUT must be separate from inputs/code. Run all commands from the code folder.

Linux/HPC uses the same Python commands with absolute paths or exported `${FT_DATA}` variables instead of Windows `%FT_DATA%`. Run within an allocated GPU job. Colab is not required.

## 4. GPU preflight, then optional smoke

```bat
python run_finetune_study.py --data "%FT_DATA%" --trained "%FT_TRAINED%" --out "%FT_OUT%" --stage preflight
```

Tests actual96³ forward/backward/AdamW updates with/without dropout: microbatch1, accumulation2, one warmup+two measured successful updates each. Temporary weights are discarded. FP16 overflow reduces the scaler and retries identical patches/RNG; persistent overflow fails visibly. No automatic change to model/patch/precision.

Default PyTorch allocator cap is **12GiB**, leaving headroom on a16GB card; close other GPU applications. GPU_PREFLIGHT.json reports measured memory and an approximate20,000-update training-only time estimate. Verification, validation, plotting and exports add time. **Actual hardware fit/speed must be confirmed by this preflight.** CPU package tests are not GPU timing evidence.

Optional end-to-end technical smoke (separate smoke/ output, two updates/branch, one validation patient; cannot unlock test):

```bat
python run_finetune_study.py --data "%FT_DATA%" --trained "%FT_TRAINED%" --out "%FT_OUT%" --stage smoke
```

## 5. Train A–D and validate

```bat
python run_finetune_study.py --data "%FT_DATA%" --trained "%FT_TRAINED%" --out "%FT_OUT%" --stage train
```

Runs preflight if needed, profiles the network, evaluates the unchanged baseline on25 validation patients, then trains A/B/C/D sequentially. Original Dice+cross-entropy, deep supervision, constant LR, effective batch2 via two microbatches1, mixed precision and activation checkpointing. C adds parameter-free channel-wise Dropout3d after all original bottleneck blocks; it is inactive during inference and compatible with the author's checkpointing implementation.

Full validation every **1,000 successful additional updates**, plus baseline at additional step0. Within each branch, **highest prepared-grid validation Dice** selects best.pt, preserving the original training convention; first candidate wins ties. All5,000 updates still run. If no candidate improves, best.pt intentionally remains step0. Reports distinguish best-checkpoint results from equal-budget5,000-update results.

Every branch sees identical ordered patients/crops, starting at sampler counter90,000 verified from the completed source run. Crop RNG is independent of dropout RNG. FP16-overflow retries restore both counter and RNG and do not count toward5,000. Sample-log checksums must match across branches.

For one branch, add `--arm A_control`, `--arm B_lower_lr`, `--arm C_dropout` or `--arm D_lower_wd`. Never launch simultaneous processes into the same output. All four must finish before freeze/test.

## 6. Resume after interruption

Rerun the **same command** with identical inputs/output/code/settings/GPU/environment. Completed branches and patient evaluations are verified/reused.

- Atomic last.pt saved every100 successful updates and validation boundaries: model, optimizer, scaler, sampler counter, RNG, current step and best weights.
- Up to99 uncommitted updates may repeat after interruption. Keep the full output folder for recovery.
- Patient-level evaluation receipts preserve committed patients. Hashes detect changed artifacts.
- Do not modify source/config mid-study, delete checkpoints or reuse an unrelated output folder. Signature mismatches intentionally stop the run.
- Default shareable ZIP omits last.pt and copied starting-checkpoint inputs. `--include-last` adds fine-tuning recovery checkpoints. Keep the original checkpoint archive separately.

## 7. Review validation, freeze, then test all50

Open `evaluations/val/comparison/REPORT.html` and REPORT.md. Final method selection uses **native-grid validation Dice** among baseline+A–D, baseline first on ties. This is separate from prepared-grid within-branch checkpoint selection and is explicitly recorded.

```bat
python run_finetune_study.py --out "%FT_OUT%" --stage freeze
python run_finetune_study.py --data "%FT_DATA%" --trained "%FT_TRAINED%" --out "%FT_OUT%" --stage test
```

Freeze saves the chosen method/checkpoint hashes before test. Training/preflight/validation do not open test arrays. Test compares the same **50 original test patients** for baseline and all four branches. Do not tune thresholds or condition choice using test. These patients were already examined in your earlier experiment: call this follow-up test evaluation, not a fresh independent test. Report the validation-selected condition and label any different test winner exploratory.

Recreate completed selected-checkpoint validation exports without retraining:

```bat
python run_finetune_study.py --data "%FT_DATA%" --trained "%FT_TRAINED%" --out "%FT_OUT%" --stage validate
```

## 8. Measurements and outputs

| Requirement | Output |
|---|---|
| Dice, lesion-wise F1, absolute volume error mL, absolute lesion-count error | native_per_case.csv, prepared_per_case.csv, summary.json for each method/partition |
| HD95 mm and valid-case coverage | hd95_mm, hd95_status, hd95_mm_n_defined; explicit one-empty and entirely-missed counts |
| Empty-mask sensitivity | Separately labelled hd95_penalized_mm and empty counts |
| Small-lesion performance | Per-lesion CSV, lesion_size_recall.csv, case-average/pooled small-lesion recall |
| Extra voxel precision/recall and IoU | Per-case CSV and method_summary.csv |
| Parameters and96³ inference FLOPs | profiles/L_DWI_ADC.json;2,193,675 parameters; analytical estimate,FMA=2,operations declared |
| Training peak GPU memory/time | training_loss.csv,completed.json,training_efficiency.csv;allocated/reservedGiB |
| Mean inference time/patient and peak memory | Per-case CSV,method_summary.csv,efficiency_profile.json |
| Small,multifocal,large qualitative examples | Every-patient overlays/,small-case zooms,same-case links in REPORT.md,reference_cohorts.json |
| Geometric predictions | Native/prepared NIfTI masks in predictions/ |
| Curves and sampling audit | training_loss.csv,validation_history.csv,validation_curves.png,sample_log.csv |
| Equal-budget controlled comparisons | fixed_budget_validation_metrics.csv,controlled_fixed_budget_effects.csv |
| Best-checkpoint comparison/uncertainty | method_summary.csv,paired_differences.csv;2,500 paired-patient bootstrap resamples |
| Reproducibility | STUDY_PROTOCOL.json,effective_split.json,ACTIVE_DATA_POLICY.json,FROZEN_TEST_PROTOCOL.json,environment.txt,source_snapshot/,hashes,best.pt,local last.pt |
| Readable report | REPORT.html,REPORT.md,comparison.png,cohort_metrics.csv |

Frozen evaluation:96³ Gaussian windows,50% overlap,GPU window batch1,CPU stitching; blend logit margins; continuously map margins to native grid BEFORE >0 threshold. No TTA/ensemble/component removal. Native primary,prepared supplementary. Volume uses affine determinant. Reference annotations are not redrawn.

Lesion metrics use official ISLES26-connectivity and any-overlap lesion matching, not forced one-to-one matching. Small reference components≤1mL. Case reference total volume:small>0–1mL,medium>1–10mL,large>10mL;multifocal>1 reference component. Size cutoffs are project definitions, not official ISLES categories.

Both-empty Dice/F1=1,HD95=0;one-empty Dice/F1=0,ordinary HD95 undefined. Report HD95 finite-case mean WITH defined-case coverage/one-empty counts. Additional diagonal-penalty HD95 is a separately labelled sensitivity result. HD95=max of directed95th-percentile physical surface distances,six-neighbour surface extraction. Bootstrap intervals describe patient variation for fixed checkpoints, not training-seed variation.

Timing includes steady-state network inference plus prepared/native decisions/remapping; excludes I/O,warmup,metric calculation and plots. Network/postprocessing/model-loading/warmup timings are separately recorded. Allocated/reserved GPU memory excludes driver/display memory. Dropout is identity at inference. FLOPs are analytical patch estimates with explicit operation coverage, not whole-volume FLOPs or speed guarantees.

## 9. Share results

Training/test automatically updates **FT_OUT/NOAUG_NODUP_FINETUNE_RESULTS.zip**. Refresh after completion:

```bat
python run_finetune_study.py --out "%FT_OUT%" --stage export
```

Larger recovery export:

```bat
python run_finetune_study.py --out "%FT_OUT%" --stage export --include-last
```

Send NOAUG_NODUP_FINETUNE_RESULTS.zip for analysis. Keep the original input checkpoint archive and full output folder. Default ZIP includes four fine-tuned best.pt files, predictions/overlays/reports; excludes MRI inputs,copied starting checkpoint and last.pt. It can become large because native/prepared predictions and overlays are retained.

## 10. Single-case inference

```bat
python infer_finetuned.py --checkpoint "%FT_OUT%\runs\D_lower_wd\best.pt" --case "%FT_DATA%\cases\sub-strokecase0002.npz" --out "D:\stroke_results\single_case"
```

Replace D with the validation-selected condition and use an available case. Prediction uses DWI+ADC, not annotation voxel values. Native output geometry comes from affine/shape metadata in the cache; the annotation NPY header is read only for shape. Save source_snapshot,environment.txt,configuration and checkpoints with your report.

## Limits

This package supplies the follow-up study, not the entire report or four original architecture runs. Noaug/nodup is an ablation of the assignment's augmentation protocol; include the original augmented architecture comparison in the report too. CPU tests do not establish medical annotation correctness,new performance or16GB runtime. The GPU preflight verifies actual fit before long training. Full technical verification details are in TESTING.md.
