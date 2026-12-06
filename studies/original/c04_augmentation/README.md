# C04: augmentation ON, duplicates removed, empty masks retained

This package trains **ONE EfficientMedNeXt-L DWI+ADC model from scratch for45,000
successful optimizer updates**, then compares it with the completed BF16
noaug/nodup L control. It is not A-D fine-tuning, not an ensemble, and does not
retrain M, DWI-only or SegResNet.

The original trained noaug/nodup control is bundled in `baseline_reference/best.pt`.
It is used only for evaluation, NEVER as the new model's training initialization.
No need to retrieve another checkpoint. Your original prepared dataset is needed.

## What changes and what stays matched

|Setting|C03 existing control|C04 new run|
|---|---|---|
|Training augmentation|OFF|Original recipe ON|
|Duplicate records0090/0169|Both excluded|Both excluded|
|Supplied empty masks|Retained|Retained|
|Active records|173 train/25 validation/50 test|Same|
|Architecture|Author L adaptation,2,193,675 parameters|Same|
|Inputs|DWI+ADC, separately normalized|Same|
|Spacing/patch|1mm;96x96x96 voxels|Same|
|Effective batch|2 via microbatch1 x2 accumulation|Same|
|Seed/budget|2026/45,000 successful updates|Same|
|Optimizer|AdamW LR0.001,WD0.08,betas0.9/0.999,eps1e-8|Same|
|Schedule/loss|Constant LR; Dice+CE with original5-head supervision|Same|
|Training precision|BF16 forwards,FP32 loss/weights/optimizer|Same|
|Validation/best|Every500 updates; maximum PREPARED mean Dice, earliest tie|Same|
|Primary final reporting|Native grid|Same|
|Inference|96-cubed Gaussian windows,50% overlap,batch1,margin>0|Same|
|TTA/component removal|OFF/OFF|OFF/OFF|

Code checks original core source hashes, constructor/loss/evaluation/sampler
implementation and baseline metadata. Patient-choice and initial crop RNG are
independent of augmentation randomness. Augmentation-dependent rejection can
change accepted crop centres; we do not claim identical final transformed patches.

One disclosed numerical GUARD difference: the old control permitted counted FP32
forward retries but actually used ZERO. This new run STOPS on nonfinite values
rather than retrying. Actual finite BF16 forward arithmetic is preserved. There
is no FP16 option, no silent switch, no skipped failing cases and no loss clipping.
FP32 loss/optimizer states are intentional mixed-precision components.

A second implementation repair fixes validation-history column widths. It changes
logging, not checkpoint selection or optimization. Per-step original summaries
are retained and cross-checked against the fixed85-column history at audit.

## Original augmentation recipe

|Transformation|Probability per patch|Range|
|---|---:|---|
|Reviewed acquisition-axis0 flip|0.50|Approximate left-right axis; oblique scans are not exact anatomical reflections|
|3D rotations|0.30|Each axis -10 to +10 degrees|
|Spatial scaling|0.30|0.90-1.10|
|Intensity gain/shift|0.30|Per-channel gain0.90-1.10; shift-0.10 to+0.10|
|Gaussian noise|0.15|Mean0,SD0.025 in normalized units|

DWI,ADC and mask share each spatial transform; intensity/noise affect images only.
Images use linear interpolation, masks nearest-neighbour; zero background is
preserved. No patch renormalization, synthetic patients, GAN, CutMix or new loss.
Training-only50% lesion/40% nonlesion foreground/10% background crop requests,
12-voxel lesion-centre jitter,1% minimum foreground,8 attempts and documented
identity fallbacks match the original sampler. Enabled augmentation is stochastic;
not every patch receives every transform. Accepted settings/fallbacks are logged.

## 1. Extract and activate the SAME working16GB GPU environment

On Windows, open Anaconda Prompt inside the extracted package:

```bat
cd /d "D:\YOUR_PATH\ISLES_C04_Aug_NoDup_L_45k_BF16"
conda activate YOUR_EXISTING_WORKING_GPU_ENVIRONMENT
```

The reference run used RTX5060Ti16GB, Python3.11.9, PyTorch2.8.0+cu128,
CUDA12.8, MONAI1.5.1, NumPy1.26.4 and the pinned dependencies. Reuse that
working environment/GPU when possible. Colab is NOT required. An older V100/T4
cannot execute this native-BF16 protocol; do not silently substitute FP16.

If a new environment is necessary:

```bat
conda env create -f environment.yml
conda activate isles_c04
python install_gpu.py
```

Default checks stop on a mismatching GPU type or key software versions. The file
`runtime_comparison.json` explains the difference. Prefer restoring the matching
environment. If intentionally using a different supported BF16 setup, set
`allow_runtime_difference` to true BEFORE starting a new output; the difference
is then retained as a limitation, not silently called an augmentation-only result.
Driver/hardware/software are recorded. Run GPU stages in an allocated GPU job,
never an HPC login shell. Use32GB host RAM and local SSD if possible.

## 2. Edit just two paths in paths.json

```json
{
  "prepared_data":"D:/ISLES/preprocessed_all",
  "output":"D:/ISLES/C04_aug_nodup_L_45k_results",
  "allow_runtime_difference":false
}
```

Use your actual locations, with Windows forward slashes. Output must be NEW and
outside the code/data folders. Do not use an earlier results folder.

Input must be the exact original `preprocessed_all`, containing `cases/`,
`split.json`, `training_sampling_weights.json`, `quality_summary.csv`,
`summary.json`, `COMPLETE.json`, and250 original `.npz` caches with
`image,mask,affine,original_mask,original_mask_affine`.

Do NOT physically delete duplicates or empty records. The training sampler
excludes0090/0169; archival inputs and175/25/50 split remain unchanged. The active
training set is173. Empty0150/0170 stay in training and0151 stays in validation.
Missing labels must not be invented as zeros. `prepare_data.py` and `raw_audit.py`
are included as preprocessing source, but do not regenerate a different cache for
this matched comparison; exact reference metadata is enforced.

## 3. Verify,preflight,and inspect previews

```bat
python verify_package.py
python run_c04.py --stage tests
python run_c04.py --stage check
python run_c04.py --stage preview
```

`check` verifies train/validation caches ONLY, checks matching settings/runtime,
profiles FLOPs and runs3 real96-cubed two-microbatch BF16 AdamW updates on temporary
weights. Preflight weights are discarded; final training resets seed2026.
`GPU_PREFLIGHT.json` records real memory and estimates update-only training hours.
The default12GiB allocator cap preserves the control setting and leaves16GB-card
headroom; actual measured use is recorded, not promised. Driver/display memory is
separate. Validation/checkpoints/augmentation overhead affect elapsed time.

Open `augmentation_previews/`. Rows show the same sampled patient's unaugmented
and augmented crops with supplied masks, NOT model predictions. Crop/slice may
change after augmentation. These are training-only previews.

Optional full-pipeline10-update technical check:

```bat
python run_c04.py --stage smoke
```

It uses separate `technical_smoke/`, two validation patients, actual96-cubed
patches and cannot unlock test or count as final results. Use the full `train`
command afterwards; it does not continue the10-update smoke.

## 4. Train the ONE model for45,000 updates

```bat
python run_c04.py --stage train
```

This starts from random seed2026 initialization.45,000 updates consume90,000
recorded patch draws. Best is selected every500 updates from the same25 validation
patients. The selection score remains PREPARED Dice to match the control, even
though final result tables emphasize NATIVE Dice. Do not switch that rule after
seeing results or automatically deploy the45k final weights.

- `runs/L_DWI_ADC/last.pt`: initial state, then every100 updates and at validation;
  includes model,optimizer,scaler,RNG,draw counter and completion state.
- `best.pt`: selected weights; `best_selection.json` explains the chosen step.
- `training_loss.csv`, `sample_log.csv`, fixed-schema `validation_history.csv`.
- Original per-step validation summaries/case tables/receipts for all90 evaluations.
- `INITIALIZATION.json`: records from-scratch initialization; no baseline loading.
- Training peak allocated/reserved memory, times, environment and completion hashes.

Training then automatically re-evaluates BOTH selected checkpoints on25 validation
patients in a fresh process, writes predictions/overlays and builds the report.
The control is newly evaluated with the same current code, not compared using
only old aggregate numbers. Its results are checked against the archived control
(native test Dice about78.33%, without TTA). A mean control Dice drift>0.001 stops
selection/testing for investigation. Do not compare this no-TTA control with the
previous79.34% TTA recipe as if inference were identical.

## Recovery after interruption

Rerun the SAME command with the SAME paths/source/runtime. The launcher adds
`--resume` when `last.pt` exists. It restores optimizer,RNG and draw counter,
truncates uncommitted log rows and replays work after the most recent checkpoint.
At most99 unsaved successful updates normally repeat. Finished validation patients
are reused only when model/settings/input/artifact identities match.

A hard kill during a validation can leave the preceding committed update as the
resume point. Never load `best.pt` to resume the optimizer. Never change precision
or start a second process in the same output. Local dead-process locks are
recovered automatically; foreign-host locks are blocked by default. Only after
confirming the old HPC job ended, rerun with `--recover-previous-runtime`.

A numerical failure leaves explicit diagnostics and the previous committed state.
Investigate it; do not repeatedly change settings or discard a difficult patient.

## 5. Freeze validation choices,then test50 patients

If validation export was interrupted, finish it first:

```bat
python run_c04.py --stage validate
```

Then:

```bat
python run_c04.py --stage freeze
python run_c04.py --stage test
```

Freeze requires45k completion,90 validation checkpoints,90,000 valid sampling-log
rows, both complete25-patient validation exports and successful control
reproduction. It locks both checkpoint hashes and inference choices before test
arrays are opened. Both prespecified policies are tested. If a deployment choice
is reported, use the higher PREPARED validation Dice; control wins ties. Do not
select a different checkpoint using test Dice.

These same50 test patients have been inspected before. Label this as exploratory
follow-up analysis, not an untouched external confirmation. The2,000-step pilot
motivated this experiment; it does not guarantee a full-budget improvement or80%.

## 6. Analyze,audit,and ZIP everything

```bat
python run_c04.py --stage analyze
python run_c04.py --stage audit
python run_c04.py --stage export
```

Open `analysis/REPORT.html` or `REPORT.md`. Share the generated
`ISLES_C04_AUG_NODUP_L_45K_RESULTS.zip`, including BOTH best/last weights,
source/config/environment/split,full metrics and figures.

Optional unattended sequence after editing paths:

```bat
python run_c04.py --stage all
```

It runs preflight,previews,training,validation,freeze,follow-up test,analysis,
audit and export. The staged route allows reviewing validation before follow-up
reporting. Running it repeatedly resumes/reuses verified completed work.

## Included measurements and artifacts

- Official-style ISLES Dice,lesion-wiseF1,absolute volume difference in mL,
  absolute lesion-count difference;26-connectivity and any-overlap matching.
- Physical-space HD95,defined counts/coverage,both-empty0,one-empty undefined;
  separate explicitly labelled diagonal-penalized sensitivity score.
- Native/prepared per-case and per-reference-component tables,voxel
  precision/recall,IoU,component-size detection recall and case-size cohorts.
- Positive-patient validation Dice alongside all25; empty0151 FP volume/count.
- Parameters and analytical declared-FMA=2 FLOPs for one96-cubed2-channel pass;
  convolution-only/fvcore estimates with unsupported operators stated separately.
- Training AND inference peak allocated/reserved GPU memory; update/active time;
  mean inference seconds/case including CPU native remapping but excluding disk
  and model loading,warmup,metric computation and plotting.
- Patient-paired bootstrap95% intervals,wins/losses/ties,Wilcoxon and Holm across
  the five native primary metrics. One seed per policy; these do not establish
  training-seed uncertainty or remove repeated-test/model-selection bias.
- All75 cases' overlays and both-grid prediction NIfTIs for both policies;
  reference-only matched small,multifocal and large galleries; patient error tables.
- Training loss and validation Dice/F1 curves with matched control validation
  curves; there is no misleading voxel-accuracy graph.
- Recoverable training/evaluation receipts, source/config/data/checkpoint hashes,
  environment export,report and strict submission-artifact checklist.

The automatically generated report is an experiment report. Integrate it with
your four-model project report and actual team details; code/tests cannot certify
a grade or substitute for the report's scientific interpretation.

## Reproducible,label-free inference command

```bat
python infer.py --checkpoint "D:/ISLES/C04_aug_nodup_L_45k_results/runs/L_DWI_ADC/best.pt" --input "D:/ISLES/preprocessed_all/cases/sub-strokecase0001.npz" --output "D:/ISLES/new_predictions/case0001.nii.gz"
```

Reads only normalized `image` and `affine`; supplied annotation is not needed to
predict. Output is a binary NIfTI on the prepared1mm DWI grid. Native-grid results
for evaluation are saved separately using original native geometry. Choose a new
external output filename. Source/environment accompany the results ZIP.

## What this experiment answers

It tests augmentation ON versus OFF at45k for L DWI+ADC with duplicates excluded.
It does not independently test duplicate removal at45k, retrain all four models,
or claim that its result transfers to every architecture. The existing studies
supply L-vs-M,ADC contribution and SegResNet comparisons. Keep those results and
this additional experiment distinct in your report.
