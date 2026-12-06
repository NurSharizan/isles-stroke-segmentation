# New no-augmentation/no-duplicates: controlled A–D fine-tuning

**Four independent arms, 5,000 successful optimizer updates per arm (20,000 total).** All four start from the SAME new L DWI+ADC `best.pt`, selected at original step 33,500. This is a controlled follow-up from a selected checkpoint, not four new 45k runs and not continuing original optimizer state to step 50k.

| Arm | Learning rate | AdamW weight decay | Bottleneck Dropout3d |
|---|---:|---:|---:|
| A_control | 0.001 | 0.08 | 0 |
| B_lower_lr | 0.0001 | 0.08 | 0 |
| C_dropout | 0.0001 | 0.08 | 0.1 |
| D_lower_wd | 0.0001 | 0.01 | 0 |

**B−A** screens learning rate; **C−B** screens dropout; **D−B** screens weight decay. Every arm uses fresh optimizer/scaler state, identical sample schedule, effective batch 2 by accumulation of two microbatches of 1, identical non-augmented data and identical evaluation. Dropout acts on bottleneck channels during training and is inactive during evaluation; no new learned parameter is added.

## Inputs: use the NEW completed 16GB run

Use your **original, complete `preprocessed_all`** folder (all 250 cached cases, `split.json`, `training_sampling_weights.json`, `quality_summary.csv`, `summary.json`, `COMPLETE.json`). Do not delete files or rewrite its split. The code excludes records **0090 and 0169 from training only**: 173 active training records, the same 25 validation records and the same 50 test records. Empty-mask records remain under the existing policy; 0150 and 0170 are in training and 0151 is in validation.

For `--trained`, use either:

- The extracted **`noaug_nodup_45k_16gb`** results folder containing `runs/`; or
- A dedicated folder containing **all four `abacktools-noaug_nodup_45k_16gb-partN-of4.zip`** files. Leave these ZIPs zipped; this program copies only its required checkpoint inputs.

This release verifies checkpoint SHA256, training configuration, split and data fingerprints, completed 45,000 updates and the actual checkpoint payload. **L DWI+ADC must be the new step-33,500 checkpoint** (`efb23aebc321b2c2144e1e46a97aee348d75d157244d053e053c6f286333bc5d`). It intentionally rejects the earlier augmented models and the earlier HPC L checkpoint selected at step 23,000.

The dataset and trained weights are not bundled in this code ZIP. Keep source, data, trained results and NEW study output as separate, non-nested folders. Allow local disk space for predictions and recovery files. Avoid a syncing OneDrive folder for active writes if a local folder is available.

## Set up once on the 16GB NVIDIA GPU computer

1. Extract this code ZIP. Open Anaconda Prompt/Terminal **inside the extracted code folder**.
2. Use Python 3.11 with a working CUDA PyTorch environment. If creating an environment:

```bat
conda env create -f environment.yml
```

Activate the environment named below, then run:

```bat
python install_gpu.py
python verify_package.py
```

The installer preserves an existing PyTorch installation; when PyTorch is absent it installs 2.8.0 with CUDA 12.8. A working NVIDIA driver is required. It refuses CPU-only PyTorch rather than pretending that it can train on a GPU. Recommended reproduction software is Python 3.11, PyTorch 2.8.0+cu128 and the supplied dependency pins.

**BF16 is the default**, matching the new RTX 5060 Ti run. Native BF16 requires a supported card; 16GB alone does not establish support. If your card has no native BF16, declare `--precision fp16` on EVERY command, use a NEW output folder and report the change. FP32 fallback for non-finite forward/loss computations is counted; FP16 scaler overflows repeat the same samples; other unusable gradients stop visibly before updating, without silently removing patients. No automatic patch-size or architecture changes occur.

Run the two packages **sequentially**, not simultaneously on the same GPU. Keep their output folders different. The preflight is a real 96-cubed GPU check; memory capacity and runtime cannot be certified by the CPU tests supplied with this ZIP.

## Measurements and interpretation

Both native annotation space (primary) and prepared 1mm space (supplementary) are evaluated. Outputs include patient-level Dice, lesion-wise F1, absolute volume difference in mL, absolute lesion-count difference, HD95 in mm with its defined-case count and empty-mask status, lesion-size/cohort summaries, paired comparisons, prediction NIfTIs, qualitative overlays and small-lesion zooms. Overlays cover small, multifocal and large lesions when that cohort exists. The shared lesion-matching implementation and empty-case conventions are saved with the source; reproduce those conventions when comparing against other evaluators.

Also included: parameter counts, arithmetic FLOPs for a 96×96×96 patch with the operation convention and unsupported-operation disclosure, peak CUDA allocated/reserved memory, mean and per-case inference timing with declared scope, environment/configuration records, input/output hashes, source snapshot and frozen test protocol. Training and inference memory are different measurements. Empty-versus-nonempty HD95 is undefined/infinite, not a fabricated zero: the report shows coverage and failures separately rather than hiding them in a finite-only mean.

Continuous predictions are mapped to native geometry **before** final decisions. Sliding-window inference uses 96-cubed patches, Gaussian blending, 50% overlap and CPU accumulation. Evaluation never augments the ground-truth annotation.

The same 50 test cases have already been examined in previous work. These are **follow-up comparisons on an already inspected test set**, not a new untouched external validation set. Select the preferred method using validation first; do not rename the best observed test result as the validation-selected winner. One seed and paired patient confidence intervals do not establish repeat-training reproducibility or clinical validity.

Missing historical training logs cannot be recreated by an inference package. This package produces measurements from its own execution and preserves the completed source run's provenance. It does not invent 45k training data.

## Recovery and checks

Rerun the SAME command with identical paths, software, GPU and settings after an interruption. Atomic, checksummed receipts reuse completed evaluation patients. Never delete a lock belonging to a process that is still running; the code checks lock ownership. Do not edit source/configuration midway. Keep the original study folder for resuming; the shareable ZIP is an analysis export, not a substitute for every recovery file.

To run CPU regression tests (no dataset required):

```bat
python -m unittest discover -s tests -v
```

See `TESTING.md` for exactly what was checked locally. No new GPU training or clinical results have been produced by creating this code package.

## Exact commands

Activate after creating the environment:

```bat
conda activate isles_new_ad_finetune
```

Replace these paths in Windows Anaconda Prompt:

```bat
set "STROKE_DATA=C:\stroke_project\preprocessed_all"
set "STROKE_TRAINED=C:\stroke_project\noaug_nodup_45k_16gb"
set "STROKE_FT_OUT=C:\stroke_project\new_noaug_nodup_AD_5000"
```

1. GPU memory/forward/backward preflight for the real 96-cubed model, including dropout:

```bat
python run_finetune_study.py --data "%STROKE_DATA%" --trained "%STROKE_TRAINED%" --out "%STROKE_FT_OUT%" --stage preflight
```

2. Train A, B, C and D sequentially (default `--arm all`), evaluating their validation checkpoints:

```bat
python run_finetune_study.py --data "%STROKE_DATA%" --trained "%STROKE_TRAINED%" --out "%STROKE_FT_OUT%" --stage train
```

3. Freeze the validation-selected method, then evaluate the baseline plus all four selected arm checkpoints on the 50 test patients:

```bat
python run_finetune_study.py --out "%STROKE_FT_OUT%" --stage freeze
python run_finetune_study.py --data "%STROKE_DATA%" --trained "%STROKE_TRAINED%" --out "%STROKE_FT_OUT%" --stage test
python run_finetune_study.py --out "%STROKE_FT_OUT%" --stage export
```

If validation was interrupted, rerun `--stage train` or use `--stage validate` with the same input/output arguments before freezing. You can run/resume a single arm with `--arm C_dropout`, for example, but all four must finish and validate before test is unlocked.

Linux/HPC uses literal paths, e.g.:

```bash
python run_finetune_study.py --data /data/preprocessed_all --trained /data/noaug_nodup_45k_16gb --out /results/new_AD --stage train
python run_finetune_study.py --out /results/new_AD --stage freeze
python run_finetune_study.py --data /data/preprocessed_all --trained /data/noaug_nodup_45k_16gb --out /results/new_AD --stage test
```

Default PyTorch allocator cap is **12 GiB** for a 16GB card. Keep the SAME explicit `--max-gpu-gib` and precision on every data-taking command if changing defaults. Driver/display memory is additional. The preflight measures actual forward/backward/AdamW usage before the four arms.

## Selection, recovery and output

Validation runs at starting step 0 and each 1,000 updates. Each arm's selected checkpoint maximizes **prepared-grid validation Dice**, following the source training convention, with the earlier checkpoint winning ties. The unchanged starting model is allowed to remain best; A still completes all 5,000 updates even if its selected result equals the baseline. Across the baseline and four selected arms, the final method is chosen by **native-grid validation Dice** before test. Fixed step-5,000 endpoints are also compared to help separate learning-rate/dropout/weight-decay effects from best-checkpoint selection.

`last.pt` is saved every 100 successful updates with model, optimizer, scaler, RNG and sampler state; identical reruns resume from it and may repeat at most the unsaved interval after interruption. Completed case exports are resumable. The data schedule starts at draw 90,000 (the source 45k run used effective batch 2), identically in every arm. AMP overflow repeats the same samples and random state rather than counting a skipped optimizer update as training.

Send **`NEW_NOAUG_NODUP_AD_RESULTS.zip`** from the new output. It includes each `best.pt`, comparison tables/plots, per-case metrics, prediction overlays, efficiency profiles and full provenance/configuration/source. The local folder also retains all resumable `last.pt` files; add `--include-last` to `--stage export` if you want those large optimizer/RNG checkpoints in the shareable ZIP too. Preserve the local folder to continue training or regenerate validation.

`infer_finetuned.py --help` gives the stand-alone inference command for a selected arm. Do not combine these fine-tuned models with TTA/ensembles as a new method without declaring that additional comparison first; this package evaluates A–D without TTA or postprocessing.
