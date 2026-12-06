# New no-augmentation/no-duplicates: TTA and ensembles

**No retraining.** Run four fixed recipes using the NEW completed 16GB checkpoints:

| Recipe | Prediction |
|---|---|
| Baseline | L DWI+ADC |
| Flip TTA | Original L DWI+ADC plus a spatial-axis-0 flipped pass, unflipped before averaging |
| L + L DWI | Equal probability average of L DWI+ADC and L DWI-only |
| L + SegResNet | Equal probability average of L DWI+ADC and SegResNet |

We average foreground **probabilities**, not learned weights or already thresholded masks. Each model is loaded individually. A flip follows the reviewed prepared-data axis; the affine/axis information is recorded. The M model is not used by these recipes.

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
conda activate isles_new_tta_ensemble
```

Replace these three example paths. In Windows Anaconda Prompt:

```bat
set "STROKE_DATA=C:\stroke_project\preprocessed_all"
set "STROKE_TRAINED=C:\stroke_project\noaug_nodup_45k_16gb"
set "STROKE_TTA_OUT=C:\stroke_project\new_noaug_nodup_tta_ensemble"
```

First, test GPU inference and checkpoint loading:

```bat
python run_inference_study.py --data "%STROKE_DATA%" --trained "%STROKE_TRAINED%" --out "%STROKE_TTA_OUT%" --stage preflight
```

Then run the complete comparison:

```bat
python run_inference_study.py --data "%STROKE_DATA%" --trained "%STROKE_TRAINED%" --out "%STROKE_TTA_OUT%" --stage all
```

`all` evaluates all four recipes on the same 25 validation cases, freezes the declared recipes, then evaluates the same 50 test cases. It exports results automatically. It never optimizes ensemble weights on test. If you want a pause to read validation results, use `--stage validate`, then `--stage freeze`, then `--stage test` with the same path arguments instead of `all`.

Default allocator budget is **8 GiB** to leave card headroom. This is a PyTorch allocator cap, not a guarantee of total system VRAM use. Use the SAME `--max-gpu-gib` setting on every command if changing it. CPU use is allowed only for a one-case technical smoke run (`--stage smoke --device cpu --precision fp32`), not the comparison study.

Linux/HPC uses the same Python command with literal paths, for example:

```bash
python run_inference_study.py --data /data/preprocessed_all --trained /data/noaug_nodup_45k_16gb --out /results/new_tta --stage all
```

## Results to send back

Send **`NEW_NOAUG_NODUP_INFERENCE_RESULTS.zip`** from your NEW output folder. It contains comparisons, per-case results, profiles, predictions/overlays and provenance. `evaluations/val/` and `evaluations/test/` remain separate. Baseline-reproduction checks use the supplied real run CSVs (new native validation Dice approximately 77.54%, test approximately 78.33%); differences are reported, not silently accepted as a new baseline.

Component network times are measured on actual GPU inference. Recipe time sums the required component times plus transformation/combination time. It excludes model/data loading and warm-up; it is not end-to-end application latency. Cache reads do not masquerade as faster model inference. TTA increases computation but keeps one model's parameter count; ensembles sum distinct model parameters/FLOPs, while sequential loading limits peak GPU memory.

Large continuous component caches and copied checkpoint inputs remain in the local output for recovery but are excluded from the shareable ZIP. Optional `--save-probabilities` writes additional probability NIfTIs and must be declared consistently from the first run. To regenerate the analysis/export after completion:

```bat
python run_inference_study.py --out "%STROKE_TTA_OUT%" --stage export
```
