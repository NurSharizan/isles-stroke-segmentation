# Project 1: controlled duplicate / empty-mask / augmentation pilots

This ZIP implements **points 1 and 2**: eight conditions, two seeds, 2,000 successful optimizer updates per run. Total: **16 runs and 32,000 updates**. It uses the existing augmentation package, not the later augmentation-range search (point 3).

The model is the same two-channel EfficientMedNeXt-L as your earlier run. The original author architecture is bundled and checksum-verified: no repository clone is required. **No old trained weights are loaded.** The prepared data are read only; exclusions do not delete files. There is no test-set inference command in this pilot package.

## 1. What you need

- Windows or Linux, Python **3.10–3.12**, and an NVIDIA CUDA GPU. Use the working environment from your earlier GPU run when possible. Your Intel integrated-graphics laptop can inspect reports but cannot run this CUDA study.
- The original complete `preprocessed_all` directory from data preparation. It must contain `cases/*.npz`, `split.json`, `training_sampling_weights.json`, `quality_summary.csv`, `summary.json`, and `COMPLETE.json`.
- NPZ caches must include `image`, `mask`, `affine`, `original_mask`, and `original_mask_affine`. These are the prepared and original annotation grids, needed for physically meaningful native-grid evaluation.
- Free output space: allow several GB for checkpoints, prediction masks and plots. Inputs themselves are not included in this ZIP.

## 2. Windows setup: Anaconda Prompt

Extract the ZIP into a **new folder**. Open Anaconda Prompt and enter that folder. Adjust the example path to where you extracted it:

```bat
conda activate efficientmednext
cd /d "C:\path\to\Project1_Controlled_Pilots"
python --version
python install_environment.py
```

The installer retains an existing PyTorch installation. If PyTorch is absent it installs the same 2.8.0 CUDA-12.8 build used previously. A compatible NVIDIA driver is still required. It does not upgrade your installed PyTorch merely to match this example. Use a separate environment if your existing dependencies must not change.

Find your `results\preprocessed_all` folder in File Explorer and copy its address. It is **not** the raw ISLES folder and **not** the EfficientMedNeXt repository. Set the path below, keeping the quotes:

```bat
set "DATA=C:\your\actual\path\results\preprocessed_all"
dir "%DATA%\split.json"
dir "%DATA%\cases"
```

Keep results outside the data directory. The scripts reject an output directory inside the prepared dataset.

## 3. Check the package and preview augmentation

```bat
python -m unittest discover -s tests -v
python preview_augmentation.py --data "%DATA%" --out augmentation_preview --count 24
```

Inspect the PNGs in `augmentation_preview`. Before and after use the same source centre, with DWI/ADC/reference transformed together. The preview CSV records transformation parameters and lesion voxel counts. A single displayed slice cannot establish the full 3D result; check the counts too.

Then verify the data and perform a real 96-cubed GPU forward/backward check:

```bat
python preflight.py --data "%DATA%" --out preflight_result.json
```

Stop and investigate an error before starting longer runs. The package checks original cache hashes and frozen split/weights. It opens arrays for the 175 training and 25 validation patients, **not the 50 test patients**.

## 4. Run a short smoke test

```bat
python run_study.py --data "%DATA%" --out pilot_smoke --smoke --conditions C01 C02 --seeds 2026
```

This executes ten updates each for augmentation off/on and evaluates two validation patients. It also checks checkpoint reload and prediction export. Smoke scores are diagnostics, not report results. Smoke and full study directories must remain separate.

## 5. Run the actual study

```bat
python run_study.py --data "%DATA%" --out pilot_results
```

This performs all eight conditions with seed 2026, then all eight with seed 2027. It automatically validates at steps **1,000, 1,500, 2,000**, exports each run's best validation checkpoint predictions in a fresh process, profiles the architecture, and writes comparison reports.

Each validation milestone calculates prepared-grid and original-annotation-grid metrics. This is more work than Dice-only validation; the earlier ~20-hour update-only estimate does not include these evaluations, CPU surface-distance calculations, exports, profiling or checkpoints. The extra fresh-process evaluation is necessary to report inference memory without training optimizer states. Colab hardware can be slower than the previously used RTX 5060 Ti.

### Resuming

Rerun the **same command**. The runner skips completed stages and resumes its own `last.pt` for interrupted runs. Checkpoints are written every 100 successful updates and at validation milestones; up to 99 unsaved updates can be replayed. Incomplete evaluation folders are regenerated. Do not change code/config, precision, GPU model or environment halfway through one study. Do not copy old 45k checkpoints into these folders. Only load your own trusted project checkpoints.

### Running subsets

For example, run two conditions first:

```bat
python run_study.py --data "%DATA%" --out pilot_results --conditions C01 C02
```

Later run the full command to complete the remaining conditions. Keep the default two-seed design recorded even when running subsets. Use a **fresh output folder** for a different seed list, training budget, precision or augmentation configuration. Avoid multiple processes writing the same study output at once.

All runs use FP16 mixed precision by default. To use FP32 for **every** new condition consistently:

```bat
python run_study.py --data "%DATA%" --out pilot_results_fp32 --precision fp32
```

## 6. Read the analysis

Open:

```text
pilot_results/analysis/REPORT.md
pilot_results/analysis/condition_summary.csv
pilot_results/analysis/per_run_metrics.csv
pilot_results/analysis/factorial_effects_summary.csv
pilot_results/analysis/paired_comparisons.csv
pilot_results/analysis/case_failure_analysis.csv
```

CSV files open in Excel. Markdown opens in VS Code or a Markdown viewer; all conclusions and file explanations are readable as plain text too.

Plots include condition comparisons with seed SD, validation learning curves, smoothed training curves and a per-patient Dice heatmap. Each run also has `best_evaluation/overlays`, full prepared/native NIfTI predictions, per-case metrics and per-reference-lesion detection/volume tables.

To regenerate comparisons after more runs finish:

```bat
python analyze.py --study pilot_results
```

Incomplete studies are labelled incomplete. Factorial effects are emitted only when a seed has all eight conditions. Never present missing cells as zero performance.

## 7. Which result should decide the pilot ranking?

The **primary screening score** is prepared-grid mean patient Dice averaged across the three predefined checkpoints, then across the two seeds. This reduces dependence on one lucky checkpoint. Report both seed scores and their SD. The final fixed-budget and validation-selected best results are exported separately; do not mix these stages when comparing conditions.

Check lesion-F1, entire missed positive cases, empty-mask false positives, native-grid results and volume/count errors too. A tiny or seed-inconsistent gain is inconclusive. This 2,000-step study screens large effects; it cannot establish the best converged 45k-step policy or determine whether an annotation is medically correct. Any changed final training policy needs a new full-budget run before final performance claims. Do not tune on the 50 test patients.

## Linux / Colab

Linux uses the same Python commands, with an absolute data path such as `/content/project1_data/preprocessed_all`. Use the supplied **`COLAB_START.ipynb`** for upload, Drive-backed checkpoints and commands. Select a GPU runtime first. Copy prepared inputs to Colab's local disk for faster sampling while keeping results on Drive. Do not assume GPU session duration or hardware stays fixed; the runner rejects a changed GPU model within a study.

## Scope and validation

This ZIP includes code and tests, **not trained pilot outcomes**. Read `METRICS_AND_PROTOCOL.md`, `THIRD_PARTY.md` and `VALIDATION.md`. CPU checks include official-ISLES metric parity and the actual architecture's forward/backward/state reload. A CUDA smoke test on your machine remains necessary before committing to all runs.
