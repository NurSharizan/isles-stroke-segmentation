# Project 1: augmentation comparison on your own GPU

Send this ZIP to the teammate with the NVIDIA GPU. Extract it first. No Google Colab or browser is needed. Use Windows or Linux, Python 3.10–3.12, and a working CUDA PyTorch installation. The project's 16–24 GB GPU target is suitable; a real-data preflight checks the actual machine before training.

## What this does

This is the augmentation-range study (step 3), not a repeat of all duplicate/empty-mask experiments. It trains EfficientMedNeXt-L on DWI+ADC from scratch under three candidate packages, with two matched seeds each. Each run is **2,000 successful optimizer updates**, not 2,000 complete models or epochs. Default: **6 short runs, 12,000 updates in total**, plus diagnostic smoke checks. These pilots screen ranges; they do not replace the final 45,000-step experiments or prove a universal best augmentation.

| Package | Rotation per axis | Spatial scale | Intensity gain | Intensity shift | Gaussian noise SD |
|---|---|---|---|---|---|
| A0 current | -10 to +10 degrees | 0.90–1.10 | 0.90–1.10 | -0.10 to +0.10 | 0.025 |
| A1 milder spatial | -5 to +5 degrees | 0.95–1.05 | same as A0 | same as A0 | same as A0 |
| A2 stronger intensity/noise | same as A0 | same as A0 | 0.85–1.15 | -0.15 to +0.15 | 0.05 |

All three retain the project-required families. Probabilities are unchanged: acquisition-axis flip 0.5, rotation 0.3, scale 0.3, gain/shift together 0.3, noise 0.15. Rotation/scale apply one shared transform to DWI, ADC and mask. Images use linear interpolation; labels use nearest-neighbour. Intensity changes affect images only, in normalized intensity units. Axis-0 reversal is an acquisition-axis flip approximately closest to left/right, not a guarantee of exact anatomical left/right in oblique scans. No 180-degree rotations or elastic deformation are introduced.

A1 tests whether gentler geometry preserves tiny lesions. A2 tests whether larger appearance variation improves robustness. Neither is assumed to be better. Keeping all other choices fixed makes the comparison interpretable; A2 assesses a package of intensity/noise changes, not each method separately.

## 1. Copy the prepared dataset separately

The ZIP contains all source code and architecture files. It does not contain the MRI dataset. Your teammate needs your COMPLETE original `results/preprocessed_all` folder, with:

- `cases/` containing the 250 patient `.npz` files;
- `split.json`, `training_sampling_weights.json`, `quality_summary.csv`, `summary.json`, `COMPLETE.json`.

Copy this whole folder to a local disk, for example `D:\stroke_project\preprocessed_all`. Do not pass the raw ISLES ZIP, the Excel file, only three example patches, or a folder of augmented screenshots. Leave all original case files present: training exclusions happen in the sampler, not by deleting files. Inputs are read only.

Training uses **173 records**: both duplicate IDs 0090/0169 excluded, empty training masks 0150/0170 kept. Validation is the SAME 25 patients, including empty case 0151. The 50 test patients are not inferred on. This fixed policy matches the earlier C04 pilot; it is a controlled comparison, not proof this data policy is optimal.

## 2. Open the correct terminal and install

Use the SAME conda/Python environment your teammate used successfully to train the original models. Activate that environment. In Windows Anaconda Prompt, enter the extracted folder (edit this example path):

```bat
cd /d D:\Project1_Augmentation_GPU
python core\install_environment.py
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')"
```

CUDA must say `True`. The installer preserves existing PyTorch and installs the pinned project libraries. If PyTorch is absent it installs torch 2.8.0 CUDA 12.8. If an installed CPU-only build says `False`, activate/fix the teammate's working CUDA environment before continuing. Use Python 3.10, 3.11 or 3.12; do not use the pinned NumPy version with Python 3.13.

Linux: enter this folder with `cd`, use forward slashes, and use your actual local data path. The Python programs are cross-platform.

## 3. Set the two paths (Windows Command Prompt)

```bat
set "STROKE_DATA=D:\stroke_project\preprocessed_all"
set "STROKE_AUG_OUT=D:\stroke_project\augmentation_GPU_results"
```

Use a NEW output folder for this study, outside the dataset and previous training results. Do not edit ranges or source files once a study has started. A changed GPU/software/data setup is rejected when resuming rather than silently pooled.

## 4. Check the data and GPU

```bat
python run_augmentation.py --data "%STROKE_DATA%" --out "%STROKE_AUG_OUT%" --stage check
```

This runs software checks, verifies training/validation input hashes, and performs a real 96-cubed GPU forward/backward pass. Stop if it errors. `GPU_PREFLIGHT.json` records the outcome. Verification can take a few minutes because it reads the actual prepared files.

## 5. Make and inspect previews

```bat
python run_augmentation.py --data "%STROKE_DATA%" --out "%STROKE_AUG_OUT%" --stage preview
```

Open the preview images under the output folder. Check that image and mask move together and that tiny lesions are still plausible. Looking different is not evidence of better model performance. The same sampling/exclusion policy is used for previews and training.

## 6. Run the short technical check

```bat
python run_augmentation.py --data "%STROKE_DATA%" --out "%STROKE_AUG_OUT%" --stage smoke
```

Ten updates per package, one seed, two validation cases: this checks the pipeline, not accuracy. Smoke outputs live separately under `smoke/` and never enter the real comparison.

## 7. Run the comparison

```bat
python run_augmentation.py --data "%STROKE_DATA%" --out "%STROKE_AUG_OUT%" --stage run
```

It trains A0, A1 and A2 sequentially, seeds 2026/2027 each, then creates the comparison. It does not train six processes at once. Leave the terminal open. Runtime depends on this GPU and whole-volume validation; no fixed hour estimate is promised.

To run one package at a time, add `--profile A0_current`, `--profile A1_milder_spatial`, or `--profile A2_stronger_intensity`. Use the same output path. Rerunning resumes its own saved `last.pt` and skips complete runs with matching settings. Do not launch two processes into the same study folder. A normal stop can repeat up to 99 unsaved updates.

Optional: `--stage all` performs checks, previews, smoke and all real trials in one command. The staged commands above make it easier to inspect each outcome.

## 8. Read and return the results

Open `comparison/REPORT.md`. Send the ENTIRE output folder back, or ZIP it. Important files:

- `package_summary.csv`: mean results across the two seeds;
- `per_seed_results.csv`: whether both seeds support the same conclusion;
- `paired_changes_by_seed.csv`: what improves and what worsens;
- previews, run logs and the comparison plots.

Dice, lesion F1, AVD, ALD, **HD95 in mm**, small-lesion recall, voxel precision/recall and IoU are calculated on the 1 mm and original annotation grids. Missing HD95 from a one-empty comparison is flagged and counted; a separately named penalized sensitivity score must not be called standard HD95. Isolated best-checkpoint evaluation records whole-case inference time and GPU memory. Parameter/FLOP counts do not change with augmentation, so this study does not reprofile the same architecture three times.

Main screening scores average checkpoints at 1,000/1,500/2,000 updates, then the two seeds. Fixed-final-step and validation-selected-best results are separate. Keep A0 if differences are small/inconsistent or improvements in one metric cause an unwanted drop in another. A short pilot can favour faster early learning and fail to predict the final 45k ranking. Confirm a chosen change in the final protocol; do not use the test split to pick ranges.

## Optional: reuse the old C04 results to save two runs

Only if BOTH old 2,000-update C04 seed results are complete and were produced with matching GPU, software, input hashes and known code:

```bat
python run_augmentation.py --data "%STROKE_DATA%" --out "D:\stroke_project\augmentation_reuse" --stage run --baseline "D:\stroke_project\old_pilot_results"
```

This leaves **4 NEW runs** (8,000 updates), reusing A0's old results. No old weight is executed. The importer requires the old study root containing `runs/C04_seed2026` and `runs/C04_seed2027`, their configs/completion files/history, per-case/per-lesion tables at 1000/1500/2000 and `best_evaluation/COMPLETE.json` plus tables. A REPORT.md alone is insufficient. If rejected, omit `--baseline` and use a NEW output folder for all six fresh runs. Do not bypass the checks.

## What this package does not change

It does not rerun steps 1/2, alter their reports, delete patients, train on test data, or modify original 45k checkpoints. The core still contains the earlier eight-condition tools for provenance; use `run_augmentation.py` here for this three-package study. See `VALIDATION.md` and `core/METRICS_AND_PROTOCOL.md` for implementation and metric details.
