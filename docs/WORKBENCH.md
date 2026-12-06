# Portable research workbench

## What is included

Training, pause/resume, prepared-input prediction, native/prepared evaluation,
validation-based checkpoint selection, and a test protocol freeze. Four original
model constructors are retained. The portable baseline uses FP32, no augmentation,
excludes both known duplicate training cases, retains empty masks, and uses the
original sampling schedule and Dice/cross-entropy loss. Default patch is 32 cubed.
All parameters are recorded in config.json. Training uses two microbatches per update.

This is a **new configuration**, not the original CUDA/BF16 experiment. A smaller
patch changes context and sampling acceptance. Do not mix scores with earlier runs
without declaring these differences. Portable options for TTA, ensembles,
thresholds, fine-tuning and sampling/loss are described in [STUDIES.md](STUDIES.md).
Raw preprocessing sources are archived, but are not a GUI workflow.

## Install this update on the Mac

Copy the extracted update's contents into your existing isles-stroke-segmentation
folder, replacing matching source files. Keep your .venv and local reports; neither
is included in this ZIP. Replacing code during an active training run is unsupported.

Open Terminal in that folder and run the full synthetic pipeline on the Apple GPU:

```sh
ISLES_TEST_DEVICE=mps ./.venv/bin/python -m unittest discover -s tests -v
```

It trains a real model for two updates on artificial prepared volumes, pauses and
resumes another identical run, compares its weights and sample schedule, exports a
prediction without labels, and computes native/prepared metrics. Temporary files
are cleaned up. No patient dataset or existing checkpoints are needed. The test
uses relaxed weight equality (atol=1e-6, rtol=1e-5) for backend numerical differences.

If this passes, open the new interface:

```sh
./.venv/bin/python workbench.py
```

Build the new Mac app after verifying the interface:

```sh
./.venv/bin/python -m PyInstaller --noconfirm --windowed --name ISLES-Workbench workbench.py
open dist/ISLES-Workbench.app
```

The app searches its parent folders for portable.py and pre-fills the .venv Python
path. If you move the app away from the source folder, select those paths manually.
This launcher still requires the source folder and installed Python environment.

## Workflow

1. **Train:** select the complete verified preprocessed_all dataset, a new external
   output folder, model, device and patch. Start with 10 updates and Smoke enabled.
   Smoke validates only the first validation case; it is not a scientific result.
   All training/validation data are verified before training; test arrays stay closed.
2. For a planned experiment, disable Smoke and enter the intended update budget.
   The full validation partition is then used. Default validation interval is 500
   and checkpoint interval is 100 (CLI can change them before starting).
3. **Pause training safely:** during training it waits for the current optimizer
   update; during validation it stops between inference windows or metric phases.
   Training progress is saved to last.pt **before** validation starts. Resume with
   exactly the same settings/output. Pending validation restarts before any further
   training, including when the requested final update was already reached.
   An abrupt crash retains the last committed checkpoint; only uncommitted updates
   need repeating. A native operation already executing must finish before a
   cooperative stop takes effect.
4. **Predict:** choose a supported best.pt, one prepared NPZ and a fresh output
   folder. The model is read from the checkpoint. Only image and affine are loaded;
   no reference mask is needed. Output is prepared_prediction.nii.gz in prepared space.
5. **Evaluate:** select val, a checkpoint, prepared data and a fresh output folder.
   Writes per-case/per-lesion CSVs, summary.json, REPORT.md and optionally prediction
   masks in both prepared and native grids. Predictions are resampled as continuous
   logit margins before thresholding on the native grid.
6. After selecting using validation, use **Freeze** with the chosen checkpoint,
   device and patch and a separate freeze folder. It records weights, metadata and
   settings without opening test arrays. Evaluate test using that JSON and identical
   settings. Prior repeated test exploration must still be disclosed in your report.

## Command-line examples

Replace paths below; macOS examples use the environment in this source folder.
On Windows substitute `.\.venv\Scripts\python.exe` and your paths.

```sh
./.venv/bin/python portable.py train --data /path/preprocessed_all --out /path/new_run --device mps --patch 32 --steps 10 --smoke
# Same command plus --resume continues the identical requested budget.
./.venv/bin/python portable.py predict --checkpoint /path/new_run/best.pt --input /path/case.npz --out /path/new_prediction --device mps --patch 32
./.venv/bin/python portable.py evaluate --data /path/preprocessed_all --checkpoint /path/new_run/best.pt --out /path/new_val --device mps --patch 32 --split val
./.venv/bin/python portable.py freeze --data /path/preprocessed_all --checkpoint /path/new_run/best.pt --out /path/freeze --device mps --patch 32
./.venv/bin/python portable.py evaluate --data /path/preprocessed_all --checkpoint /path/new_run/best.pt --out /path/new_test --device mps --patch 32 --split test --freeze /path/freeze/frozen_test_protocol.json
```

## Limits and recovery

- Inference logs show completed/total windows, percentage, elapsed time and an
  estimated remaining inference time (updated approximately every five seconds,
  when a window finishes). The estimate excludes native mapping, metrics and saving.
- Prediction/evaluation offer **Stop inference safely**. A stopped output folder
  has run_status.json marked stopped and is not a completed result. Restart those
  workflows in a new output folder; partial masks are not reusable cached results.
- If training was paused during validation, do not treat last.pt as a new
  validation-selected best checkpoint. best.pt changes only after validation succeeds.
- This update changes the source signature. Do not update source during an active
  run or use it to resume an unfinished run from an older version. Finish such runs
  with their original source. Completed older checkpoints remain usable for prediction.
- Start at 32 on the 8 GB M2. Passing this does not certify 96-cubed training.
- No silent device or precision fallback. Nonfinite values abort with the previous
  committed checkpoint preserved. Change patch/device only in a new run folder.
- Resume is intentionally strict about source, dataset, device, OS and software.
  Checkpoints can be used for prediction across systems, but that is a new inference
  configuration. Historical checkpoint formats require explicit variant/model keys.
- The complete original verified dataset is required for training/evaluation;
  raw DWI/ADC NIfTI files are not accepted by this first portable release.
- Evaluation currently restarts in a new folder after interruption; it does not
  reuse incomplete per-case results. A single patient's volumes and metrics can
  still consume substantial host memory.
- Results and models remain outside source ZIPs/public Git. No existing experiment
  weights, datasets or original results are changed by this update.
