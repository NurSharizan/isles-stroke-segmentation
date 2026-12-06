# Verification evidence and limits

Recorded 2026-12-06. Windows checks were executed locally during development.
Mac results below are based on the operator's supplied terminal logs and screenshots;
Mac result JSONs and NIfTI files have not been independently inspected here.
No patient images, individual case scores, account names or machine paths are published.

## Tested systems

- Windows: Python 3.11.9, PyTorch 2.8.0+cu128, NVIDIA RTX 5060 Ti.
- Mac: Apple Silicon M2, 8 GB unified memory, native arm64 Python 3.11 environment,
  PyTorch 2.8.0 installed for the test, MPS available.
- Portable configurations use FP32 and 32-cubed patches. CPU output stitching is
  deliberate; it does not indicate a silent replacement of GPU model execution.

## Results

| Check | Evidence | Scope |
|---|---|---|
| Four architecture checks | Passed on Windows CPU and Mac MPS | Synthetic forward/backward, optimizer replay, inference |
| Windows CUDA architecture check | Passed | L DWI+ADC, 32Â³ FP32 |
| Portable automated suite on Mac | All 18 tests passed across initial run and focused rerun | Synthetic L-model training, RNG/sample schedule, pause/resume, prediction, evaluation, metric parity and guards |
| Mac real-data smoke | Training complete; process exit 0 | Verified 200 train/validation records, 10 L-model updates, one full-volume validation case |
| Mac packaged workbench | App opened; prediction saved; process exit 0 | Loaded the smoke checkpoint and generated one full-volume prepared-grid prediction |
| Windows real-data smoke | Training complete | One L-model update and one full-volume validation case |
| Windows native workbench | Build completed | Graphical end-to-end execution still pending |

The initial Mac test suite had one path assertion failure because `/var` resolved
to `/private/var`. Resolving both paths fixed the assertion; both affected launcher
tests passed on rerun. This did not require a model or metric change.

## Known limitations

- Real-data Mac smoke and app inference tested L DWI+ADC only. Other architectures
  passed small synthetic checks; they have not completed full-volume Mac runs here.
- No full-budget or 96Â³ Mac training has been verified. Smoke scores are not
  model-quality results and must not be reported as final experiment performance.
- Full-volume validation can be slow with 32Â³ windows. No validated overall Mac
  runtime estimate is available. The progress update now reports completed windows
  and estimated remaining inference time; metric phases are reported separately.
- The initial Mac smoke was terminated (exit -15); a fresh run subsequently completed.
  That version waited for all validation before pausing or saving the final updates.
  The progress update saves before validation and cooperatively stops between windows
  or metric phases. A running native operation cannot be interrupted by this button.
- Native launchers are not standalone dependency bundles, signed/notarized releases,
  or proof that hosted CI has run. Keep the source and selected environment available.
- Original CUDA/BF16 results remain separate from this portable FP32 baseline.
- Portable TTA, ensembles, thresholds and fine-tuning/sampling options now have
  synthetic tests. Their new MPS integration tests remain pending on the user's Mac.
  Archived raw preprocessing has not been rerun end-to-end during consolidation.

## Repeat the checks

From an installed source checkout:

```sh
python -m unittest discover -s tests -v
```

On Apple Silicon, execute the synthetic integration workflow on MPS:

```sh
ISLES_TEST_DEVICE=mps ./.venv/bin/python -m unittest discover -s tests -v
```

Real-data checks require the separately obtained, complete prepared dataset.
See WORKBENCH.md; use fresh output folders and preserve their reports locally.

## Progress and pause regression tests

The added tests compare window counts and output margins with unmodified MONAI
blending on padded and uneven volumes, stop during the first/final inference
window, and check stopped-run receipts and lock cleanup. A training-control test
interrupts final validation both by a pause request and by an exception. It confirms
that the final update was already saved, completion was not claimed prematurely,
and resume reruns validation without another optimizer update. The existing real-L
model integration test continues to cover sampler/RNG replay and exported outputs.

## Study consolidation update

The operator subsequently verified the v0.1.0 Mac safe-stop button: inference began,
the stop request was logged, and the app reported "Inference stopped safely" with
exit code 0. This was an intentionally stopped prediction, not a completed mask.

The expanded suite passed 32 tests locally on Windows CPU, including real L-model
fine-tuning with dropout and Tversky/component sampling, fresh optimizer state,
step-zero baseline selection, restored TTA geometry, member-wise native remapping,
probability averaging, source/archive integrity, frozen member/threshold identity,
case-ID pairing, and micro-versus-macro small-component recall.

GitHub Actions run 47667180821 passed both Windows/macOS CPU suites and both
native launcher builds. The operator subsequently ran the expanded 32-test suite
on the M2 with ISLES_TEST_DEVICE=mps: all tests passed in 57.247 seconds. The
real-model training and fine-tuning integration tests explicitly reported MPS,
FP32, patch 32; some control and recipe-math tests deliberately use CPU or test
doubles. This does not certify full-volume ensembles or 96-cubed training on MPS.
The supplied v0.2.0 Apple Silicon app ZIP contains the rebuilt native executable.
No long research training was performed for this update.

