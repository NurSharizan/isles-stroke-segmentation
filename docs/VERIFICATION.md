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
| Windows CUDA architecture check | Passed | L DWI+ADC, 32³ FP32 |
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
- No full-budget or 96³ Mac training has been verified. Smoke scores are not
  model-quality results and must not be reported as final experiment performance.
- Full-volume validation can be slow with 32³ windows. Current progress is printed
  per completed case, not per window. No validated Mac runtime estimate is available.
- The pause button waits for the current update/validation. It does not interrupt
  active inference. Final updates are not committed before final validation finishes;
  force termination can therefore require repeating uncommitted updates. An initial
  Mac smoke was terminated (exit -15); a fresh run subsequently completed.
- Native launchers are not standalone dependency bundles, signed/notarized releases,
  or proof that hosted CI has run. Keep the source and selected environment available.
- Original CUDA/BF16 results remain separate from this portable FP32 baseline.
- Raw preprocessing, TTA, ensembles and fine-tuning study integration remain pending.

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
