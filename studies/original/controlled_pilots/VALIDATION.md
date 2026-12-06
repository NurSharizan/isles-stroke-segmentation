# Validation performed before delivery

This package was checked on synthetic data. **The new 16-run patient study has not been performed here. No new patient results are included.** CUDA hardware was unavailable in the checking environment; use preflight and smoke commands on your GPU before full execution.

Passed checks:

- Python syntax/import checks and eight-condition design coverage.
- All **14 automated tests** passed, including a complete synthetic 16-run analysis/report pipeline.
- Metric edge cases: identical, both empty, one empty, missed/false lesions, merged lesions, diagonal 26-connectivity, anisotropic voxel volumes and physical distances, sheared affines, and native-grid identity/out-of-field resampling.
- The four ISLES metrics matched the bundled official compatibility reference on 15 randomized synthetic mask pairs, including empty masks.
- Augmentation replay, exclusions restricted to training, image/mask flip alignment, lesion-aware sampling, binary masks and zero-background preservation.
- The actual 2,193,675-parameter model passed CPU forward/backward with five output scales for a 32-cubed input; finite gradients, saved-weight reload equivalence, and the original outside-block checkpoint path were checked.
- Full 96-cubed meta/shape propagation and low-RAM FLOP profiling were checked. The convolution-only count is 51.068864256 GMACs (102.137728512 GFLOPs with two operations per multiply-add). fvcore's FMA=1 partial estimate is 55.520933376 G operations; it flags unsupported GELU/add/padding operations. These are counting conventions/estimates, not GPU timing measurements.

The model-profile check uses shape-only 96-cubed tensors and a smaller no-gradient CPU trace with per-leaf shape rescaling to avoid retaining large 96-cubed CPU activation graphs. Full-size CUDA training/inference and resume must still be checked on the user's machine with the supplied real-data preflight and smoke workflow.

Tests exercise code correctness, not medical annotation validity, final-model convergence, or equivalence to an official challenge submission. Exact reproducibility across different hardware/library versions is not guaranteed; the runner records and checks its declared protocol.

Checked dependency versions: Python 3.12, PyTorch 2.8.0+cpu, MONAI 1.5.1, NumPy 1.26.4, SciPy 1.14.1, Matplotlib 3.9.2 and pandas 2.2.3. The CPU test log and static architecture profile are in `validation_artifacts`; they are not new patient-study results.
