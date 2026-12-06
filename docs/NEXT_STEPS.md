# Acceptance and remaining work

Completed initial checks:
- Windows CPU: all four architectures, forward/backward, optimizer replay and inference.
- Windows CUDA: L DWI+ADC synthetic test; one real-data training update and full-volume
  validation on the first validation case, using 32-cubed FP32.
- User-reported M2 8 GB: all four synthetic MPS tests and the native compatibility app.
- Portable pipeline: two-update training versus paused/resumed training, sample
  scheduling, label-free NIfTI prediction, dual-grid evaluation and official metric parity.

Next acceptance steps:
1. Completed: M2 synthetic pipeline, real-data smoke, native workbench prediction (see VERIFICATION.md).
2. Progress reporting, cooperative inference stopping and pre-validation saving are implemented and regression-tested; verify the updated app on the actual Mac and Windows desktops.
3. Measure realistic memory use before increasing patch sizes or training budgets.
4. Integrate remaining workflows (raw preprocessing, TTA, ensembles, fine-tuning,
   sampling/loss studies) with their distinct experiment identities.
5. Review against the rubric when supplied; publish reviewed source and releases.
   Signing/notarization and hosted CI still require actual execution.

Public repository: https://github.com/NurSharizan/isles-stroke-segmentation
Reports and presentations belong to teammates. Existing scientific packages and
results were not changed. This is a portable FP32 baseline, not a claim of bitwise
reproduction of historic CUDA/BF16 results.
