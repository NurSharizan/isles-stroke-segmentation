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
2. Completed: the v0.1.0 Mac native prediction/progress and safe-stop test. Windows graphical workflow execution remains to be checked separately from builds and CLI tests.
3. Measure realistic memory use before increasing patch sizes or training budgets.
4. Portable TTA/ensemble/threshold, fine-tuning, augmentation and sampling/loss options
   are implemented with separate identities. The expanded 32-test suite passed on
   the actual M2, Windows/macOS CPU CI, and locally on Windows. Full-volume study
   performance and full-size training remain outside this smoke-test evidence.
   Original raw preprocessing/analysis sources are archived; raw export is not newly certified.
5. Review against the rubric when supplied. v0.1.0 source and app downloads are published;
   new launcher versions require native rebuilding. Signing/notarization remains pending.

Public repository: https://github.com/NurSharizan/isles-stroke-segmentation
Reports and presentations belong to teammates. Existing scientific packages and
results were not changed. This is a portable FP32 baseline, not a claim of bitwise
reproduction of historic CUDA/BF16 results.

