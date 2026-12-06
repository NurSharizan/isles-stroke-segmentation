# Verification of this release

- 38 CPU regression tests passed; see `verification/cpu_regression_tests.txt`.
- Actual new uploaded checkpoint(s), not synthetic stand-ins, passed strict provenance checks and architecture state loading from the four-part result archive and an extracted folder. A nested smoke folder did not override the real run. See `verification/actual_checkpoint_checks.txt`.
- The real new L checkpoint produced finite inference, exact dropout/no-dropout identity in evaluation, and finite 32-cubed training gradients through bottleneck dropout with author activation checkpointing.
- Regression tests cover physical-space/empty-mask metrics, inverse flip and probability averaging (where relevant), dataset policy and identity checks, checkpoint/RNG/sampling recovery, evaluation interruption/reuse, frozen-test guards and lock handling.
- The CPU tests used PyTorch2.5.1+cpu; the declared GPU reproduction environment uses the supplied pins and defaults to PyTorch2.8.0+cu128/BF16. GPU preflight tests the actual installation before the study.
- No CUDA GPU or user MRI cache is available in this build environment. **GPU fit/speed, complete new study outputs and numerical reproduction of the source run's Dice must still be checked on the target computer.** Supplied baseline-reference CSVs make drift visible.
- Synthetic-array test scores are technical assertions, not patient results. Creating this release did not train new models.

Run `python verify_package.py` to check release integrity, then follow `README.md`.
