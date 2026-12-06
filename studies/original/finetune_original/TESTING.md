# Release verification

29 CPU tests passed. The saved log is verification/CPU_TESTS.txt.

Checks include real EfficientMedNeXt-L state-dictionary compatibility and parameter count, five supervision heads, checkpointed dropout gradients and preserved dropout RNG, original sampler independence from global/dropout RNG, skipped-update sample reuse, exact interrupted/resumed optimizer/model states, step0 best-checkpoint fallback, per-patient evaluation recovery, native spatial geometry, required metrics and report/curve generation, fixed-budget factor comparisons, frozen test checkpoint checks, export contents, metric parity and Windows/POSIX locks.

The actual supplied L DWI+ADC best.pt was strictly loaded. Original and dropout-equipped evaluation outputs were exactly equal on a synthetic 96-cubed input (maximum absolute difference0). A training backward pass with checkpointed bottleneck dropout and the supplied weights was finite on a synthetic32-cubed input. These are technical checks, not patient-performance results. Detailed results are in verification/ACTUAL_CHECKPOINT_CPU.json and verification/INPUT_VERIFICATION.json.

No CUDA device or real patient arrays were available for running this new fine-tuning study here. The required real-data GPU preflight must pass on the target machine. No improvement is guaranteed or claimed.
