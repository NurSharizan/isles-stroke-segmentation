# Verification and limits

The authoring environment has CPU PyTorch, without CUDA or the complete prepared
MRI dataset. No new real-patient outcome, GPU timing, memory value or improvement
is claimed by this package.

The automated suite covers:

- Both actual bundled checkpoint hashes and metadata, strict architecture loading,
  parameter counts, disabled evaluation dropout and finite real CPU forwards.
- Exactly ten configurations; modality-aligned flips and inverse flips;
  probability averaging rather than weight/logit averaging; continuous native-grid
  mapping before sigmoid; strict threshold ties and numerical boundary behavior.
- Physical HD95 and empty-mask behavior; protected validation selection and
  baseline tie behavior; separate compact-model selection and Pareto tradeoffs.
- Changed data, source, model and receipt detection; cache identity checks;
  validation-only freeze; incomplete and technical-smoke studies cannot unlock test.
- Synthetic 25-validation/50-test workflow: ten settings on both spatial grids,
  per-case tables and predictions, matched-case overlays, analytical FLOPs,
  unchanged validation selection after test, and reuse of completed outputs.

These are meaningful software checks, not evidence that the method improves
stroke segmentation. The mandatory real 96-cubed BF16 GPU preflight must pass on
the target GPU. Real validation also checks reproduction of the previously saved
N+flip-TTA threshold-0.50 control; a mean Dice drift above 0.001 stops freezing.

The final execution status and complete test transcript are included under
TEST_STATUS.json and verification/. The single-patient deployment CLI is syntax-
checked; its real BF16 GPU execution remains a target-machine check.
