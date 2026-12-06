# Validation actually performed

33 automated CPU tests pass. See verification/CPU_TEST_LOG.txt. This includes
all-four-model analysis on synthetic50-patient native prediction files (200
prediction/mask pairs), size-attributed matching and boundary cases, empty-mask
sensitivity, checkpoint/RNG/optimizer resume, protocol freeze/mutation guards,
portable baseline-winner export, exact legacy control sampling and Tversky
finite gradients/declared FP/FN convention. Four factorial policies were built
with the real author architecture and verified to share actual initial weights.

The actual supplied step33500 source checkpoint was strictly loaded into the
packaged author model. It has2193675 parameters; analytical96^3 FMA2 inference
cost113.523480624GFLOPs, no unsupported operations. This is profiling, not new
training. Actual supplied full45k per-case test CSVs were parsed and compared
with identical50-patient membership. An actual augmented A-D archive was checked
by the empty-mask sensitivity code; its original selections reproduced.

No CUDA GPU and no complete250-case prepared cache were available in the authoring
workspace. Therefore the target-GPU preflight/smoke, full real native-mask analysis
and new S0-S3/factorial training are NOT represented as already executed. They
are explicit steps in README.md. Tests with synthetic labels are software tests,
not extra clinical patients or scientific model results.

Test environment: Python3.12, PyTorch2.5.1+cpu, MONAI1.5.1. CUDA installer targets
Python3.11 and preserves a working PyTorch>=2.5 environment; when absent it installs
pinned2.8.0/cu128. GPU/software are recorded and must match across conditions.

MANIFEST_SHA256.json covers delivered immutable files. paths.json is deliberately
user-editable and excluded. __pycache__ and .pyc files are not shipped. Verify
before running. Never alter code/settings during an already-frozen experiment.
