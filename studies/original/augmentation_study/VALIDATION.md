# Verification and limitations

This is the desktop NVIDIA-GPU version of the three-package augmentation screen. All runtime source and original architecture files are included; no notebook is required. Use START_HERE.md in the package root. The original architecture files and licences are unchanged.

Four augmentation-study tests cover profile isolation, exact range changes, rejection of an incompatible reused baseline, and synthetic three-package report creation. Fourteen inherited core tests cover the study design, sampling, forward/backward and state roundtrip, and metric conventions including parity against the official ISLES reference. These checks were rerun for the desktop package using PyTorch 2.5.1+cpu, NumPy 1.26.4 and SciPy 1.14.1. The architecture wrapper explicitly sets reentrant checkpointing to preserve the earlier implicit semantics on newer PyTorch; it does not change weights, shapes or the training objective.

No CUDA GPU or actual prepared patient dataset is available in the development workspace. No real augmentation trials or accuracy scores were generated here. The package contains real-data GPU preflight and separate ten-update smoke stages for your teammate's computer. CPU checks do not establish CUDA compatibility, memory needs, training runtime or best augmentation.

Only the predefined ranges change between candidates. Data policy, seeds, update budget, sampler and validation protocol stay fixed. Two-seed 2k-update results are a pilot, not proof of the best 45k recipe. Test data are not inferred on. The package rejects incompatible resumed studies and incompatible reuse of the old C04 baseline.

Historical core documents and validation logs are retained for provenance; the root START_HERE.md gives the current desktop commands. Some historical documents discuss the older eight-condition study. Do not use them as the entry point for this three-package comparison.

Completed desktop checks: 4 augmentation tests and 14 core tests passed. Test logs are included under validation_checks. `python verify_package.py` checks the distributed source/weight files before execution.
