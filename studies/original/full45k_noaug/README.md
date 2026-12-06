# Project 1: full 45k GPU study, NO augmentation, BOTH duplicates excluded

Start with **START_HERE.md**. Source code, all four architectures and licenses are included. This v3 package adds explicit numerical recovery for the previous SegResNet failure: automatic BF16/FP16 selection, counted same-input FP32 retries, initial/emergency checkpoints, and a128-update SegResNet GPU preflight. Train fresh EfficientMedNeXt-L DWI+ADC, EfficientMedNeXt-M DWI+ADC, EfficientMedNeXt-L DWI-only, and 3D SegResNet DWI+ADC for **45,000 successful optimizer updates each** (180,000 total), sequentially on one NVIDIA GPU.

This experiment uses **173 active training / 25 validation / 50 test records**: original training IDs 0090/0169 are excluded. Every remaining training record has weight 1. Empty masks 0150/0170 remain in training and 0151 remains in validation. Original data, split and archived weights are preserved. `effective_split.json` and `ACTIVE_DATA_POLICY.json` record the actual policy.

All transform augmentation is hard-disabled: no flips, rotations, scaling, intensity changes or noise. Random lesion-aware patch selection remains, with the original crop distribution and centre jitter. Identity crops are tested against exact integer-grid array extraction; the logs must contain only identity transforms.

**Assignment distinction:** the original instructions specify augmentation and 175 active training records. This requested experiment deliberately differs in those two respects. It maintains the architecture/training/evaluation/deliverable tooling, but must be reported as the no-augmentation/exclude-both experiment. Changing both factors together cannot identify their separate effects.

Included: optional raw audit/preprocessing; 1-mm normalized cached inputs; resumable AMP training; validation every 500 updates; best-validation-Dice checkpoints; explicit frozen 50-test evaluation; official-style Dice/F1/AVD/ALD, physical HD95 with empty-mask coverage; per-case/per-lesion results; native/prepared grids; parameters and 96-cubed FLOP profiles; training/inference memory; synchronized inference timing; small/multifocal/large overlays; matched-patient comparisons; report/PDF/slides/video generators; and a strict final output audit.

A code ZIP is not an already-trained scientific submission. No fresh 45k model or GPU measurement is fabricated here. Your real runs generate the checkpoints, measurements and reports. `docs/REQUIREMENTS_MATRIX.md` maps every assignment requirement and explicitly lists deviations.
