# Verification before release

CPU checks completed on 24 November 2026. No CUDA GPU or real MRI caches were available in this execution environment. The package's actual96³ GPU forward/backward preflight is required on the target16GB card before long training. No new medical performance or GPU speed/memory results are claimed here.

## Automated regression suite

33 unittest tests passed. Coverage includes:

- Exact A/B/C/D factor definitions; fresh AdamW settings.
- Actual EfficientMedNeXt architecture parameter count, state compatibility, dropout eval identity and activation-checkpointed backward gradients.
- Channel-wise dropout and RNG preservation during checkpoint recomputation.
- Exact interruption/resume including optimizer/RNG, stale CSV/best-checkpoint repair, and starting-checkpoint fallback.
- FP16 skipped-update simulation: identical replayed crop counter AND dropout RNG; no weight update.
- Original noaug/nodup config equality;173 active IDs,uniform weights,both duplicate exclusions,identity augmentation parameters.
- Frozen original/effective patient partitions; rejection of changed protocol; extracted-folder ambiguity detection.
- Five-method synthetic evaluation,predictions,NIfTI geometry,overlays,per-patient resume,full comparison tables/curves/controlled effects.
- Validation-only method selection and checkpoint hash freeze; smoke cannot unlock test.
- Empty/nonempty masks,physical HD95 including affine shear,26-connected lesion components,anisotropic volume,official-reference metric parity.
- Cross-platform process locks and shareable/recovery ZIP contents.

Run again in an installed environment:

```text
python -m unittest discover -s tests -v
```

The suite uses tiny synthetic training data where appropriate. Synthetic scores of1.0 are test fixtures, not patient/model results. Most tests use CPU precision and synthetic shapes; real96³ GPU mixed-precision backward is handled by preflight.

## Actual uploaded checkpoint check

See verification/REAL_CHECKPOINT_CPU_QA.json:

- Provisioning from three_models_results_20261123.zip and extracted results produced identical verified inputs.
- Exact known checkpoint SHA,original selected update23000,completed45000-update provenance,and real original config were verified.
- A study protocol was constructed from actual source config with simulated data-metadata access and CUDA configuration disabled for the CPU check. Actual caches were not verified here.
- Real loaded weights completed a finite96³ CPU forward pass,with five expected supervision output shapes.
- Dropout branch loaded the same weights strictly; eval outputs were exactly identical at every supervision scale (maximum absolute difference0).
- Actual CPU sliding-window inference ran on a synthetic input through the loaded checkpoint.
- Loaded checkpoint with p0.1 bottleneck dropout completed activation-checkpointed forward/backward on a synthetic32³ patch; gradients were finite/nonzero.
- Analytical96³ inference profile:2,193,675 parameters,113.523480624GFLOPs under the declared FMA2 convention,no unsupported arithmetic operations.

Test environment:Python3.12,PyTorch2.5.1+cpu,MONAI1.5.1. User GPU installation is separate; exact runtime is recorded by the launcher. Windows command examples were reviewed; Windows/CUDA execution was not performed here.

## Release integrity

MANIFEST_SHA256.json covers every shipped file except itself. verify_package.py checks the release without PyTorch. The ZIP is tested for CRC integrity. MRI inputs and trained weights are not bundled; supply the existing prepared dataset and source checkpoint archive as described in README.md.
