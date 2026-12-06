# Release verification:26 November2026

This is version3 of the full-budget no-augmentation/no-duplicates package. Earlier HPC/GPU outputs are not bundled or presented as new results.

## Checks completed here

**34 automated CPU regression tests passed**, with no failures/errors/skips. The full log is in verification/UNIT_TESTS.txt. The test environment used Python3.12,PyTorch2.5.1+cpu,MONAI1.5.1 and the pinned NumPy/SciPy/reporting dependencies. The target installer uses/preserves CUDA PyTorch separately.

Checks include actual author-derived L/M/DWI-only architectures and MONAI SegResNet forward/backward/reload on synthetic32³ patches; exact parameter counts; DWI-only ADC invariance; M output upsampling; label interpolation/normalization; train/val-only cache verification; identity-only augmentation and exclusion rules; official-reference metric parity; physical HD95/affines/empty masks; real sliding-window prediction/native mapping/NIfTI/overlay paths; per-patient result reuse; RNG/optimizer/crop restoration; Windows/Linux locks; complete comparisons and cohort analysis.

New safety checks cover finite empty-target loss; deliberate nonfinite forward outputs; counted FP32 retry with finite/nonzero gradients and unchanged weights before optimization; rejection if the FP32 retry also fails; inference retry reporting; native BF16 hardware selection; and emergency recovery before update100. A synthetic failure after two updates saved step2/counter4,and resumed weights matched uninterrupted training exactly.

The reporting fixture generated the real comparison/cohort tables,editable IEEE report source,PPTX with speaker notes and MP4 demonstration. Every fixture is synthetic and explicitly labelled;it was correctly rejected by the final submission auditor. No fixture scores or dummy patient images are included as scientific results.

All four96³ shape-aware profiles passed. See verification/shape_profiles/:

| Model | Parameters | Analytic GFLOPs,FMA=2 |
|---|---:|---:|
| L DWI+ADC |2,193,675|113.523480624|
| M DWI+ADC |2,167,273|67.959233136|
| L DWI-only |2,193,643|113.466857520|
| SegResNet DWI+ADC |18,796,866|492.619236128|

No unsupported arithmetic operators remain under the stated analytic convention. The separate fvcore estimate remains partial and lists its unsupported operators. These are architecture estimates,not measured GPU latency or actual device instruction counts.

## Checks not performed here

No CUDA GPU or actual MRI caches were available for this release verification. No new45k patient training,test metrics,16GB fit,or GPU runtime is claimed. The required target-machine preflight runs actual96³ GPU forward/backward/AdamW for all models,including128 SegResNet updates,and records memory,timing and numerical retries. A preflight pass covers that finite sequence,not all future patches.

Final IEEE PDF compilation could not be verified in this environment:automatic approval review blocked the compiler's attempted external LaTeX dependency access. The delivered compiler now targets an installed complete pdflatex distribution. Install full MiKTeX/TeX Live on the GPU computer and compile/check the8-page report after real test evaluation. Report source,slides and video generation were verified independently. Missing/invalid PDF blocks the strict final submission audit rather than being silently accepted.

## Before a real long run

Use a clean new results folder. Run the launcher,which verifies data,unit tests,profiles and the actual GPU preflight before full training. Preserve this code/environment/precision throughout the study. The documented no-augmentation/173-active-training policy is an intentional deviation from the assignment's augmented175-training baseline.

## Release integrity

MANIFEST_SHA256.json covers all distributed source/assets;verify_package.py checks it without PyTorch. team.json is deliberately editable author metadata. The delivered code ZIP has a checked CRC. Raw MRI data and trained weights are not shipped:your real run creates the weights and all quantitative/qualitative outputs. No automatic audit establishes clinical annotation correctness or guarantees high Dice.
