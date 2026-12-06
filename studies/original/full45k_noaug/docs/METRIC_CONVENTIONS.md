# Spatial, metric and efficiency definitions

## Inference

Each checkpoint is selected using mean prepared-grid validation Dice at the common 500-update cadence. Final test checkpoint hashes,50 IDs,settings,precision and software/GPU are frozen before inference. There is no test-time augmentation, component removal or threshold fitting. Windows are96³, batch1,50% overlap and Gaussian blending; GPU windows are blended on CPU.

Native original-annotation-grid metrics are predeclared as primary; prepared1-mm-grid results are supplementary and always reported separately. To map back, the continuous foreground-minus-background logit margin is linearly resampled using inverse(prepared affine) times native affine, then thresholded at0. Original native reference masks are used directly. Out-of-field margin is -20/background. Masks are not redrawn and native references are not re-interpolated.

## Accuracy

- Dice=2 voxel intersection/(predicted+reference voxel counts). Both-empty1; one-empty0.
- Lesion F1=2TP/(2TP+FP+FN). Components use26-connectivity. A reference lesion is detected by ANY prediction overlap; a predicted component is FP only if it overlaps no reference. This follows the vendored official ISLES22 implementation and is not one-to-one instance matching. Both-empty1; one-empty0.
- Absolute volume difference: absolute voxel-count difference times abs(det(affine basis))/1000, in mL.
- Absolute lesion-count difference: abs(predicted component count-reference component count).
- HD95: max of the two directed95th-percentile surface distances, in physical mm. Six-neighbour erosion extracts surfaces. Orthogonal grids use spacing-aware Euclidean distance transforms; sheared grids use full world-coordinate nearest-neighbour distances. Both-empty0 by declared policy; one-empty undefined (NaN in CSV/null in JSON), explicitly flagged with coverage. It is never silently replaced with zero.
- HD95 penalized sensitivity: undefined one-empty values receive that image grid's physical diagonal. This is supplementary and NOT standard HD95.
- Voxel precision, recall and IoU are supplementary. Both-empty1; one-empty precision/recall0 by this protocol.
- Small-component recall: reference components<=1mL detected/total. Patient macro and component micro are exported separately; no reference-small-component cases have undefined per-case small recall, not a fabricated zero.

## Small-infarct F1, cohorts and overlays

Small-infarct CASES have nonzero ORIGINAL total reference volume<=1mL. Medium cases are>1 to10mL and large cases>10mL. Multifocal means more than one ORIGINAL26-connected reference component. These thresholds are supplementary declared definitions, not claimed official ISLES categories. They use references only, consistently for every model and both evaluation grids.

The required decoder question uses small-infarct case lesion F1 and L-minus-M paired differences; component recall is a separate endpoint. Gallery patients are selected by reference size/count, never model performance. All patient overlays/predictions are also exported, avoiding reliance on selected examples. Green=overlap, blue=missed reference, red=extra prediction. Labels are Boolean before colour indexing; saved clinical geometry is carried by NIfTI, while plotted panels are clearly labelled array views. ADC may be displayed for DWI-only reference, but is never passed into that network.

## Efficiency

Actual parameter counts include saved auxiliary heads and the upstream checkpoint dummy parameter. FLOPs refer to batch1 and the actual1/2-channel96³ input. L executes five heads; M executes four and upsamples its primary head; SegResNet has one output.

1. Exact shape-based convolution MACs. Conv3d: output elements times kernel volume times input-channels/groups. ConvTranspose3d: input elements times kernel volume times output-channels/groups. Conv-only FLOPs=2*MACs; this excludes other operations.
2. Declared analytic arithmetic estimate with FMA=2. Bias, add/subtract/multiply/divide/ReLU cost1/output element; GELU-erf5, GroupNorm7N+4*batch*groups, trilinear21/output element. Transcendentals cost1; coordinate/address calculation, padding, reshape and data movement cost0. Every floating operator is tracked and unsupported operators are explicit; this is an analytic operation model, not exact hardware instructions.
3. fvcore supported-op FMA=1 estimate, with its unsupported operators. It traces48³ without gradients and scales each supported leaf by exact96/48 shape/MAC ratios, with supported-op coverage checked. Uniform8x scaling is not used because transposed-convolution borders differ. A partial supported-op estimate is labelled partial, not an exact complete FLOP total.

Inference memory/time come from fresh best-checkpoint processes without optimizer state. Two warmup patches are excluded. CUDA is synchronized, peaks reset per patient, and allocated/reserved GiB recorded. Timing includes window extraction, transfers, GPU work and CPU stitching; native remapping and decisions are included; it excludes disk reads, metric calculations and plotting. The actual mean across50 patients and all per-patient values are saved. Training update time, active wall time including validation/checkpoint work, and separate memory peaks are also logged.

## Reproducibility and uncertainty

Source,configuration,data,checkpoint and output hashes are recorded; actual hardware/versions/precision and installed-package snapshots are saved. Resumption restores optimizer,scaler,RNG and sampler state and removes log rows beyond the last saved step. PyTorch safe weights-only loading is used for newly produced checkpoints; no unsafe pickle fallback is used.

All six model pairs have2,500-resample paired-patient descriptive intervals. These are conditional on the fixed single-seed checkpoints; they do not capture training-seed uncertainty, validation selection or multiple comparisons. No statistical-significance or clinical-readiness claim is automatically made. Validation selects checkpoints; test data must not tune the protocol.

## References

- EfficientMedNeXt paper: https://papers.miccai.org/miccai-2025/paper/4895_paper.pdf
- Author source: https://github.com/SLDGroup/EfficientMedNeXt (bundled commit803f7efed9b728ac93ae4e0d8a2602501135241f).
- ISLES dataset: https://zenodo.org/records/7960856 ; https://doi.org/10.1038/s41597-022-01875-5
- Official ISLES evaluation: https://github.com/ezequieldlrosa/isles22 (vendored source/version/licence retained).
- MONAI: https://docs.monai.io/en/1.5.1/metrics.html
- PyTorch2.8 AMP: https://docs.pytorch.org/docs/2.8/amp.html
- fvcore: https://github.com/facebookresearch/fvcore/blob/main/docs/flop_count.md

## Numerical safety
Every model uses the same declared AMP-first policy. Nonfinite AMP logits/loss are retried on identical inputs/weights in FP32 before an optimizer update. No patient is skipped. FP16 gradient-overflow updates replay both microbatches and RNG. Inference windows have the same FP32 retry, with all retry time/memory included. Training retry microbatches and inference retry windows are exported and audited; zero means no retries were needed. Parameter/FLOP profiles describe one normal network forward, excluding diagnostic scans and extra retry forwards.
