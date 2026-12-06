# Frozen experiment protocol and metric conventions

## Eight conditions

| ID | Duplicate records 0090 / 0169 | Empty training masks 0150 / 0170 | Augmentation | Training records |
|---|---|---|---|---:|
| C01 | Keep, half weight each | Keep | Off | 175 |
| C02 | Keep, half weight each | Keep | Current | 175 |
| C03 | Exclude both | Keep | Off | 173 |
| C04 | Exclude both | Keep | Current | 173 |
| C05 | Keep, half weight each | Exclude both | Off | 173 |
| C06 | Keep, half weight each | Exclude both | Current | 173 |
| C07 | Exclude both | Exclude both | Off | 171 |
| C08 | Exclude both | Exclude both | Current | 171 |

Validation always has the same 25 patients, including empty case 0151. The 50 test patients are never inferred on. Excluded inputs are retained on disk. Remaining training sampling weights are renormalized. Same update budget means excluded-data runs draw more often from the remaining records; this is intentionally an equal-update, rather than equal-epoch, comparison.

Two seeds: 2026, 2027. Each condition starts from fresh seed-matched network initialization. Sampler streams are deterministic and resumable. Different allowed patient sets, crop rejection, and rare skipped AMP updates can change accepted patches, so we claim a matched sampling **strategy**, not pixel-identical successful draws across every run. Augmentation-off retains lesion-aware cropping and all common preprocessing.

Model: author EfficientMedNeXt-L at commit `803f7efed9b728ac93ae4e0d8a2602501135241f`, two DWI/ADC channels, two output classes, width 32, block counts [3,4,4,4,4,4,4,4,3], five supervision heads, 2,193,675 parameters including auxiliary heads/dummy checkpoint parameter. AdamW lr 0.001, weight decay 0.08, constant learning rate, effective batch size 2 through accumulation. Equal foreground Dice-loss and cross-entropy terms; deep-supervision weights are [16,8,4,2,1]/31, retaining the earlier project implementation. These weights differ from the equal weights described in the paper; disclose this adaptation.

The default budget is 2,000 successful updates; skipped AMP-overflow attempts do not count. Persistent nonfinite loss/FP32 gradients abort rather than silently proceeding. No threshold tuning: foreground is foreground-minus-background logit margin >0; no component removal or postprocessing.

## Augmentation on

| Method | Range | Probability |
|---|---|---:|
| Existing acquisition-axis flip (closest to LR, not exact anatomical LR in oblique scans) | Axis 0 reversal | 0.5 |
| Rotation | Each axis uniform -10 to +10 degrees | 0.3 |
| Isotropic anatomical scaling | Uniform 0.90 to 1.10 | 0.3 |
| Per-channel intensity gain and offset | Gain 0.90–1.10, offset -0.10 to +0.10 | 0.3 together |
| Gaussian intensity noise | Mean 0, fixed SD 0.025 | 0.15 |

Spatial changes share one composed transform across DWI, ADC and reference. Image interpolation is linear; mask interpolation nearest neighbour. Intensity/noise affect only image support, not masks or zero-valued background. Scales >1 enlarge anatomy. No 180-degree rotations, elastic distortions or extra methods are introduced. This is the existing conservative package, not an optimized universal augmentation prescription.

## Prepared and native grids

Whole-volume sliding-window inference uses 96-cubed patches, window batch size 1, 50% overlap, Gaussian blending, GPU patch prediction and CPU stitching. Prepared metrics use the supplied 1 mm mask and affine. Native metrics linearly resample the continuous logit margin using inverse(prepared affine) x native affine, then threshold on the **original annotation grid**. The original reference mask is used directly, without re-interpolating it. Out-of-field margin is -20 (background). This is local validation on provided annotations, not an official challenge submission.

## Metrics

- **Dice**: 2TP voxels/(predicted voxels + reference voxels); both-empty=1, one-empty=0.
- **Lesion-wise F1**: 2TP lesions/(2TP+FP+FN). 26-connected components. A reference component is detected by any prediction overlap. A predicted component is false positive only if it overlaps no reference component. This matches official ISLES22 and is deliberately **not** one-to-one instance matching. Both-empty=1. Merged/split predictions can be treated differently from one-to-one matching.
- **AVD (mL)**: absolute predicted-minus-reference voxel count x absolute determinant(affine basis)/1000. Native voxel dimensions may be anisotropic.
- **ALD**: absolute difference in 26-connected lesion counts.
- **HD95 (mm)**: maximum of the two directed 95th-percentile surface distances. Six-neighbour erosion extracts the boundary. Orthogonal grids use spacing-aware Euclidean distance transforms; sheared affines use full world coordinates and nearest-neighbour point queries. Both-empty=0 by declared policy. One-empty is undefined (CSV NaN/JSON null), with status and coverage counts. Do not compare defined-only HD95 means without checking failed/undefined cases.
- **HD95 penalized sensitivity score (mm)**: identical to HD95 when defined, but one-empty masks get the physical grid-diagonal distance. It prevents an entire missed lesion case from disappearing from this supplementary mean. It is explicitly **not standard HD95**.
- **Small-lesion recall**: detection rate for individual reference components with volume <=1 mL. Per-case macro and aggregate micro recall are separate. This size threshold is a declared supplementary analysis, not an official ISLES metric.
- **Voxel precision, recall and IoU**: supplementary foreground measures. Both-empty precision/recall/IoU=1; one-empty precision/recall=0 by the study convention.

No F1 or HD95 is inferred from a Dice number: each is calculated from complete 3D prediction/reference masks. Per-lesion CSVs record native/prepared lesion volume, detection and size bin; these grids can have different component counts after resampling.

## Efficiency

Isolated `best_evaluation` runs load the model in a fresh process without training optimizer states. Two GPU warmup patches are excluded. CUDA is synchronized around whole-case sliding-window prediction. Timings include patch extraction, GPU work, transfer and CPU stitching; exclude disk reading, native-grid resampling, metrics and plotting. Report inference mean per case and per-case values. Peak allocated/reserved GiB are recorded per case. Hardware and precision are fixed within a study. Training-process validation also records memory, but only the isolated best-checkpoint values should be used as inference-memory results.

The model profile records all parameters, convolution-only GMACs and FLOPs (2 operations per multiply-add), and fvcore's operation estimate (1 per fused multiply-add). All five returned prediction heads are included, matching this inference implementation. Non-convolution operations are excluded from the conv-only count. To limit CPU memory, exact convolution counts use 96-cubed meta/shape tensors; fvcore traces a 48-cubed input without gradients and rescales each supported leaf module using its exact 96/48 shape-derived ratio. Convolutions use MAC ratios; normalization uses element-count ratios. Coverage of all supported operations is checked. A uniform eightfold scale would be wrong at transposed-convolution borders, so it is not used. fvcore unsupported operators are listed, and its estimate is explicitly partial if any remain. Do not label a partial count as an exact complete FLOP count or compare conventions blindly with the paper. Target counts concern a 96-cubed, two-channel input; paper values for different channel/class counts are not copied.

## Comparative analysis

Primary endpoint: prepared-grid case-mean Dice averaged over steps 1000/1500/2000, then seeds. Final-fixed-budget and best-validation checkpoints are supplementary stages kept separate. The best checkpoint is selected using prepared Dice only.

Factorial main effects average high-minus-low contrasts over the other factors **within each seed**. Two-factor interactions are differences of differences; the three-factor contrast is a difference of those interactions. All condition pairs also have paired patient differences using matching seeds and checkpoints. A 2,500-resample patient bootstrap gives a **descriptive interval conditional on these seeds**. No p-values, clinical claims or significance declarations are generated. These intervals do not capture two-seed training uncertainty, validation-based selection bias or multiple comparisons. Partial matrices are labelled incomplete; factorial estimates require all eight conditions within a seed.

References: https://github.com/ezequieldlrosa/isles22 ; https://www.nature.com/articles/s41597-022-01875-5 ; https://papers.miccai.org/miccai-2025/paper/4895_paper.pdf ; https://docs.monai.io/en/stable/metrics.html ; https://github.com/facebookresearch/fvcore/blob/main/docs/flop_count.md
