# Coverage, scientific definitions and limitations

## Required project evidence

|Requirement|Where/how covered|
|---|---|
|Fixed175/25/50 split|reference_split.json, prepared-data hash/identity checks|
|DWI+ADC, no FLAIR|2-channel prepared cache, pinned constructor/source checkpoint|
|1mm,96^3|existing prepared cache validated; real-patch GPU preflight|
|L/M and DWI/ADC and SegResNet comparisons|analyze_project.py on four completed full45k outputs|
|45k primary experiments|input completed runs; factorial optionally adds four new L-only runs|
|Augmentation prescribed by project|existing augmented full45k study remains primary protocol evidence; noaug is an ablation|
|Dice, F1, AVD, ALD, HD95|shared gpu_core/metrics.py; native/prepared tables; raw prediction recheck|
|Params,FLOPs96^3|same analytical FMA2 profiler for all new L checkpoints; existing four-model profiles retained|
|GPU memory|separate training and inference peak allocated/reserved values|
|Inference speed|per-case inference+native/prepared mapping; excludes load,warmup,metrics,plots|
|Per-case and per-lesion evidence|CSV tables and NIfTI predictions|
|Small/multifocal/large overlays|four-model native views and new-checkpoint prepared views|
|Decoder small-lesion F1 question|case-cohort official-style F1 + explicitly defined size-attributed component F1 and intervals|
|Statistical consistency|paired patient bootstrap,Wilcoxon,Holm,rank-biserial,Cohen dz,wins/ties|
|Empty-mask sensitivity|all saved A-D validation steps; original selection preserved|
|Training safety/recovery|BF16 only; FP32 loss; nonfinite STOP; atomic100-update checkpoint and RNG recovery|
|Environment/config/source/checkpoints|pinned source/config,SHA receipts,pip freeze,hardware record|
|Final authored deliverables|must consolidate with earlier preprocessing/report/slides/video; not automatically completed by a code ZIP|

## Size-stratified F1 definition (not an official ISLES size metric)

Compute26-connected prediction and reference components on COMPLETE masks.
Determine all overlaps before stratification. TP/FN refer to detected/missed
reference components in a reference-size bin. FP are globally unmatched predicted
components whose own volume lies in that bin. Size-attributedF1=2TP/(2TP+FP+FN).
Because prediction/reference sizes differ, this is an explicitly operational
exploratory definition. Do NOT claim it is the official ISLES metric per bin.
Pairs are any-overlap, not one-to-one. For official-style small-infarct evidence,
also report original per-patient F1 in patients whose total reference volume is
>0 and<=1mL, with patient count and paired L-M interval. Small-n uncertainty stays
visible; an inconclusive interval is a legitimate answer to the assignment.

Fine bins are<0.1,0.1–1,>1–5,>5mL; combined small<=1mL is also reported. These
are analytical definitions, not official challenge cutoffs. Matched-union Dice
is conditional on detection and can penalize merges; missed lesions are separate.
Patient-cluster bootstrap preserves within-patient lesion dependence.

## Precision and causality

BF16 is fixed for new scientific GPU work, FP32 loss/optimizer intentional.
Historical FP16 experiments are NOT retrained here just to collect missing
metrics. The later augmented and newest noaug/nodup full runs both usedBF16.
Their full-budget difference still combines two data-policy factors. The optional
fresh factorial isolates them for L under shared code/initialization; it is
expensive and optional, not needed to claim required experiments were performed.
The simpler screening changes sampling/loss, not augmentation/duplicates.

## No hidden expansion of evidence

- Two screening seeds share one selected pretrained model. They are not two
  from-scratch replications. One-seed factorial is still one seed.
- Bootstraps resample patients, not independently trained networks.
- Test patients have already been inspected; follow-up testing is exploratory.
- Checkpoint selection remains prepared-validation-Dice, consistent with source;
  overall recipe is native-validation-Dice, first candidate wins ties.
- BF16 unsupported or numerical failures stop; no precision-switch claim.
- Empty labels are supplied annotations; code cannot verify clinical correctness.
- GPU and full raw-data validation cannot be executed in a CPU-only authoring
  workspace. Local CPU tests and actual archived-result checks are documented
  separately from REQUIRED target-GPU preflight/smoke.
- No synthetic scans, fabricated trials or missing-value substitution.

## References

- Rahman et al., EfficientMedNeXt, MICCAI2025. https://papers.miccai.org/miccai-2025/paper/4895_paper.pdf
- Author architecture: https://github.com/SLDGroup/EfficientMedNeXt
- Salehi et al., Tversky loss,2017. https://arxiv.org/abs/1706.05721
- nnU-Net foreground sampling source: https://github.com/MIC-DKFZ/nnUNet/blob/master/nnunetv2/training/dataloading/data_loader.py

Tversky supports investigating precision/recall tradeoffs, not a promised ISLES
gain. nnU-Net foreground oversampling motivates the general practice; uniform
binary-lesion component selection here is our adaptation, not claimed copied
nnU-Net behavior. Architecture license/attribution is retained in gpu_core.
