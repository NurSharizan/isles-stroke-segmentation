# ISLES TTA threshold calibration and cross-policy ensemble

No training. Both exact trained checkpoints are included in `models/`.
Use the original complete prepared dataset; no need to retrieve another best.pt.

## Ten fixed configurations

|Recipe|Probability|Thresholds|
|---|---|---|
|N_TTA|New noaug/nodup L: mean(original,restored flip)|0.40,0.45,0.50,0.55,0.60|
|CrossPolicy_TTA|Equal mean of N_TTA and augmented fine-tuned C_TTA|same five|

N is the NEW BF16 L DWI+ADC selected at original step33500. C is the original
augmented/duplicates-retained A-D study's validation-selected C_dropout, additional
step1000 from original step28000. It is not D, the HPC C model, or S3.

- N SHA256: `efb23aebc321b2c2144e1e46a97aee348d75d157244d053e053c6f286333bc5d`
- C SHA256: `0b56b704013ca8c9fb884a6d467edc8e1fa7caedcc19f0a33c08b771ca8259bf`

Strict loading verifies both hashes and checkpoint metadata. C's0.1 dropout is
DISABLED in evaluation. Neither model's weights change. These are probability
ensembles, not weight averaging. No GAN, optimizer,45k run or threshold training.

Control=N_TTA threshold0.50, the previously evaluated recipe with79.34% test Dice.
The code verifies reproduction against the archived per-case reference. The
number79.34 is a previous result, not a guaranteed new score.

## Precision and inference are fixed

Native-BF16 NVIDIA GPU required; use the same working RTX5060Ti environment.
BF16 forward, FP32 stored model parameters/blended logits, float64 CPU
sigmoid/averaging/threshold decisions. These different intentional arithmetic
roles do not mean alternating training precision. No FP16 option or nonfinite
FP32-forward retry. Nonfinite values stop visibly.

Every original/flip pass uses the same96^3 Gaussian sliding window,50% overlap,
window batch1. Both modalities flip together on reviewed prepared axis0. Undo
the flip before independently remapping each member's CONTINUOUS logit margin
to the native mask grid. Then sigmoid,average probabilities and apply STRICT
probability>threshold. Ties are background. No largest-component removal,
small-component deletion, morphological editing or threshold-dependent smoothing.

One model is resident on GPU at a time.8GiB allocator cap is the default for
the16GB card; driver/display memory is separate. CPU tests are FP32 technical
diagnostics, not substitute scientific GPU results.

## Step1: extract and activate the working environment

Extract the ZIP and open Anaconda Prompt/terminal inside its folder:

```bat
cd /d "D:\YOUR_PATH\ISLES_TTA_Threshold_CrossPolicy_BF16"
conda activate YOUR_EXISTING_WORKING_GPU_ENVIRONMENT
```

Prefer the SAME Python/PyTorch environment used in previous BF16 inference. The
recorded working setup was Python3.11,PyTorch2.8.0+cu128,MONAI1.5.1. If making a
new environment, optional installation is:

```bat
conda create -n isles_thresholds python=3.11 -y
conda activate isles_thresholds
python install_gpu.py
```

The installer preserves an installed working PyTorch>=2.5. If absent, it installs
the pinned2.8/cu128 build. It refuses unsupported BF16 hardware. Use the same
GPU type/software across all passes and stages. No Colab is required. On HPC,
run GPU stages within an allocated BF16-capable GPU job, not on the login node.

## Step2: edit TWO paths in paths.json

```json
{
  "prepared_data":"D:/ISLES/preprocessed_all",
  "output":"D:/ISLES/threshold_crosspolicy_results",
  "max_gpu_gib":8.0
}
```

Replace the example locations with actual paths. On Windows,forward slashes
avoid JSON backslash escaping. Output MUST be new and outside code/data folders.

Prepared input must contain `cases/`, `split.json`, `training_sampling_weights.json`,
`quality_summary.csv`, `summary.json`, `COMPLETE.json`. Each `.npz` must contain
`image,mask,affine,original_mask,original_mask_affine` from the original reviewed
250-case export. Both trained policies used this same cache and fixed split;
different sampling policies do not require different validation/test caches.

Do not point to raw ISLES scans, JPEG previews or only binary prediction masks.
Do not regenerate a different cache to bypass integrity checks.

## Step3: verify package and tests

```bat
python verify_package.py
python run_calibration.py --stage tests
```

The package tests include the REAL bundled checkpoints/architecture and synthetic
25-validation/50-test cache/scoring/freeze/recovery checks. They do not claim a
new real-patient score. Read TESTING.md for what actually ran during authoring.

## Step4: real96-cubed GPU preflight

```bat
python run_calibration.py --config paths.json --stage preflight
```

Both models run original and flip passes on a real96^3 crop. No training occurs.
Results go to `GPU_PREFLIGHT.json`. BF16 unsupported,OOM,wrong weights,changed
data,invalid geometry or nonfinite values STOP; there is no automatic format,
patch,batch or model change to make a failed preflight look successful.

Optional full-case technical smoke:

```bat
python run_calibration.py --config paths.json --stage smoke
```

Smoke uses one validation patient in separate `technical_smoke/`,scores all ten
settings and cannot unlock test. It does not update the real study's caches.

## Step5: validate ALL ten settings

```bat
python run_calibration.py --config paths.json --stage validate
```

This runs four component passes per patient: N original,N flipped,C original,C
flipped. GPU work is done ONCE per component/patient,not again for every threshold.
It restores flips,caches float32 margin volumes,then lossless float64 probabilities
for both recipes on prepared and native grids. Threshold comparisons reuse caches.

Keep several to tens of GB of local SSD space free; actual size depends on volume
dimensions. Probability caches preserve boundary decisions near0.50; do not
convert them to float16/float32 or reconstruct probabilities from binary masks.
No old caches are silently imported: the fresh study has explicit provenance.

Outputs to inspect:

- `evaluations/val/comparison/REPORT.html` and `REPORT.md`.
- `main_native_comparison.csv`: every required metric and efficiency measurement.
- `validation_eligibility_and_Pareto.csv`: allowed/rejected candidates and reasons.
- `VALIDATION_SELECTION.json`: protected winner,Dice-only leader,size-compliant winner.
- `threshold_tradeoffs.png`,paired comparisons,all per-case and lesion-size tables.
- Per-method binary prediction NIfTIs and matched-case small/multifocal/large overlays.
- `baseline_reproduction.json`: original N+TTA0.50 reproduction. Mean Dice drift
  >0.001 requires investigation before freezing; no silent precision change.

Native is PRIMARY; prepared is supplementary. Both are computed with the same
unmodified supplied annotations. Empty validation0151 stays included. Positive-
patient Dice and empty-reference FP volume are separate sensitivity measures.

## Exactly how the winner is chosen

The goal is improved Dice without disguising worse other metrics. We freeze a
conservative PRIMARY rule: relative to N_TTA0.50,eligible candidates must not
worsen validation lesionF1,HD95,HD95 coverage,AVD,ALD,small-component micro recall,
positive-patient Dice or empty-reference FP volume. Select highest native mean
Dice among eligible candidates. Control wins exact ties; declared method order
breaks other ties. If no safe improvement exists,control remains selected.

This can reject a Dice improvement with a tiny error increase. That is intentional,
not missing data: the rejection reasons and full Pareto front are reported.
The Dice-only validation leader is also recorded as a SECONDARY tradeoff and is
not silently substituted for the protected winner. Do not change rules after
looking at test scores just to reach80%.

A separate eligible single-model winner is frozen among the five N_TTA settings.
N has2,193,675 distinct parameters;cross-policy ensemble has4,387,350 and exceeds
the project's primary single-model2.2M budget. Ensemble improvements are therefore
supplementary,not a replacement claim about the compact architecture.

## Step6: freeze choices BEFORE test

```bat
python run_calibration.py --config paths.json --stage freeze
```

All ten settings must have complete matching25-patient validation,verified
receipts and a successful control-reproduction check. The frozen file records
threshold/recipe selections,all validation metrics,weights and artifacts.

## Step7: evaluate ALL ten fixed settings on50 test patients

```bat
python run_calibration.py --config paths.json --stage test
```

All ten prespecified settings get the same evaluator/cohort and complete metrics.
The DEPLOYMENT choice remains validation-selected even if another test row is
higher. Previously examined test patients are explicitly follow-up exploratory
testing,not a pristine external confirmation. Do not change ensemble weights or
thresholds using this test table. There is no guarantee of80% Dice.

### Included evaluation measurements

- Official-style ISLES Dice,lesion-wiseF1,absolute volume difference(mL),absolute
  lesion-count difference with26-connected any-overlap matching.
- HD95 in physical mm,coverage,and separately labelled grid-diagonal sensitivity
  score. One-empty HD95 is undefined; both-empty0. No hidden substitution.
- Per-case/per-reference-lesion tables;small-component pooled recall(<=1mL),voxel
  precision/recall,IoU,positive-patient Dice,empty-reference FP volume.
- Parameter count,FMA=2 analytical FLOPs for96^3,number of distinct models/passes.
- Mean composed standalone inference seconds/case and peak allocated/reserved
  GPU memory. Model loads,warmups,disk I/O,metrics and plots excluded and recorded
  separately. All component costs charged to each standalone recipe,even when
  passes were cached. Cross-policy networks execute sequentially,peak memory=max.
- Per-patient paired bootstrap intervals and descriptive Wilcoxon/Holm results.
  These do not measure independent training-seed uncertainty or remove selection
  bias from repeated testing.
- Same-case reference-selected small,multifocal and large overlays plus small ROI.

## Split GPU inference and CPU scoring if needed

```bat
python run_calibration.py --config paths.json --stage cache-val
python run_calibration.py --config paths.json --stage score-val
python run_calibration.py --config paths.json --stage freeze
python run_calibration.py --config paths.json --stage cache-test
python run_calibration.py --config paths.json --stage score-test
```

Only cache stages need the GPU. Score stages use CPU and existing verified caches;
they cannot open test data before freeze. Standard validate/test do both.

## Recovery,export,and inference command

Rerun the SAME command after interruption. Completed component/case receipts are
verified and reused; only unfinished work repeats. Do not delete caches or change
code/precision/output paths to bypass a failure. Run one process per output.
Check that an old HPC job has ended before removing a foreign-machine stale lock.
Same-host dead-process locks can be reclaimed automatically. Checkpoints/data are
never overwritten. Unlike the earlier training-history bug,these tables are
written atomically from complete case records with fixed field names.

```bat
python run_calibration.py --config paths.json --stage analyze
python run_calibration.py --config paths.json --stage export
```

Share `ISLES_TTA_THRESHOLD_CROSSPOLICY_RESULTS.zip`. It includes predictions,
metrics,figures,source/protocol/environment and both unchanged checkpoints.
Large reusable caches are intentionally excluded; keep them locally for recovery.

One-case reproducible inference after validation freeze:

```bat
python predict_selected.py --study "D:/ISLES/threshold_crosspolicy_results" --case "D:/ISLES/preprocessed_all/cases/sub-strokecase0001.npz" --out "D:/ISLES/one_case_prediction"
```

Add `--single-model` to use the separately frozen size-compliant N_TTA selection.
This command does not tune anything. Label values are not used to predict;
native mask shape/affine provide native-grid metadata in the existing prepared
format. The exported display probability is float32,but binary decisions use
float64 internally. This is research inference,not a clinically validated tool.

Optional unattended `--stage all` performs validation,freeze and follow-up test
sequentially,then exports. The staged commands above make review easier.
