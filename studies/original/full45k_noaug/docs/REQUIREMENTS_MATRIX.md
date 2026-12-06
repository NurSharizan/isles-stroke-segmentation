# Assignment requirement to code/output map

**This version is the requested no-augmentation / exclude-both experiment. It intentionally differs from the assignment's augmentation and 175 active-training requirements.** All other rows below describe implemented tooling, whose real outputs must still be generated.

Source: the user's ECCE735_Course_Projects_Fall-2026(6).docx, Project 1 and general course guidelines. These rows map implemented functionality, not invented completed experiments. Run SUBMISSION_AUDIT after actual training and held-out testing.

| Requirement | Implementation/configuration | Actual output/evidence |
|---|---|---|
| Reproduce/adapt EfficientMedNeXt | models.py; unchanged author sources under third_party/efficientmednext | Constructor, source commit/checksums and parameter assertions |
| Acute/subacute ischemic stroke, binary lesion labels | raw_audit.py, prepare_data.py, objective.py | Original supplied 0/1 masks; two-class output; no clinical relabelling |
| DWI+ADC; exclude FLAIR | models.py, data_checks.py, configs | Two channels; DWI-only ablation slices channel 0 |
| 250 labelled records, all required modalities | prepare_data.py audit; data_checks.py | Complete-triplet audit or original prepared export, case hashes |
| Fixed 175/25/50 patient split | reference_split.json; data_checks.py; PatchSampler | Original fixed 175/25/50 preserved; effective train excludes0090/0169 ->173/25/50. DEVIATION from175 active training; no patch leakage |
| Requested exclusion of both duplicate records | training_policy.py; effective_split.json | Both0090/0169 rejected by sampler/load;173 active records; all active weights1; originals preserved |
| Retain empty annotations with explicit policy | prepare_data.py, configs/common.json | 0150/0170 training; 0151 validation; supplied labels preserved |
| 1 mm isotropic DWI space | raw_audit.dwi_target/preprocess | Shared DWI-directed grid; prepared affine; original mask/affine |
| Normalize each modality over nonzero foreground | raw_audit.zscore | Per-case/channel stats; background stays zero |
| Linear image / nearest-neighbour label interpolation | raw_audit.preprocess, augment.resample_patch | Finite float images, binary labels; geometry/label tests |
| Lesion-aware 96x96x96 patches | augment.py, augmentation_config.json | Sample log: patient, crop mode, lesion count, draw index, transform and fallback |
| Assignment augmentation requirement | training_policy.py; augmentation_config.json | DEVIATION: every transform OFF, probabilities0, identity ranges; sampler hard-disabled; identity-only logs audited. Random lesion-aware crop selection retained |
| L width32, DMRFB block counts, full decoder, residuals and deep supervision | models.py, configs/L_DWI_ADC.json | Exact constructor and 2,193,675-parameter assertion |
| Two-channel input/two-class voxel-wise output | models.py and objective.py | Checked output shapes and mask contracts |
| Dice+cross-entropy | objective.py, configs/common.json | Explicit foreground Dice smoothing/reduction and head weights; loss logs |
| AdamW lr1e-3, weight decay0.08 | train.py, configs/common.json | Full optimizer defaults and constant schedule in resolved run config |
| 45,000 steps | train.py | 45,000 SUCCESSFUL optimizer updates; skipped AMP attempts separately recorded |
| Mixed precision | runtime.py, preflight.py, train.py | Auto BF16 when supported / explicit FP16; common documented same-input FP32 retry for nonfinite AMP forward/loss; count all retries and skipped/replayed gradient-overflow attempts |
| Effective batch2; gradient accumulation allowed | train.py | Two one-patch microbatches per successful update |
| Best validation-Dice checkpoint | train.py validation every500 | best.pt, best_selection.json, full validation history; first tie retained |
| Single 16–24GB NVIDIA target | GPU preflight and sequential launcher | Actual GPU support/memory checked before long jobs; hardware recorded |
| Standard 3D SegResNet baseline, identical common protocol | models.py and shared resolved config | Same173-case data, crop/no-augmentation strategy, optimizer/update budget, precision and validation schedule |
| L vs M decoder ablation | m_adapter.py, models.py | M removes crrb0/up_0/dec_block_0/out_0; native half-res primary upsampled before blending |
| DWI-only vs DWI+ADC primary-model ablation | L_DWI configuration, InferenceAdapter | One-channel input assertion/test; ADC display-only in DWI-only overlays |
| Official ISLES Dice, lesion F1, AVD, ALD | metrics.py, vendored official evaluation reference/tests | Per-case/prepared/native CSVs, summaries, 26-connected any-overlap rules, physical mL |
| HD95 | metrics.hausdorff95, engine.evaluate | Physical mm; both-empty0; one-empty undefined/status/coverage; separate penalized sensitivity field |
| Parameter count | model assertions, profile_models.py | Per-model profile, resolved run config and comparison table |
| FLOPs for96-cubed patch | profile_models.py, arithmetic_profile.py | Conv MAC/FLOP count; complete declared analytic arithmetic model; fvcore supported-op estimate with unsupported list |
| Peak GPU memory | train.py and fresh evaluate_one.py processes | Separate training peaks and synchronized per-case inference allocated/reserved peaks |
| Mean inference time per case | engine.infer_margin | Warmup excluded, synchronized timing, per-case seconds and case mean; scope documented |
| Per-case results | engine.py, compare_models.py | Every val/test patient on both grids, component tables, model pair differences |
| Small/multifocal/large qualitative overlays | engine.save_overlay, cohorts.py | Every case overlay plus same reference-selected three-category gallery and prediction NIfTIs |
| Small-infarct decoder lesion-F1 conclusion | cohorts.py | Native-total-volume<=1mL case cohort F1; L-minus-M paired analysis; distinct component-small recall |
| Held-out50 final results, frozen choices | evaluate_models.freeze/evaluate_all | FROZEN_TEST_PROTOCOL.json, 50 fixed IDs, no test inference during training, no fitted test threshold/TTA |
| Reproducible primary model below2.2M | exact architecture assertion, all provenance files | L 2.194M incl saved heads; larger SegResNet allowed as comparator |
| Report | make_report.py | Actual-results report.tex + IEEEtran class + compiled 8-page PDF; authors must be filled |
| Complete source/environment/scripts/split/configs | source snapshot, environment.yml, requirements.txt | Exact source and per-run pip freeze; raw preprocessing, training, evaluation, inference |
| Trained checkpoint | train.py | Four validation-selected best.pt files; atomic resumable last.pt retained locally |
| Quantitative results/efficiency profile | compare_models.py, cohorts.py, learning_curves.py, profiles | All required tables and declared metric/counting conventions, actual GPU measurements |
| Reproducible inference command | infer.py and START_HERE.md | Label-free prepared-case prediction from a checkpoint; no mask needed for inference |
| GitHub-format software package | README, .gitignore, pyproject, source tree, tests, licences | Versionable source with third-party provenance, no MRI data in repository |
| Final presentation | make_presentation.py | Actual-results PPTX with speaker notes |
| Demonstration video | make_demo.py | MP4 from actual metrics/overlays; live recording can be added if specifically requested |
| No missing required outputs at submission | audit_submission.py, package_submission.py | Strict pass/fail for actual full runs,50 cases,all metrics,profiles,predictions,figures,8-page PDF,slides/video; final ZIP generated only on pass |

## Important interpretation limits

No lower Dice/F1 score is hidden as a missing measurement. Undefined HD95 is retained explicitly with coverage and failure counts. FLOP conventions are named: analytic counts are not exact GPU instructions, and a partial fvcore number is never passed off as a complete operator total. Technical integrity checks do not prove clinical annotation correctness. A single full seed cannot establish architecture significance. The primary final grid is declared as native before test, with prepared-grid results preserved in full.

## Experimental interpretation

This experiment changes augmentation and duplicate inclusion together. It cannot isolate either effect in comparison with the previous augmented keep-duplicate runs. The earlier studies remain separate. The strict audit establishes completeness for this declared experiment; it explicitly reports `exact_original_assignment_protocol: false`. Include the assignment-compliant baseline separately if exact original-protocol results are required.

| Added numerical recovery | numerics.py, train.py, preflight.py | Initial checkpoint, emergency pre-update recovery, 128-update SegResNet preflight, no dropped cases, recorded FP32 fallback counts |
| Patient evaluation recovery | engine.evaluate | Model/input-bound per-patient receipts; native/prepared predictions and overlays verified before reuse |
