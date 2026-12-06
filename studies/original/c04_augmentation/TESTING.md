# Tests performed before delivery

30 automated tests passed. The complete transcript is under verification/.
Checks include:

- Exact recorded control checkpoint hash, real strict author-model loading,
  actual CPU32-cubed forward with finite two-class full-resolution output.
- Scientific settings equality against the recorded noaug control, apart from
  the explicit augmentation intervention and declared stopping/logging guards.
- Exact original augmentation ranges;173 active records,0090/0169 excluded;
  empty training0150/0170 and validation0151 remain in their original partitions.
- Augmentation replay,shared modality/label geometry,nearest-neighbour binary
  labels,empty-target preservation,intensity/noise leaving labels unchanged.
- Official-reference parity for Dice,lesionF1,volume/count errors;physical HD95,
  one-empty undefined handling,26-connectivity,merged-lesion matching.
- Actual whole-volume sliding-window path on a synthetic CPU case, native-grid
  mapping, prediction NIfTI affines/units,overlays and verified patient recovery.
- Actual trainer/AdamW/gradient-accumulation interruption/resume on a labelled
  toy five-head CPU model. Resumed weights equal uninterrupted weights exactly.
- Fixed validation-history schema and rejection of shifted CSV fields.
- Strict nonfinite-value stopping with no FP32-forward retry.
- Synthetic25/50 table/report workflow,paired statistics,small/multifocal/large
  cohorts,empty-reference sensitivity,control reproduction and deliberate-drift
  stopping,validation tie selection,freeze tamper checks and test-data gate.
- Windows/Linux locks and nonblocking read-only process-liveness handling.

The real architecture was separately profiled:2,193,675 parameters and
113.523480624 analytical GFLOPs (FMA=2) for one1x2x96x96x96 pass, with no
unsupported operations in that declared analytical convention. fvcore's partial
FMA=1 profile is retained separately rather than presented as the same measure.

Authoring environment: CPU PyTorch2.5.1+cpu/Python3.12. No CUDA GPU or full prepared
MRI dataset was available for a new training run here. CPU tests are technical
FP32 diagnostics, not a substitution for scientific BF16 GPU execution. No new
patient accuracy,45k completion,training time or GPU-memory measurement is claimed.

Before real training, the included mandatory check stage runs real96-cubed
BF16 forward/backward/AdamW on the target GPU and actual training patches.
Validation/test only count as results after they run and the strict audit passes.
The report is a supplemental experiment report; integrate it with the full project
report,team names and existing four-model results before submission.
