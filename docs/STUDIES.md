# Study workflows on Windows and macOS

The portable entry point is `portable.py`, also available through `workbench.py`.
Install using the platform instructions in the main README. Use the same Python
environment for the commands below. In PowerShell use `.\.venv\Scripts\python.exe`;
in macOS Terminal use `./.venv/bin/python` instead of `python`.

These are **new FP32 experiments**, with a default 32-cubed patch. They are not
numerical reproductions of the archived 96-cubed CUDA/BF16 experiments. Keep their
outputs and reported scores separate. Start with a 1–10 update smoke run. An 8 GB
Mac may run inference slowly; TTA doubles passes and ensembles multiply them.
Models run sequentially, with CPU stitching. There is no silent device fallback.

## Training studies

Generate editable JSON presets into a new folder outside the source tree:

```sh
python study.py presets --kind finetune --checkpoint /path/best.pt --out /path/finetune_configs
python study.py presets --kind sampling --checkpoint /path/best.pt --out /path/sampling_configs
python study.py presets --kind factorial --out /path/factorial_configs
python study.py presets --kind pilots --out /path/pilot_configs
python study.py presets --kind augmentation --out /path/augmentation_configs
```

On Windows replace `/path/...` with quoted Windows paths. The preset generator
does not start training. Every condition requires its own new output directory.

| Preset | Conditions |
|---|---|
| finetune | A: LR .001, WD .08; B: LR .0001, WD .08; C: B plus bottleneck dropout .1; D: LR .0001, WD .01 |
| sampling | S0 control; S1 component-balanced lesion centres; S2 Tversky+CE; S3 both. LR .00001, WD .08, no augmentation/duplicates |
| factorial | C01 keep duplicates/no augmentation; C02 keep/augmentation; C03 exclude/no augmentation; C04 exclude/augmentation |
| pilots | Eight augmentation/duplicate/empty-training-mask combinations from the original pilot design; use seeds 2026 and 2027 in separate outputs |
| augmentation | A0 original; A1 milder spatial ranges; A2 stronger intensity/noise ranges, all with duplicates excluded |

Pilot empty-mask exclusion removes only the two known training cases, never a
validation/test case. Their original arrays and masks remain unchanged.
Augmentation profiles are imported directly from the recovered package; only
the explicitly chosen portable patch size changes. Preview/review augmented
training samples before a long study, using the archived preview tools if needed.

The sampling presets use Tversky alpha=.4 (false positives), beta=.6 (false
negatives), the same deep-supervision weights, and fixed patient/mode draws.
Components use 26-connectivity and uniform component choice before voxel choice.
The selected component is retained during sampling retries.

```sh
python portable.py train --data /path/preprocessed_all --out /path/new_smoke --device mps --patch 32 --steps 2 --smoke --study-config /path/sampling_configs/S3_combination.json
```

Use `--device cuda` on Windows NVIDIA or `--device cpu` explicitly. In the GUI,
choose Train and select the JSON in **Study / recipe JSON (optional)**. Without a
JSON, the existing no-augmentation/no-duplicates baseline remains the default.

Fine-tuning loads model weights only, creates a fresh AdamW, evaluates step zero,
and selects best prepared validation Dice including that starting checkpoint.
The requested steps count **new updates**. The portable sampler starts at zero
unless `sampler_start_counter` is explicitly set in the JSON. Archived runs used
their own recorded starting counters; do not claim an exact continuation.
Dropout p=.1 is supported for L_DWI_ADC only and has no parameters at inference.

Remove `--smoke` for a planned study. Set steps, seed and validation interval before
starting. Run each declared seed/condition explicitly; no script silently launches
the historical 45,000-update budgets. Resume uses the same JSON, source, input
checkpoint, device, output and settings plus `--resume`. Pending validation is
restarted before further updates. A source upgrade cannot resume an old run.

## TTA, ensembles and thresholds

```sh
python study.py presets --kind tta --out /path/tta_configs
python study.py presets --kind threshold --out /path/threshold_configs
```

TTA averages original and restored left-right-flipped foreground probabilities.
The recipe validates the prepared grid orientation before flipping. Thresholds
are .40, .45, .50, .55 and .60, with strict greater-than decisions (ties background).
Each member's continuous logit margin is mapped to native space **before** sigmoid
and averaging. Prepared and native masks are calculated independently.

A custom ensemble recipe is a JSON file such as:

```json
{
  "members": [
    {"checkpoint": "models/L.pt", "variant": "L_DWI_ADC", "flip": false, "weight": 1},
    {"checkpoint": "models/L.pt", "variant": "L_DWI_ADC", "flip": true, "weight": 1},
    {"checkpoint": "models/SegResNet.pt", "variant": "SegResNet_DWI_ADC", "flip": false, "weight": 1},
    {"checkpoint": "models/SegResNet.pt", "variant": "SegResNet_DWI_ADC", "flip": true, "weight": 1}
  ],
  "threshold": 0.5
}
```

Checkpoint paths in JSON are relative to the JSON file, or absolute. An omitted
checkpoint uses the command/GUI Checkpoint field. Weights are normalized to sum
to one. Use explicit variants for historical checkpoints without a variant field;
incompatible tensor keys are rejected. Both policies in a cross-policy ensemble
are ordinary explicit checkpoint members; nothing is inferred from filenames.

```sh
python portable.py predict --checkpoint /path/best.pt --input /path/case.npz --out /path/new_prediction --device mps --patch 32 --recipe /path/tta_configs/tta.json
python portable.py evaluate --data /path/preprocessed_all --checkpoint /path/best.pt --out /path/val_tta --device mps --patch 32 --recipe /path/tta_configs/tta.json --split val
```

In the GUI select Predict/Evaluate and the recipe JSON. Progress is shown per
member/window; Stop inference safely works between windows. Restart interrupted
inference in a new output folder. Training validation uses the unaugmented model;
TTA evaluation is a separately recorded inference study.

## Comparison, selection and test protection

Compare completed portable evaluations, listing the baseline first:

```sh
python study.py compare --evaluations /path/val_baseline /path/val_tta --out /path/comparison
```

This verifies artifact hashes, exact case membership, dataset fingerprint, metric
source and runtime/configuration consistency. It reports native Dice, lesion F1,
HD95 coverage, AVD, ALD, positive-case Dice, empty-reference false-positive volume,
and **both** small-component micro recall and mean defined patient recall. Micro
recall is total detected small components / total small components, not a mean of
patient ratios. Small means <=1 ml. Paired statistics match cases by ID, retain
undefined-pair counts, use 10,000 bootstrap draws and Holm correction.

The comparison is descriptive: it does not automatically choose a deployment
method. Predeclare the selection rule, review validation, then freeze the chosen
checkpoint and recipe. The original threshold study's stricter multi-metric
eligibility rule remains in the archive; it is not silently replaced by Dice-only
selection. Existing historical result CSVs cannot be fed into this comparator
without compatible receipts. Re-evaluate under one metric implementation instead
of merging inconsistent tables.

```sh
python portable.py freeze --data /path/preprocessed_all --checkpoint /path/best.pt --out /path/freeze --device mps --patch 32 --recipe /path/chosen.json
python portable.py evaluate --data /path/preprocessed_all --checkpoint /path/best.pt --out /path/test_chosen --device mps --patch 32 --recipe /path/chosen.json --split test --freeze /path/freeze/frozen_test_protocol.json
```

Freeze hashes every recipe checkpoint, threshold, weight and flip setting, together
with data metadata and source/runtime identity. It does not open test arrays. Any
change invalidates the frozen test configuration. Prior test exposure must still
be disclosed; freezing now does not make previously inspected tests pristine.

## Original sources and preprocessing

`studies/original/CATALOG.json` lists twelve recovered source packages, each included
file's SHA-256, omitted files, and any differences from its delivered manifest.
These are source archives, not repackaged complete experiment bundles. CUDA-only
assumptions remain intact. Original verification scripts may require omitted
weights, reports and original manifests. Follow the original private package for
exact historical reproduction; use the portable entry points above on macOS.
Never edit archived code to make a new run appear to reproduce an old result.

The CPU raw-data audit/export sources are preserved under
`studies/original/c04_augmentation/raw_audit.py` and `prepare_data.py`. Their CLI
can be run using the installed Python on either OS. They require the full original
250-case layout and fixed reference split, and have not been end-to-end tested on
raw data in this consolidation. Existing verified prepared data is preferred.

The original `Project1_Controlled_Pilots` and `Project1_Augmentation_GPU` sources
were recovered from the supplied ZIPs. Their full original analysis code is
retained. Portable presets expose the same condition factors, but do not silently
launch all 16 runs or reproduce the original screening/checkpoint-averaging rule.
The portable comparison reports the explicitly supplied completed evaluations.
Older separate evaluation/keep-duplicates/TTA package revisions are not claimed
to be archived unless they appear in CATALOG.json.

## Verification boundaries

The v0.1.0 Mac baseline and its native safe-stop button were manually verified on
M2/8 GB. New study options require a fresh Mac synthetic test before claiming MPS
verification: `ISLES_TEST_DEVICE=mps ./.venv/bin/python -m unittest discover -s tests -v`.
This uses artificial data and short updates; no long research reruns are needed.
CPU CI on macOS is not proof that every MPS operation or a full 96-cubed run fits.
The updated GUI must be rebuilt on each OS after installing these sources.
