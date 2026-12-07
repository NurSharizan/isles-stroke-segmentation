# ISLES stroke segmentation

This delivery includes a hardware acceptance kit, a portable FP32 research
workbench, and twelve recovered original experiment source archives.
It uses the exact four architecture constructors from the completed no-augmentation,
no-duplicates experiment. Original scientific packages and results are not modified.

## Current support

| Workflow | Windows | macOS M2, 8 GB |
|---|---|---|
| Synthetic forward/backward and resume check | All four models passed on CPU; L DWI+ADC passed on CUDA, 32Â³ FP32 | All four passed on the user's M2, 32Â³ FP32 |
| Desktop compatibility launcher | Native build created | User verified native app runs the L model test |
| Original CUDA/BF16 experiments | Remain in original packages | Not portable unchanged |
| Portable baseline workflow | Synthetic pipeline and real-data CUDA smoke passed | Synthetic pipeline, real-data 10-update smoke and single-case validation passed at 32Â³ FP32 |
| Packaged workbench prediction | Native executable built; UI execution pending | Native app generated a real-case NIfTI prediction with exit code 0 |
| TTA/ensembles/thresholds and training study options | Portable implementation and synthetic tests | Expanded 32-test suite passed; real-model MPS smoke at 32³ FP32 |

**Study workflows:** [augmentation, fine-tuning, sampling/loss, TTA, ensembles,
thresholds and paired comparisons](docs/STUDIES.md). Original sources and known
missing packages are listed there. This is not a claim that every historical
experiment has been reproduced on macOS.

**Start with [the workbench guide](docs/WORKBENCH.md)** for update installation,
tests, controls, commands, recovery and limitations.

See [verification evidence and limits](docs/VERIFICATION.md) for the exact tested
scope. Full 96Â³ training on an 8 GB Mac has not been verified. The current app
requires this source folder and a separately installed Python environment.

No score or scientific conclusion is produced by the compatibility test. It uses
random inputs and a synthetic binary target, a 32Â³ patch by default, FP32 and the
real network architecture. A 32Â³ pass does NOT establish that 96Â³ training fits.
MPS failures are reported, not silently replaced with CPU operations.

Validation now reports inference-window progress and an estimated remaining time.
Training is saved before validation, and Pause stops validation between windows or
metric phases. Resuming completes pending validation without repeating saved updates.
Prediction/evaluation also support cooperative stopping. See the recovery guidance
before updating code used by an unfinished older run.

## Windows installation (Python 3.11)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe device_check.py --device cuda --out local/windows_cuda.json
.\.venv\Scripts\python.exe workbench.py
```

The existing project Python environment may be used without reinstalling anything.
Do not alter a scientific environment while a long experiment is active.

## Apple Silicon macOS installation (native ARM Python 3.11)

Use a native Python installation; `platform.machine()` should print `arm64`.
Python.org Python includes Tk for the optional GUI. Close other large applications
before testing on 8 GB unified memory. Never disable PyTorch's memory safety limits.

```sh
python3.11 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install torch==2.8.0 -r requirements.txt
./.venv/bin/python -c "import platform; print(platform.machine())"
./.venv/bin/python device_check.py --device mps --out local/mac_mps_L.json
./.venv/bin/python workbench.py
```

Retain the generated JSON report even if the command fails. It records the operation
failure and runtime rather than pretending the device is supported. Hard OS kills
can prevent report writing; in that case retain the terminal output. Do not attempt
the 96Â³ test until the 32Â³ test passes and memory use has been reviewed.

To test another architecture, add `--variant M_DWI_ADC`, `L_DWI`, or
`SegResNet_DWI_ADC` and choose a different report filename. CPU diagnostics are
explicitly available with `--device cpu`; they do not validate Apple GPU support.

## Executable launcher

The compatibility launcher remains available; `workbench.py` is the new training,
prediction and evaluation interface. Both use a separately installed environment.
It runs the selected installed Python environment and requires this source folder.
This avoids bundling a CUDA runtime into a Mac application or shipping multiple
gigabytes of dependencies in the initial hardware test. A final installer decision
will follow hardware verification.

Build on the target operating system:

```sh
python -m pip install pyinstaller==6.11.1
python -m PyInstaller --noconfirm --windowed --name ISLES-Workbench workbench.py
```

Windows produces `dist/ISLES-Workbench/ISLES-Workbench.exe` (keep the whole
directory). macOS produces an `.app`. Unsigned development apps are not signed or
notarized releases. The GitHub workflow supplies builds when actually run; committed
workflow files are not evidence of successful builds or real MPS training.

## Tests and acceptance

```sh
python -m unittest discover -s tests -v
python device_check.py --device cpu --out local/cpu.json
```

The model test checks finite loss/gradients, a real AdamW parameter change, a
fixed-input next-update replay after checkpoint/optimizer reload (rtol=1e-5,
atol=1e-6; exact equality and maximum difference also recorded), and CPU-stitched
sliding-window inference. It does not yet validate stochastic sampler/RNG resume
or full data preprocessing. The additional `test_portable.py` integration test
checks stochastic sample scheduling and RNG resume through the portable training
workflow. Raw-data preprocessing is not yet integrated.

## Data and publication

Download the [complete v0.2.0 submission bundle](https://github.com/NurSharizan/isles-stroke-segmentation/releases/download/v0.2.0/ISLES_Complete_Submission_Bundle.zip) or choose an individual asset below.

- [Trained EfficientMedNeXt-L checkpoint (DWI + ADC)](https://github.com/NurSharizan/isles-stroke-segmentation/releases/download/v0.2.0/L_DWI_ADC_trained_best.pt)
- [Complete source code](https://github.com/NurSharizan/isles-stroke-segmentation/releases/download/v0.2.0/ISLES_Complete_Source_Code.zip)
- [50-case test results and inference times](https://github.com/NurSharizan/isles-stroke-segmentation/releases/download/v0.2.0/ISLES_Test50_Results_and_Inference_Times.zip)
- [Efficiency profiles](https://github.com/NurSharizan/isles-stroke-segmentation/releases/download/v0.2.0/ISLES_Complete_Efficiency_Profiles.zip)

GitHub lists a SHA-256 checksum for each file on the [v0.2.0 release page](https://github.com/NurSharizan/isles-stroke-segmentation/releases/tag/v0.2.0). Obtain patient MRI data separately under the dataset terms. Repeated test-set evaluations are exploratory follow-up analyses.

## Sources and licences

Project code is MIT; vendored code retains its own licences. See LICENSE,
THIRD_PARTY_NOTICES.md and reference_core/third_party/. Architecture hashes are
verified by the original constructor before use.

- PyTorch MPS: https://docs.pytorch.org/docs/stable/notes/mps.html
- Native PyInstaller builds: https://pyinstaller.org/en/stable/

