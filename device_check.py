"""Hardware acceptance test, not a scientific training experiment.

Run in a fresh process: reference modules intentionally keep their original names.
No datasets or patient checkpoints are required or read.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parent
VARIANTS = ['L_DWI_ADC', 'M_DWI_ADC', 'L_DWI', 'SegResNet_DWI_ADC']


def choose_device(requested, torch):
    available = {'cpu': True, 'cuda': torch.cuda.is_available(),
                 'mps': torch.backends.mps.is_available()}
    if requested == 'auto':
        return next(x for x in ['cuda', 'mps', 'cpu'] if available[x])
    if not available[requested]:
        raise RuntimeError(f'{requested} is unavailable. No silent device fallback was used.')
    return requested


def sync(torch, device):
    if device == 'cuda':
        torch.cuda.synchronize()
    elif device == 'mps':
        torch.mps.synchronize()


def fingerprint(model):
    h = hashlib.sha256()
    for key, tensor in model.state_dict().items():
        h.update(key.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def run(args, report):
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1':
        raise RuntimeError('Unset PYTORCH_ENABLE_MPS_FALLBACK: this test must expose unsupported MPS operations.')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = choose_device(args.device, torch)
    report.update(torch=str(torch.__version__), device=device, precision='fp32',
                  patch=args.patch, variant=args.variant, synthetic=True,
                  original_experiment_reproduction=False,
                  note='Reduced-patch success does not prove 96-cubed training fits.')
    if device == 'cuda':
        report['gpu'] = torch.cuda.get_device_name(0)
    sys.path.insert(0, str(ROOT / 'reference_core'))
    from models import build_base, channels, InferenceAdapter
    from objective import loss_fn
    from common import read_json
    config = read_json(ROOT / 'reference_core/configs/common.json')
    torch.manual_seed(2026)
    model = build_base(args.variant, checkpointing=True).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=.08)
    shape = (1, channels(args.variant), args.patch, args.patch, args.patch)
    x = torch.randn(shape, device=device)
    target = torch.zeros((1, args.patch, args.patch, args.patch), dtype=torch.long, device=device)
    target[:, args.patch//4:args.patch//2, args.patch//4:args.patch//2, args.patch//4:args.patch//2] = 1

    def update():
        optimizer.zero_grad(set_to_none=True)
        total = 0.
        for _ in range(2):
            outputs = model(x)
            loss = loss_fn(outputs, target, args.variant, config) / 2
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss')
            loss.backward()
            total += float(loss.detach().cpu())
        if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
            raise RuntimeError('Nonfinite gradient')
        optimizer.step()
        sync(torch, device)
        return total

    started = time.perf_counter()
    before = fingerprint(model)
    report['first_loss'] = update()
    assert fingerprint(model) != before, 'Optimizer did not change weights'
    print('PASS: real architecture forward/backward and AdamW update', flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint = Path(tmp) / 'resume.pt'
        torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict()}, checkpoint)
        loss_expected = update()
        expected = fingerprint(model)
        expected_state = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}
        payload = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(payload['model'], strict=True)
        optimizer.load_state_dict(payload['optimizer'])
        del payload
        loss_resumed = update()
        # No stochastic layers or new random samples in this fixed-input test.
        exact = fingerprint(model) == expected
        current = {k: v.detach().cpu() for k,v in model.state_dict().items()}
        max_error = max(float((current[k]-v).abs().max()) for k,v in expected_state.items())
        close = all(torch.allclose(current[k],v,rtol=1e-5,atol=1e-6) for k,v in expected_state.items())
        report['fixed_input_resume'] = {'exact_weights': exact, 'expected_loss': loss_expected,
                                       'resumed_loss': loss_resumed, 'within_tolerance': close,
                                       'max_absolute_weight_difference':max_error,'rtol':1e-5,'atol':1e-6}
        if not close:
            raise RuntimeError('Fixed-input resume exceeded declared numerical tolerance.')
    print('PASS: checkpoint and optimizer replay within declared tolerance', flush=True)
    # Full-volume stitching stays on CPU, matching the original memory strategy.
    del optimizer
    from monai.inferers import sliding_window_inference
    adapter = InferenceAdapter(model, args.variant).eval()
    with torch.no_grad():
        result = sliding_window_inference(x.cpu(), (args.patch,) * 3, 1,
            lambda window: adapter(window)[0], overlap=.5, mode='gaussian',
            sw_device=device, device='cpu')
    assert tuple(result.shape) == (1, 2, args.patch, args.patch, args.patch)
    assert torch.isfinite(result).all()
    report['sliding_window_inference'] = 'PASS'
    report['parameters'] = sum(p.numel() for p in model.parameters())
    report['elapsed_seconds'] = time.perf_counter() - started
    print('PASS: CPU-stitched sliding-window inference', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    p.add_argument('--variant', choices=VARIANTS, default='L_DWI_ADC')
    p.add_argument('--patch', type=int, choices=[32, 48, 64, 96], default=32)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error('Choose a new report filename; existing reports are preserved.')
    report = {'python': platform.python_version(), 'os': platform.system(),
              'machine': platform.machine(), 'status': 'FAIL'}
    exit_code = 0
    try:
        run(args, report)
        report['status'] = 'PASS'
    except Exception as error:
        report['error'] = f'{type(error).__name__}: {error}'
        report['traceback'] = traceback.format_exc()
        print(report['traceback'], file=sys.stderr)
        exit_code = 1
    finally:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        print('Report:', args.out.resolve(), flush=True)
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
