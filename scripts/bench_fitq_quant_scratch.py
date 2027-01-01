#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure FITQ quantization-time scratch before/after the bounded change.

The stage cases alternate the legacy full-plane implementations and the
production bounded helpers in one process through ``scripts/bench_ab.py``.
The optional full-solver case alternates two checkouts (the same commit with
the change reverted) in separate worker processes so the real ``FITQ`` entry
point is measured without monkeypatching the lifecycle.

Examples:
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_fitq_quant_scratch.py --device cuda:0 --rows 2048 --cols 2048
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_fitq_quant_scratch.py --device cuda:0 \
        --baseline-root /root/gptqmodel-agents/r23/fitq_quant_base \
        --full-sizes 1024,2048,4096 --cases full
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import weakref
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode


WORKER = "--worker-full" in sys.argv
ROOT = Path.cwd() if WORKER else Path(__file__).resolve().parents[1]
if not WORKER and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if not WORKER:
    try:
        from scripts.bench_ab import ab, format_result
    except ImportError:  # pragma: no cover - direct script execution
        sys.path.insert(0, str(ROOT))
        from scripts.bench_ab import ab, format_result

from gptqmodel import FITQConfig
from gptqmodel.quantization import fitq as fitq_quant
from gptqmodel.quantization import fitq_codec as codec


MIB = 1 << 20


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live bytes of storages allocated after the ignored inputs."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self.peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        dead = [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]
        for ptr in dead:
            del self._refs[ptr]

    def _live(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def _track(self, result):
        if isinstance(result, torch.Tensor):
            items = [result]
        elif isinstance(result, (tuple, list)):
            items = [item for item in result if isinstance(item, torch.Tensor)]
        else:
            items = []
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._refs or ptr in self._ignore:
                continue
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, self._live())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _legacy_rotate(x, signs, block):
    if block == 1:
        return x
    if x.is_contiguous():
        work = x * signs
    else:
        work = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        torch.mul(x, signs, out=work)
    return codec._hadamard_blocks_owned(work, block)


def _legacy_unrotate(y, signs, block):
    if block == 1:
        return y
    work = y.clone() if y.is_contiguous() else y.contiguous()
    work = codec._hadamard_blocks_owned(work, block)
    work.mul_(signs)
    return work


def _legacy_to_rotated(weight, sign_in, rot_in, sign_out, rot_out):
    w = _legacy_rotate(weight, sign_in, rot_in)
    return _legacy_rotate(w.t(), sign_out, rot_out).t()


def _legacy_from_rotated(rotated, sign_in, rot_in, sign_out, rot_out):
    w = _legacy_unrotate(rotated.t(), sign_out, rot_out).t()
    return _legacy_unrotate(w, sign_in, rot_in)


def _legacy_rotate_hessian(hessian, signs, block):
    right = _legacy_rotate(hessian, signs, block)
    return _legacy_rotate(right.T, signs, block).T.contiguous()


def _legacy_row_rms(matrix):
    return matrix.square().mean(dim=1).sqrt()


def _legacy_hessian_error_delta(actual, expected, hessian, reference):
    return fitq_quant.hessian_error(actual - expected, hessian, reference)


def _legacy_weight_relative_error(quantized, weight):
    weight64 = weight.to(torch.float64)
    delta = quantized.to(torch.float64) - weight64
    return float(delta.square().sum() / weight64.square().sum().clamp_min(1e-300))


def _legacy_refit_row_scales(weight_rot, decoded, s_row, hessian_rot):
    h = hessian_rot.to(torch.float64)
    scales = s_row.to(torch.float64)
    rows, columns = weight_rot.shape
    chunk_rows = max(1, (1 << 20) // max(1, columns))
    refit = torch.empty(rows, dtype=torch.float64, device=weight_rot.device)
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        base = scales[start:end]
        codes = decoded[start:end].to(torch.float64) / base.unsqueeze(1)
        ch = codes @ h
        num = (weight_rot[start:end].to(torch.float64) * ch).sum(1)
        den = (codes * ch).sum(1)
        row_refit = torch.where(den > 0, num / den.clamp_min(1e-300), base)
        refit[start:end] = torch.where(row_refit > 0, row_refit, base)
    return refit.clamp_min(fitq_quant._FP16_MIN_POSITIVE).to(torch.float16)


def _legacy_proxy_score(
    weight_rot, factor, s_row, code, unit, keep, hessian_diagonal, isa=None
):
    probe_keep = max(1, min(int(keep), fitq_quant._SCALE_PROXY_KEEP))
    _, decoded = fitq_quant.fitq_ldlq(
        weight_rot,
        factor,
        s_row,
        code,
        unit,
        probe_keep,
        compensate=factor is not None,
        isa=isa,
    )
    delta = decoded - weight_rot
    total = 0.0
    for block in delta.split(max(1, (1 << 20) // delta.shape[1])):
        total += float((block.square() * hessian_diagonal).sum())
    return total


class _FakeLdlq:
    """Replace only the encoder call so proxy scoring is measured directly."""

    def __init__(self, decoded):
        self.decoded = decoded
        self.original = None

    def __enter__(self):
        self.original = fitq_quant.fitq_ldlq
        fitq_quant.fitq_ldlq = lambda *args, **kwargs: (None, self.decoded)
        return self

    def __exit__(self, *exc):
        fitq_quant.fitq_ldlq = self.original


def _peak_bytes(device: torch.device, inputs, fn) -> int:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
        result = fn()
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) - baseline
        del result
        return peak
    probe = _LiveBytesProbe(ignore=inputs)
    with probe:
        fn()
    return probe.peak


def _sync(device: torch.device):
    if device.type == "cuda":
        return lambda: torch.cuda.synchronize(device)
    return lambda: None


def _report_case(name, device, inputs, baseline_fn, candidate_fn, *, rounds, iters, warmup):
    base_peak = _peak_bytes(device, inputs, baseline_fn)
    cand_peak = _peak_bytes(device, inputs, candidate_fn)
    result = ab(
        baseline_fn,
        candidate_fn,
        rounds=rounds,
        iters=iters,
        warmup=warmup,
        warm_gpu_seconds=0.2 if device.type == "cuda" else 0.0,
        warm_gpu_device=device if device.type == "cuda" else None,
        sync=_sync(device),
    )
    print(
        f"{name:18s} peak {base_peak / MIB:8.2f} -> {cand_peak / MIB:8.2f} MiB  "
        f"{format_result('', result).lstrip(': ')}"
    )


def _stage_cases(args):
    device = torch.device(args.device)
    generator = torch.Generator().manual_seed(0)
    rows, columns = args.rows, args.cols
    selected = set(args.cases.split(",")) if args.cases else {
        "rotate_forward", "rotate_inverse", "hessian_rotate", "row_rms",
        "hessian_error", "weight_error", "refit", "proxy",
    }

    if selected & {"rotate_forward", "rotate_inverse"}:
        weight = torch.randn(rows, columns, generator=generator).to(device)
        sign_in = codec.random_signs(columns, 11, device=device)
        sign_out = codec.random_signs(rows, 17, device=device)
        rot_in = codec.largest_pow2_divisor(columns, 4096)
        rot_out = codec.largest_pow2_divisor(rows, 128)
        if "rotate_forward" in selected:
            _report_case(
                "to_rotated",
                device,
                (weight, sign_in, sign_out),
                lambda: _legacy_to_rotated(weight, sign_in, rot_in, sign_out, rot_out),
                lambda: codec.to_rotated_basis(weight, sign_in, rot_in, sign_out, rot_out),
                rounds=args.rounds, iters=args.iters, warmup=args.warmup,
            )
        rotated = codec.to_rotated_basis(weight, sign_in, rot_in, sign_out, rot_out)
        if "rotate_inverse" in selected:
            _report_case(
                "from_rotated",
                device,
                (rotated, sign_in, sign_out),
                lambda: _legacy_from_rotated(rotated, sign_in, rot_in, sign_out, rot_out),
                lambda: codec.from_rotated_basis(rotated, sign_in, rot_in, sign_out, rot_out),
                rounds=args.rounds, iters=args.iters, warmup=args.warmup,
            )
        del rotated, weight, sign_in, sign_out

    if "hessian_rotate" in selected:
        hessian = torch.randn(rows, rows, generator=generator, dtype=torch.float64).to(device)
        signs = codec.random_signs(rows, 23, device=device).to(torch.float64)
        _report_case(
            "hessian_rotate",
            device,
            (hessian, signs),
            lambda: _legacy_rotate_hessian(hessian, signs, rows),
            lambda: fitq_quant._rotate_input_hessian(hessian, signs, rows),
            rounds=args.rounds, iters=args.iters, warmup=args.warmup,
        )
        del hessian, signs

    if "row_rms" in selected:
        weight = torch.randn(rows, columns, generator=generator).to(device)
        _report_case(
            "row_rms",
            device,
            (weight,),
            lambda: _legacy_row_rms(weight),
            lambda: fitq_quant._row_rms(weight),
            rounds=args.rounds, iters=args.iters, warmup=args.warmup,
        )
        del weight

    if selected & {"hessian_error", "proxy"}:
        actual = torch.randn(rows, columns, generator=generator).to(device)
        expected = torch.randn(rows, columns, generator=generator).to(device)
        a = torch.randn(columns, columns, generator=generator, dtype=torch.float64).to(device)
        metric = a @ a.t() / columns + torch.eye(columns, dtype=torch.float64, device=device)
        if "hessian_error" in selected:
            _report_case(
                "hessian_error",
                device,
                (actual, expected, metric),
                lambda: _legacy_hessian_error_delta(actual, expected, metric, expected),
                lambda: fitq_quant.hessian_error_delta(actual, expected, metric, expected),
                rounds=args.rounds, iters=args.iters, warmup=args.warmup,
            )
        if "proxy" in selected:
            decoded = actual * 0.5
            s_row = torch.full((rows,), 0.5, dtype=torch.float16, device=device)
            diagonal = metric.diagonal().to(torch.float32)
            code = codec.get_code("t4")
            with _FakeLdlq(decoded):
                _report_case(
                    "proxy_score",
                    device,
                    (actual, decoded, diagonal),
                    lambda: _legacy_proxy_score(
                        actual, None, s_row, code, code.default_unit, 4, diagonal, None
                    ),
                    lambda: fitq_quant._proxy_scale_error(
                        actual, None, s_row, code, code.default_unit, 4, diagonal, None
                    ),
                    rounds=args.rounds, iters=args.iters, warmup=args.warmup,
                )
        del actual, expected, a, metric

    if "weight_error" in selected:
        quantized = torch.randn(rows, columns, generator=generator).to(torch.float16).to(device)
        weight = torch.randn(rows, columns, generator=generator).to(torch.float16).to(device)
        _report_case(
            "weight_error",
            device,
            (quantized, weight),
            lambda: _legacy_weight_relative_error(quantized, weight),
            lambda: fitq_quant._weight_relative_error(quantized, weight),
            rounds=args.rounds, iters=args.iters, warmup=args.warmup,
        )
        del quantized, weight

    if "refit" in selected:
        weight = torch.randn(rows, columns, generator=generator).to(torch.float64).to(device)
        decoded = weight * 0.5
        s_row = torch.full((rows,), 0.5, dtype=torch.float16, device=device)
        hessian = torch.eye(columns, dtype=torch.float64, device=device)
        _report_case(
            "refit",
            device,
            (weight, decoded, s_row, hessian),
            lambda: _legacy_refit_row_scales(weight, decoded, s_row, hessian),
            lambda: fitq_quant.refit_row_scales(weight, decoded, s_row, hessian),
            rounds=args.rounds, iters=args.iters, warmup=args.warmup,
        )


def _worker_full(args):
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    size = args.rows
    generator = torch.Generator(device=device.type).manual_seed(99)
    weight = torch.randn(
        size, size, generator=generator, device=device, dtype=torch.float16
    ) * 0.05
    a = torch.randn(size, size, generator=generator, device=device)
    hessian = a @ a.t() / size + torch.eye(size, device=device)
    del a
    layer = torch.nn.Linear(size, size, bias=False, device=device, dtype=torch.float16)
    quantizer = fitq_quant.FITQ(
        layer,
        FITQConfig(
            bits=args.bits,
            keep=args.keep,
            scale_grid=(1.0,),
            refit_scales=False,
        ),
        bits=args.bits,
    )
    quantizer.nsamples = 100
    quantizer.expected_nsamples = 100
    if device.type == "cuda":
        # Warm the GPU and native FITQ extension outside the measured window.
        quantizer.quantize_weight(weight, hessian, owns_hessian=False)
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
        started = time.perf_counter()
        result, error = quantizer.quantize_weight(weight, hessian, owns_hessian=False)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        peak = torch.cuda.max_memory_allocated(device) - baseline
    else:
        probe = _LiveBytesProbe(ignore=(weight, hessian))
        started = time.perf_counter()
        with probe:
            result, error = quantizer.quantize_weight(weight, hessian, owns_hessian=False)
        elapsed = time.perf_counter() - started
        peak = probe.peak
    print(
        json.dumps(
            {
                "peak_bytes": int(peak),
                "elapsed_s": float(elapsed),
                "error": float(error),
                "rows": size,
            }
        )
    )


def _worker_command(script, args, root):
    command = [
        sys.executable,
        str(script),
        "--worker-full",
        "--device",
        str(args.device),
        "--rows",
        str(args.full_size),
        "--cols",
        str(args.full_size),
        "--bits",
        str(args.bits),
        "--keep",
        str(args.keep),
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root)
    return command, env


def _run_full_ab(args):
    if not args.baseline_root:
        print("full: skipped (pass --baseline-root for same-commit subprocess A/B)")
        return
    baseline_root = Path(args.baseline_root).resolve()
    candidate_root = ROOT
    sizes = [int(part) for part in args.full_sizes.split(",") if part]
    for size in sizes:
        args.full_size = size
        base_peak, cand_peak = [], []
        base_time, cand_time = [], []
        for round_index in range(args.rounds):
            order = (
                ("baseline", "candidate")
                if round_index % 2 == 0
                else ("candidate", "baseline")
            )
            for arm in order:
                root = baseline_root if arm == "baseline" else candidate_root
                command, env = _worker_command(Path(__file__), args, root)
                completed = subprocess.run(
                    command,
                    cwd=root,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                line = next(
                    line
                    for line in completed.stdout.splitlines()
                    if line.strip().startswith("{")
                )
                record = json.loads(line)
                if arm == "baseline":
                    base_peak.append(record["peak_bytes"])
                    base_time.append(record["elapsed_s"])
                else:
                    cand_peak.append(record["peak_bytes"])
                    cand_time.append(record["elapsed_s"])
        base_p = max(base_peak) / MIB
        cand_p = max(cand_peak) / MIB
        base_t = sorted(base_time)[len(base_time) // 2] * 1000.0
        cand_t = sorted(cand_time)[len(cand_time) // 2] * 1000.0
        print(
            f"full {size}x{size}        peak {base_p:8.2f} -> {cand_p:8.2f} MiB  "
            f"median latency {base_t:8.1f} -> {cand_t:8.1f} ms"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--cols", type=int, default=2048)
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--keep", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--cases", default="")
    parser.add_argument("--baseline-root", default="")
    parser.add_argument("--full-sizes", default="2048")
    parser.add_argument("--full-size", type=int, default=2048)
    parser.add_argument("--worker-full", action="store_true", dest="worker_full")
    args = parser.parse_args()
    if args.worker_full:
        _worker_full(args)
        return
    if args.cases != "full":
        _stage_cases(args)
    if args.baseline_root or args.cases == "full":
        _run_full_ab(args)


if __name__ == "__main__":
    main()
