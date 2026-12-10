# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Benchmark the wave64-tuned HIP NF28/NF57 kernels on an AMD GPU.

Reports decode bandwidth (GB/s) and linear throughput (TFLOPS, GB/s) for the
portable ``nfx_device.cu`` path and the tuned ``nfx_hip.cu`` path, plus dense
torch fp32/fp64 GEMM on the same device.  Also compares wave32 vs wave64 and
the native-double vs double-double NF57 paths.

The portable baseline is the committed ``nfx_device.cu`` compiled from a
scratch copy, so a stale ``nfx_device.hip`` next to it cannot change the
numbers.

Run with the ROCm venv::

    PYTHONPATH=. HIP_VISIBLE_DEVICES=0 PYTORCH_ROCM_ARCH=gfx1201 \
        /root/rel-venvs/rocm/bin/python scripts/bench_nfx_hip.py
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

import torch

from gptqmodel_nfx import _ext, hip, nf28, nf57


def _time_ms(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def _fmt(value: float) -> str:
    return f"{value:9.2f}"


def _load_portable_cu():
    """Compile the committed ``nfx_device.cu`` from a scratch copy."""

    from torch.utils.cpp_extension import load

    root = Path(_ext.source_root())
    tmp = Path(tempfile.mkdtemp(prefix="nfx_portable_"))
    shutil.copy(root / "nfx_device.cu", tmp / "nfx_device.cu")
    shutil.copy(root / "nfx_format.h", tmp / "nfx_format.h")
    return load(
        name="nfx_portable_cu",
        sources=[str(tmp / "nfx_device.cu")],
        extra_include_paths=[str(tmp)],
        extra_cuda_cflags=["-O3"],
        verbose=False,
    )


def _linear_metrics(m: int, n: int, k: int, dtype: torch.dtype, ms: float):
    elem = 4 if dtype == torch.float32 else 8
    weight_bytes = n * k * (28 if dtype == torch.float32 else 57) / 8
    total_bytes = weight_bytes + m * k * elem + m * n * elem
    tflops = 2.0 * m * n * k / (ms * 1e-3) / 1e12
    gbps = total_bytes / (ms * 1e-3) / 1e9
    return tflops, gbps


def _pack(codec, n, k, dtype):
    weight = torch.randn(n, k, dtype=dtype)
    packed, escapes, exp_base = codec.encode(weight)
    escape_dtype = torch.int32 if dtype == torch.float32 else torch.int64
    return weight, packed.cuda(), escapes.cuda().to(escape_dtype), exp_base


def _decode_fn(mod, dtype, packed, escapes, exp_base, n, k):
    if dtype == torch.float32:
        return lambda: mod.decode28(packed, escapes, exp_base, n, k)
    return lambda: mod.decode57_bits(packed, escapes, exp_base, n, k)


def _linear_fn(mod, dtype, mode, x, packed, escapes, exp_base, bias, mtile):
    if dtype == torch.float32:
        return lambda: mod.linear28(x, packed, escapes, exp_base, bias, mtile)
    if mode is None:
        return lambda: mod.linear57(x, packed, escapes, exp_base, bias, mtile)
    return lambda: mod.linear57(x, packed, escapes, exp_base, bias, mtile, mode)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="smaller shapes / fewer iters")
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--skip-wave", action="store_true", help="skip the wave32/64 sweep")
    args = parser.parse_args()
    iters = 20 if args.quick else args.iters

    if not hip.available():
        raise SystemExit(f"HIP kernels unavailable: {hip.last_error() or 'no ROCm device'}")
    if not _ext.available():
        raise SystemExit("portable device kernels unavailable")

    torch.manual_seed(0)
    hip_mod = hip.load()
    portable = _load_portable_cu()
    dev = torch.device("cuda")

    shapes = [(1, 4096, 4096), (8, 4096, 4096), (64, 4096, 4096), (256, 4096, 4096)]
    if args.quick:
        shapes = [(1, 1024, 1024), (8, 1024, 1024), (64, 1024, 1024)]

    print("=" * 84)
    print("decode bandwidth (packed bytes / s)")
    print("=" * 84)
    print(f"{'fmt':6} {'N':>6} {'K':>6} {'portable GB/s':>15} {'hip GB/s':>12} {'speedup':>8}")
    for codec, dtype in ((nf28, torch.float32), (nf57, torch.float64)):
        for n, k in ((4096, 4096), (8192, 8192)):
            if args.quick and n > 4096:
                continue
            _, packed, escapes, exp_base = _pack(codec, n, k, dtype)
            p_port = packed.numel() / (
                _time_ms(_decode_fn(portable, dtype, packed, escapes, exp_base, n, k), iters=iters)
                * 1e-3
            ) / 1e9
            p_hip = packed.numel() / (
                _time_ms(_decode_fn(hip_mod, dtype, packed, escapes, exp_base, n, k), iters=iters)
                * 1e-3
            ) / 1e9
            print(
                f"{codec.NAME:6} {n:6d} {k:6d} {_fmt(p_port):>15} {_fmt(p_hip):>12} "
                f"{p_hip / p_port:7.2f}x"
            )

    for codec, dtype, modes in (
        (nf28, torch.float32, [(1, "native")]),
        (nf57, torch.float64, [(1, "native"), (2, "dd")]),
    ):
        print()
        print("=" * 84)
        print(f"linear {codec.NAME}  (portable vs hip; dense torch GEMM for reference)")
        print("=" * 84)
        print(
            f"{'M':>5} {'N':>6} {'K':>6} | {'port TF':>8} {'port GB/s':>9} | "
            f"{'hip TF':>8} {'hip GB/s':>9} | {'torch TF':>9}  path"
        )
        for m, n, k in shapes:
            weight, packed, escapes, exp_base = _pack(codec, n, k, dtype)
            w = weight.cuda()
            x = torch.randn(m, k, dtype=dtype, device=dev)
            bias = torch.randn(n, dtype=dtype, device=dev)

            p_port = _time_ms(
                _linear_fn(portable, dtype, None, x, packed, escapes, exp_base,
                           bias, 8),
                iters=iters,
            )
            t_port, g_port = _linear_metrics(m, n, k, dtype, p_port)

            best = None
            for mode, label in modes:
                ms = _time_ms(
                    _linear_fn(hip_mod, dtype, mode, x, packed, escapes, exp_base,
                               bias, 8),
                    iters=iters,
                )
                t_hip, g_hip = _linear_metrics(m, n, k, dtype, ms)
                if best is None or t_hip > best[0]:
                    best = (t_hip, g_hip, label)
            t_hip, g_hip, label = best

            p_torch = _time_ms(lambda: x @ w.T + bias, iters=iters)
            t_torch, _ = _linear_metrics(m, n, k, dtype, p_torch)

            print(
                f"{m:5d} {n:6d} {k:6d} | {_fmt(t_port):>8} {_fmt(g_port):>9} | "
                f"{_fmt(t_hip):>8} {_fmt(g_hip):>9} | {_fmt(t_torch):>9}  {label}"
            )

    print()
    print("=" * 84)
    print("NF57 native-double vs double-double (hip, mtile=8)")
    print("=" * 84)
    print(f"{'M':>5} {'N':>6} {'K':>6} | {'native TF':>10} {'dd TF':>10} {'winner':>8}")
    for m, n, k in shapes:
        weight, packed, escapes, exp_base = _pack(nf57, n, k, torch.float64)
        x = torch.randn(m, k, dtype=torch.float64, device=dev)
        bias = torch.randn(n, dtype=torch.float64, device=dev)
        p_nat = _time_ms(
            _linear_fn(hip_mod, torch.float64, 1, x, packed, escapes, exp_base,
                       bias, 8),
            iters=iters,
        )
        p_dd = _time_ms(
            _linear_fn(hip_mod, torch.float64, 2, x, packed, escapes, exp_base,
                       bias, 8),
            iters=iters,
        )
        t_nat = 2.0 * m * n * k / (p_nat * 1e-3) / 1e12
        t_dd = 2.0 * m * n * k / (p_dd * 1e-3) / 1e12
        print(
            f"{m:5d} {n:6d} {k:6d} | {_fmt(t_nat):>10} {_fmt(t_dd):>10} "
            f"{'dd' if t_dd >= t_nat else 'native':>8}"
        )

    if not args.skip_wave:
        print()
        print("=" * 84)
        print("wave32 vs wave64 (hip, mtile=8)")
        print("=" * 84)
        try:
            w32 = hip.build_variant("gptqmodel_nfx_hip_w32", 32)
        except Exception as exc:  # noqa: BLE001
            print(f"wave32 build failed: {exc}")
        else:
            print(f"{'fmt':6} {'M':>5} {'N':>6} {'K':>6} | {'wave32 TF':>10} {'wave64 TF':>10}")
            for codec, dtype, mode in ((nf28, torch.float32, 1), (nf57, torch.float64, 2)):
                for m, n, k in shapes[:3]:
                    weight, packed, escapes, exp_base = _pack(codec, n, k, dtype)
                    x = torch.randn(m, k, dtype=dtype, device=dev)
                    bias = torch.randn(n, dtype=dtype, device=dev)
                    p32 = _time_ms(
                        _linear_fn(w32, dtype, mode, x, packed, escapes, exp_base,
                                   bias, 8),
                        iters=iters,
                    )
                    p64 = _time_ms(
                        _linear_fn(hip_mod, dtype, mode, x, packed, escapes, exp_base,
                                   bias, 8),
                        iters=iters,
                    )
                    print(
                        f"{codec.NAME:6} {m:5d} {n:6d} {k:6d} | "
                        f"{_fmt(2.0 * m * n * k / (p32 * 1e-3) / 1e12):>10} "
                        f"{_fmt(2.0 * m * n * k / (p64 * 1e-3) / 1e12):>10}"
                    )

    print()
    print("done")


if __name__ == "__main__":
    main()
