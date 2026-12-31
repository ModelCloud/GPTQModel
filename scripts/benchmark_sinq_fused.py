#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Compare the fused SINQ linear forward with the fused GPTQ linear forward.

Both modules hold the same packed 4-bit, group-size-128 checkpoint layout and
run on the same backend, so the only difference is the per-input-channel
``sinq_scale`` that the SINQ kernels fold into the decode. The script times one
linear forward over representative projection shapes and decode-sized batches
and prints the ratio ``SINQ / GPTQ`` (lower is better).

Run it on a device whose architecture is in the fused kernel tables:

    PYTHONPATH=$PWD python scripts/benchmark_sinq_fused.py --device cuda:0

A 256 MiB write evicts L2 data before each timed iteration, so
the reported values are cold-cache medians. Every row asserts that both modules
actually selected a fused kernel; a row that falls back to the dense path is
reported and excluded from the summary instead of being timed as "fused".
"""

from __future__ import annotations

import argparse
import statistics

import torch

from gptqmodel.nn_modules.qlinear.sinq import SinqLinear
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.utils.backend import BACKEND


SHAPES = (
    (896, 896),
    (896, 4864),
    (4864, 896),
    (4096, 4096),
    (4096, 11008),
    (11008, 4096),
    (5120, 5120),
)


def _fill_packed(module, *, with_column_scale: bool) -> None:
    """Fill one packed checkpoint with reproducible affine operands."""

    generator = torch.Generator(device=module.qweight.device)
    generator.manual_seed(20261201)
    with torch.no_grad():
        module.qweight.copy_(
            torch.randint(
                -2**31,
                2**31,
                module.qweight.shape,
                generator=generator,
                device=module.qweight.device,
                dtype=torch.int32,
            )
        )
        module.qzeros.copy_(
            torch.randint(
                -2**31,
                2**31,
                module.qzeros.shape,
                generator=generator,
                device=module.qzeros.device,
                dtype=torch.int32,
            )
        )
        module.scales.uniform_(0.001, 0.02)
        if with_column_scale:
            module.sinq_scale.copy_(
                torch.rand(
                    module.in_features,
                    generator=generator,
                    device=module.sinq_scale.device,
                    dtype=torch.float32,
                )
                * 1.5
                + 0.5
            )


def _make_gptq(
    in_features: int, out_features: int, dtype: torch.dtype, device: torch.device
) -> TorchLinear:
    module = TorchLinear(
        bits=4,
        group_size=128,
        sym=False,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        register_buffers=True,
        compile=False,
        backend=BACKEND.GPTQ_TORCH,
    ).to(device=device, dtype=dtype)
    module.optimize = lambda *args, **kwargs: None
    module.qzero_format(format=2)
    _fill_packed(module, with_column_scale=False)
    module.post_init()
    return module.eval()


def _make_sinq(
    in_features: int, out_features: int, dtype: torch.dtype, device: torch.device
) -> SinqLinear:
    module = SinqLinear(
        bits=4,
        group_size=128,
        sym=False,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        register_buffers=True,
        compile=False,
        dtype=dtype,
    ).to(device=device, dtype=dtype)
    module.optimize = lambda *args, **kwargs: None
    module.qzero_format(format=2)
    _fill_packed(module, with_column_scale=True)
    module.post_init()
    return module.eval()


def _sinq_fused(module: SinqLinear, x: torch.Tensor) -> bool:
    gemv, gemm = module._fused_dispatch(x)
    return gemv or gemm


def _gptq_fused(module: TorchLinear, x: torch.Tensor) -> bool:
    return module._can_use_rocm_gemv(x) or module._can_use_rocm_gemm(x)


def _bench(module, x: torch.Tensor, warmup: int, rep: int) -> float:
    """Measure on the input stream with warmup and sampling budgets in ms."""
    with torch.cuda.device(x.device), torch.inference_mode():
        module(x)
        flush = torch.empty(256 * 1024**2, device=x.device, dtype=torch.uint8)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(5):
            flush.zero_()
            module(x)
        end.record()
        end.synchronize()
        iteration_ms = start.elapsed_time(end) / 5
        for _ in range(max(1, int(warmup / iteration_ms))):
            module(x)
        samples = []
        for _ in range(max(1, int(rep / iteration_ms))):
            flush.zero_()
            start.record()
            module(x)
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end))
        return statistics.median(samples) * 1000.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="float16", choices=("float16", "bfloat16"))
    parser.add_argument("--batches", default="1,8,32,64")
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--rep", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    batches = [int(value) for value in args.batches.split(",") if value]

    print(
        f"device={device} dtype={dtype} bits=4 group_size=128 "
        f"warmup={args.warmup}ms rep={args.rep}ms"
    )
    print("in_features out_features batch  gptq_us   sinq_us   sinq/gptq  path")

    ratios: dict[int, list[float]] = {batch: [] for batch in batches}
    for in_features, out_features in SHAPES:
        gptq = _make_gptq(in_features, out_features, dtype, device)
        sinq = _make_sinq(in_features, out_features, dtype, device)
        for batch in batches:
            x = torch.randn(batch, in_features, device=device, dtype=dtype)
            gptq_fused = _gptq_fused(gptq, x)
            sinq_fused = _sinq_fused(sinq, x)
            if not (gptq_fused and sinq_fused):
                print(
                    f"{in_features:11d} {out_features:12d} {batch:5d} "
                    f"{'-':>8} {'-':>9} {'-':>9}  dense-fallback"
                )
                continue
            gptq_us = _bench(gptq, x, args.warmup, args.rep)
            sinq_us = _bench(sinq, x, args.warmup, args.rep)
            ratio = sinq_us / gptq_us
            ratios[batch].append(ratio)
            print(
                f"{in_features:11d} {out_features:12d} {batch:5d} "
                f"{gptq_us:8.2f} {sinq_us:9.2f} {ratio:9.3f}x  fused"
            )
        del gptq, sinq
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("summary (fused rows only):")
    for batch in batches:
        values = ratios[batch]
        if not values:
            print(f"  batch={batch}: no fused rows")
            continue
        print(
            f"  batch={batch}: min={min(values):.3f}x "
            f"median={statistics.median(values):.3f}x max={max(values):.3f}x"
        )


if __name__ == "__main__":
    main()
