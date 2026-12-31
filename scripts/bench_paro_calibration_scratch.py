#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure Paro calibration scratch, latency and inference sentinels.

The calibration rows measure ``pseudo_quantize_dequant(use_ste=False)`` and
``_ParoOptimLinear._export_runtime_state`` peak device memory, median latency
and an output digest.  The inference rows run a ``ParoTritonLinear`` decode and
prefill forward to show that the inference path is unchanged.

Run the same command on the baseline and candidate trees:

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_paro_calibration_scratch.py --device cuda:0
"""

from __future__ import annotations

import argparse
import hashlib
import statistics
from typing import Callable

import torch

from gptqmodel.nn_modules.qlinear.paro_triton import ParoTritonLinear
from gptqmodel.quantization.paro import optimization as paro_optimization
from gptqmodel.utils.paro import build_identity_rotation_buffers


MIB = 1024 * 1024


def _digest(*tensors: torch.Tensor) -> str:
    h = hashlib.sha256()
    for tensor in tensors:
        h.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()[:12]


def _measure(fn: Callable[[], object], *, iters: int, warmup: int):
    for _ in range(warmup):
        out = fn()
        del out
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    digest = _digest(*(out if isinstance(out, tuple) else (out,)))
    del out
    torch.cuda.synchronize()

    samples = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        out = fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
        del out
    torch.cuda.synchronize()
    return peak, statistics.median(samples), digest


def _parse_shapes(raw: str) -> list[tuple[int, int]]:
    shapes = []
    for item in raw.split(","):
        rows, columns = item.lower().split("x")
        shapes.append((int(rows), int(columns)))
    return shapes


def _build_triton_module(device: torch.device, in_features: int, out_features: int):
    module = ParoTritonLinear(
        bits=4,
        group_size=128,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        register_buffers=True,
        krot=8,
    ).to(device=device, dtype=torch.float16)
    torch.manual_seed(0)
    module.qweight.copy_(torch.randint(-(2**31), 2**31 - 1, module.qweight.shape, dtype=torch.int32, device=device))
    module.qzeros.copy_(torch.randint(-(2**31), 2**31 - 1, module.qzeros.shape, dtype=torch.int32, device=device))
    module.scales.copy_(
        (torch.rand(module.scales.shape, dtype=torch.float32, device=device) * 0.5 + 0.25).to(module.scales.dtype)
    )
    module.bias.copy_(torch.randn(out_features, dtype=module.bias.dtype, device=device))
    pairs, theta, channel_scales = build_identity_rotation_buffers(
        in_features=in_features,
        group_size=128,
        krot=8,
        dtype=torch.float16,
        device=device,
    )
    module.pairs.copy_(pairs)
    module.theta.copy_(theta)
    module.channel_scales.copy_(channel_scales)
    module.post_init()
    module.eval()
    return module


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--shapes", default="4096x4096,4096x14336")
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--skip-inference", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    shapes = _parse_shapes(args.shapes)

    print("mode,sym,shape,peak_mib,median_ms,digest")
    for rows, columns in shapes:
        weight = torch.randn(rows, columns, device=device, dtype=torch.float32) * 0.02
        groups = rows * columns // args.group_size
        scale = torch.rand(groups, 1, device=device, dtype=torch.float32) * 0.01 + 1e-3
        zero_point = torch.randn(groups, 1, device=device, dtype=torch.float32) * 0.3
        for sym in (False, True):

            def _quantize(
                sym=sym,
                weight=weight,
                scale=scale,
                zero_point=zero_point,
            ):
                return paro_optimization.pseudo_quantize_dequant(
                    weight,
                    bits=args.bits,
                    group_size=args.group_size,
                    sym=sym,
                    scale=scale,
                    zero_point_float=None if sym else zero_point,
                    use_ste=False,
                )

            peak, median_ms, digest = _measure(_quantize, iters=args.iters, warmup=args.warmup)
            print(f"pseudo,{'sym' if sym else 'affine'},{rows}x{columns},{peak / MIB:.1f},{median_ms:.4f},{digest}")

        pairs, theta, channel_scales = build_identity_rotation_buffers(
            in_features=columns,
            group_size=args.group_size,
            krot=1,
            device=device,
            dtype=torch.float32,
        )
        theta_mask = torch.zeros_like(theta, dtype=torch.bool)
        model = paro_optimization._ParoOptimLinear(
            weight,
            None,
            bits=args.bits,
            group_size=args.group_size,
            quantizer_sym=False,
            pairs=pairs,
            theta_mask=theta_mask,
            clone_weight=False,
        )
        with torch.no_grad():
            model.theta.copy_(theta)
            model.channel_scales_opt.copy_(channel_scales.reshape(-1))
        peak, median_ms, digest = _measure(model._export_runtime_state, iters=args.iters, warmup=args.warmup)
        print(f"export,affine,{rows}x{columns},{peak / MIB:.1f},{median_ms:.4f},{digest}")
        del weight, scale, zero_point, pairs, theta, channel_scales, model
        torch.cuda.empty_cache()

    if not args.skip_inference:
        module = _build_triton_module(device, 4096, 4096)
        for rows in (1, 2048):
            inputs = torch.randn(rows, 4096, device=device, dtype=torch.float16)
            with torch.inference_mode():

                def _forward(inputs=inputs):
                    return module(inputs)

                peak, median_ms, digest = _measure(_forward, iters=args.iters, warmup=args.warmup)
            print(
                f"inference,{'decode' if rows <= 8 else 'prefill'},"
                f"{rows}x4096->4096,{peak / MIB:.1f},{median_ms:.4f},{digest}"
            )
            del inputs
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
