#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure peak transient memory and latency for portable Torch helper kernels.

The benchmark covers the MXFP4/MXFP8 decoders and E2M1 rounding in
``gptqmodel_torch.mx``, BitNet weight/activation quantization in
``gptqmodel_torch.bitnet_ops``, and GPTQ packing/forward scratch in
``gptqmodel_torch.gptq``.

``peak_live_mib`` is the peak live storage reported by a TorchDispatchMode
probe after excluding resident inputs and module buffers.  ``cuda_peak_mib`` is
``torch.cuda.max_memory_allocated`` minus the baseline around one call, which
also includes any cuBLAS workspace allocated by Torch.

Run against the current checkout, then against a baseline worktree:

    CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_torch_helpers_scratch.py

    CUDA_VISIBLE_DEVICES=4 /root/venv/bin/python \
        scripts/bench_torch_helpers_scratch.py --repo /path/to/base
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from torch.utils._python_dispatch import TorchDispatchMode


MIB = 1024 * 1024


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes of tensors produced by Torch ops in one call."""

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
        for ptr in [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[ptr]

    def _track(self, result):
        items = []
        pending = [result]
        while pending:
            value = pending.pop()
            if isinstance(value, torch.Tensor):
                items.append(value)
            elif isinstance(value, dict):
                pending.extend(value.values())
            elif isinstance(value, (tuple, list)):
                pending.extend(value)
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._refs or ptr in self._ignore:
                continue
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, sum(size for _, size in self._refs.values()))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


@dataclass
class Case:
    name: str
    run: Callable[[], object]
    ignore: tuple[torch.Tensor, ...]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--repo",
        default=str(Path(__file__).resolve().parents[1]),
        help="checkout whose gptqmodel_torch package is imported",
    )
    parser.add_argument(
        "--cases",
        default="all",
        help="comma-separated case names, or all",
    )
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def _mx_cases(mx, device: torch.device):
    generator = torch.Generator(device=device).manual_seed(11)
    weight = torch.randint(
        0, 256, (4096, 2048), generator=generator, device=device, dtype=torch.int32
    ).to(torch.uint8)
    scale = torch.rand((4096, 128), generator=generator, device=device) + 0.1
    yield Case(
        "mx_decode_e2m1_bf16_4096",
        lambda: mx.decode_e2m1_rows(weight, scale, torch.bfloat16),
        (weight, scale),
    )
    yield Case(
        "mx_decode_e2m1_fp64_4096",
        lambda: mx.decode_e2m1_rows(weight, scale, torch.float64),
        (weight, scale),
    )

    fp8_weight = torch.randn(
        (4096, 4096), generator=generator, device=device, dtype=torch.bfloat16
    ).to(torch.float8_e4m3fn)
    fp8_scale = torch.rand((128, 128), generator=generator, device=device) + 0.1
    yield Case(
        "mx_decode_weight_fp8_bf16_4096",
        lambda: mx.decode_weight(fp8_weight, fp8_scale, fp4=False, dtype=torch.bfloat16),
        (fp8_weight, fp8_scale),
    )

    mx_weight = torch.randn(
        (4096, 4096), generator=generator, device=device, dtype=torch.bfloat16
    ).to(torch.float8_e4m3fn)
    mx_scale = torch.randint(
        120, 135, (4096, 128), generator=generator, device=device, dtype=torch.int32
    ).to(torch.uint8)
    yield Case(
        "mx_decode_mxfp8_bf16_4096",
        lambda: mx.decode_mxfp8_rows(mx_weight, mx_scale, torch.bfloat16),
        (mx_weight, mx_scale),
    )

    round_input = torch.randn(
        (4096, 4096), generator=generator, device=device, dtype=torch.float32
    ) * 4
    yield Case(
        "mx_nearest_e2m1_fp32_4096",
        lambda: mx.nearest_e2m1(round_input),
        (round_input,),
    )


def _e8m0_case(mx, device: torch.device):
    linear = mx.E8M0Linear(4096, 4096, bias=True).to(device=device, dtype=torch.bfloat16)
    generator = torch.Generator(device=device).manual_seed(12)
    linear.blocks.copy_(
        torch.randint(
            0, 256, linear.blocks.shape, generator=generator, device=device, dtype=torch.int32
        ).to(torch.uint8)
    )
    with torch.no_grad():
        linear.bias.copy_(torch.randn(4096, generator=generator, device=device, dtype=torch.bfloat16))
    scales = torch.randint(
        120, 135, (4096, 128), generator=torch.Generator().manual_seed(13), dtype=torch.int32
    ).to(torch.uint8)
    linear.set_scales(scales, device=device)
    x = torch.randn((2048, 4096), generator=torch.Generator().manual_seed(14), dtype=torch.bfloat16).to(device)
    ignore = (linear.blocks, linear.scales, linear.bias, x)

    def run():
        with torch.inference_mode():
            return linear(x)

    return Case("mx_e8m0_linear_bf16_m2048", run, ignore)


def _bitnet_cases(bitnet, device: torch.device):
    weight = torch.randn((4096, 4096), generator=torch.Generator().manual_seed(15), dtype=torch.bfloat16).to(device)
    yield Case(
        "bitnet_ternary_bf16_4096",
        lambda: bitnet.ternary_weights(weight),
        (weight,),
    )
    x = torch.randn((1, 2048, 4096), generator=torch.Generator().manual_seed(16), dtype=torch.bfloat16).to(device)
    yield Case(
        "bitnet_input_bf16_m2048",
        lambda: bitnet.bitnet_input(x, True),
        (x,),
    )


def _gptq_linear_case(gptq, device: torch.device, rows: int):
    layer = gptq.GPTQLinear(
        4096, 14336, 128, False, checkpoint_format="gptq_v2"
    ).to(device)
    generator = torch.Generator(device=device).manual_seed(17 + rows)
    layer.qweight.copy_(
        torch.randint(
            0, 2**31 - 1, layer.qweight.shape, generator=generator, device=device,
            dtype=torch.int32,
        )
    )
    layer.qzeros.copy_(
        torch.randint(
            0, 2**31 - 1, layer.qzeros.shape, generator=generator, device=device,
            dtype=torch.int32,
        )
    )
    layer.scales.copy_(
        torch.randn(layer.scales.shape, generator=generator, device=device) * 0.01
    )
    x = torch.randn((rows, 4096), generator=torch.Generator().manual_seed(19 + rows),
                    dtype=torch.bfloat16).to(device)
    ignore = (layer.qweight, layer.qzeros, layer.scales, layer.g_idx, x)
    return Case(f"gptq_linear_bf16_m{rows}", lambda: layer(x), ignore)


def _gptq_quantize_case(gptq, device: torch.device, rows: int):
    weight = torch.randn(
        (rows, 4096), generator=torch.Generator().manual_seed(21 + rows),
        dtype=torch.bfloat16,
    ).to(device)
    return Case(
        f"gptq_quantize_bf16_{rows}x4096",
        lambda: gptq.quantize_gptq_weight(weight, group_size=128, checkpoint_format="gptq_v2"),
        (weight,),
    )


def _cases(mx, bitnet, gptq, device: torch.device):
    cases = list(_mx_cases(mx, device))
    cases.append(_e8m0_case(mx, device))
    cases.extend(_bitnet_cases(bitnet, device))
    cases.append(_gptq_linear_case(gptq, device, 1))
    cases.append(_gptq_linear_case(gptq, device, 2048))
    cases.append(_gptq_quantize_case(gptq, device, 2048))
    cases.append(_gptq_quantize_case(gptq, device, 14336))
    return cases


def _measure_memory(case: Case):
    case.run()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    probe = _LiveBytesProbe(ignore=case.ignore)
    with probe:
        output = case.run()
    torch.cuda.synchronize()
    cuda_peak = (torch.cuda.max_memory_allocated() - baseline) / MIB
    del output
    return probe.peak / MIB, cuda_peak


def _median_ms(run: Callable[[], object], warmup: int, iters: int):
    for _ in range(warmup):
        run()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        run()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples), min(samples)


def main() -> int:
    args = _parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this benchmark")
    sys.path.insert(0, str(Path(args.repo).resolve()))
    import gptqmodel_torch.bitnet_ops as bitnet
    import gptqmodel_torch.gptq as gptq
    import gptqmodel_torch.mx as mx

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    cases = _cases(mx, bitnet, gptq, device)
    if args.cases != "all":
        selected = [name for name in args.cases.split(",") if name]
        known = {case.name for case in cases}
        unknown = [name for name in selected if name not in known]
        if unknown:
            raise SystemExit(f"Unknown cases: {unknown}; available: {sorted(known)}")
        cases = [case for case in cases if case.name in selected]
    results = []
    for case in cases:
        live_peak, cuda_peak = _measure_memory(case)
        median_ms, min_ms = _median_ms(case.run, args.warmup, args.iters)
        results.append({
            "name": case.name,
            "peak_live_mib": round(live_peak, 3),
            "cuda_peak_mib": round(cuda_peak, 3),
            "median_ms": round(median_ms, 5),
            "min_ms": round(min_ms, 5),
        })
    print(json.dumps({
        "device": torch.cuda.get_device_name(device),
        "repo": str(Path(args.repo).resolve()),
        "cases": results,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
