#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure EXL3 forward peak memory and latency on synthetic packed weights.

Usage:
    /root/venv/bin/python scripts/bench_exl3_scratch.py --device cuda:1
    /root/venv/bin/python scripts/bench_exl3_scratch.py --device cuda:1 --moe

The script builds a Q4NX projection (native GEMM path), a 3.0 bpw EXL3
projection (torch_mode reconstruct path at rows > 32), and the guarded Q4NX
forward, then reports ``torch.cuda.max_memory_allocated`` deltas and median
CUDA-event latency for each row count.  With ``--moe`` it also times the
grouped routed-expert decode and prefill paths at the same hidden width.  Run
the same script on the pre-change tree to compare.
"""

from __future__ import annotations

import argparse
import statistics

import torch

from gptqmodel.exllamav3.modules.quant.exl3 import LinearEXL3
from gptqmodel.nn_modules.exllamav3 import ExllamaV3Linear
from gptqmodel.utils.kernel import KernelConfig


def _packed(dim: int, *, codebook: str | None, bits: int, device: torch.device, seed: int):
    generator = torch.Generator(device=device).manual_seed(seed)
    trellis = torch.randint(
        0,
        65536,
        (dim // 16, dim // 16, bits * 16),
        dtype=torch.int32,
        device=device,
        generator=generator,
    ).to(torch.int16)
    suh = torch.ones(dim, dtype=torch.half, device=device)
    svh = torch.ones(dim, dtype=torch.half, device=device)
    bias = torch.randn(dim, dtype=torch.half, device=device, generator=generator)
    marker = torch.ones((), dtype=torch.int32, device=device) if codebook else None
    return trellis, suh, svh, bias, marker


def _projection(dim: int, *, q4nx: bool, device: torch.device, seed: int = 0):
    generator = torch.Generator(device=device).manual_seed(seed)
    trellis = torch.randint(
        0,
        65536,
        (dim // 16, dim // 16, 48),
        dtype=torch.int32,
        device=device,
        generator=generator,
    ).to(torch.int16)
    suh = torch.ones(dim, dtype=torch.half, device=device)
    svh = torch.ones(dim, dtype=torch.half, device=device)
    bias = torch.randn(dim, dtype=torch.half, device=device, generator=generator)
    marker = torch.ones(1, dtype=torch.int16, device=device) if q4nx else None
    return LinearEXL3(
        config=None,
        in_features=dim,
        out_features=dim,
        suh=suh,
        svh=svh,
        trellis=trellis,
        bias=bias,
        out_dtype=torch.float16,
        transformers_fix=True,
        key="bench",
        kernel=None,
        q4nx=marker,
    )


def _guarded_projection(dim: int, *, device: torch.device, seed: int = 0):
    generator = torch.Generator(device=device).manual_seed(seed)
    trellis = torch.randint(
        0,
        65536,
        (dim // 16, dim // 16, 48),
        dtype=torch.int32,
        device=device,
        generator=generator,
    ).to(torch.int16)
    suh = torch.ones(dim, dtype=torch.half, device=device)
    svh = torch.ones(dim, dtype=torch.float16, device=device)
    bias = torch.randn(dim, dtype=torch.float16, device=device, generator=generator)
    q4nx = torch.ones((), dtype=torch.int32, device=device)
    return ExllamaV3Linear.from_tensors(
        in_features=dim,
        out_features=dim,
        name="bench_guard",
        tensors={"trellis": trellis, "suh": suh, "svh": svh, "bias": bias, "q4nx": q4nx},
        kernel=KernelConfig(exl3_fused_gemm=True),
    ).eval()


def _grouped_experts(dim: int, device: torch.device, *, experts: int = 8, seed: int = 0):
    from gptqmodel.exllamav3.moe_grouped import build_grouped_experts

    def projection(seed: int):
        trellis, suh, svh, _, mul1 = _packed(
            dim, codebook="mul1", bits=2, device=device, seed=seed
        )
        return LinearEXL3(
            None,
            dim,
            dim,
            suh=suh,
            svh=svh,
            trellis=trellis,
            mul1=mul1,
            out_dtype=torch.half,
        )

    gates = [projection(seed * 3 + 1) for _ in range(experts)]
    ups = [projection(seed * 3 + 2) for _ in range(experts)]
    downs = [projection(seed * 3 + 3) for _ in range(experts)]
    table = build_grouped_experts(gates, ups, downs, device)
    assert table is not None, "grouped EXL3 experts are not supported on this device"
    return table, experts


def _measure(fn, repeats: int = 5) -> tuple[float, float]:
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    peak_mib = (torch.cuda.max_memory_allocated() - baseline) / 2**20

    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(5):
            fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) / 5)
    return peak_mib, statistics.median(samples)


def _bench_grouped(dim: int, device: torch.device, tokens_list: list[int]) -> None:
    from gptqmodel.exllamav3.moe_grouped import grouped_experts_forward

    table, experts = _grouped_experts(dim, device)
    topk = min(8, experts)
    for tokens in tokens_list:
        generator = torch.Generator(device=device).manual_seed(1000 + tokens)
        x = (torch.randn(tokens, dim, device=device, generator=generator) * 0.1).bfloat16()
        idx = torch.stack(
            [torch.randperm(experts, device=device, generator=generator)[:topk] for _ in range(tokens)]
        )
        w = torch.rand(tokens, topk, device=device, generator=generator) + 0.1
        w = (w / w.sum(1, keepdim=True) * 1.5).float()

        def run():
            return grouped_experts_forward(
                table, x, idx, w, limit=10.0, activation_bound=150.0
            )

        peak, median = _measure(run)
        print(f"{'grouped':10} {tokens:6} {peak:10.1f} {median:10.3f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dim", type=int, default=4096)
    parser.add_argument("--rows", type=int, nargs="+", default=[512, 2048, 4096])
    parser.add_argument("--guard-rows", type=int, nargs="+", default=[1, 32, 2048, 4096])
    parser.add_argument("--moe", action="store_true", help="also time grouped routed-expert paths")
    parser.add_argument("--moe-tokens", type=int, nargs="+", default=[8, 2048])
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    q4nx = _projection(args.dim, q4nx=True, device=device)
    exl3 = _projection(args.dim, q4nx=False, device=device)
    guard = _guarded_projection(args.dim, device=device)

    print(f"device={device} dim={args.dim}")
    print(f"{'path':10} {'rows':6} {'peak_MiB':10} {'median_ms':10}")
    for label, projection in (("q4nx", q4nx), ("torch_mode", exl3)):
        for rows in args.rows:
            x = torch.randn(rows, args.dim, dtype=torch.float16, device=device)
            peak, median = _measure(lambda: projection.forward(x, {}))
            print(f"{label:10} {rows:6} {peak:10.1f} {median:10.3f}")
    for rows in args.guard_rows:
        x = torch.randn(rows, args.dim, dtype=torch.float16, device=device)
        peak, median = _measure(lambda: guard(x))
        print(f"{'guard_q4':10} {rows:6} {peak:10.1f} {median:10.3f}")
    if args.moe:
        _bench_grouped(args.dim, device, args.moe_tokens)


if __name__ == "__main__":
    main()
