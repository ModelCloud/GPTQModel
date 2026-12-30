#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure peak CUDA memory and latency for the gated-delta solve paths.

Usage:
    /root/venv/bin/python scripts/bench_gated_delta_scratch.py --device cuda:0

Covers the chunked gated-delta prefill (large M) and recurrent/chunked decode
(small M), the compiled unit-lower solve forward and one-sided backward, and
the paged-KV single-query decode.  Run the same script on the base and changed
trees to compare.
"""

from __future__ import annotations

import argparse
import json
import statistics

import torch


def _measure(fn, *, repeats: int = 20, warmup: int = 3) -> tuple[float, float]:
    """Return peak allocated delta (MiB) and median latency (ms)."""
    for _ in range(warmup):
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
        fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    return peak_mib, statistics.median(samples)


def _inputs(batch, heads, length, key_dim, value_dim, dtype, device, seed=0):
    generator = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn(batch, length, heads, key_dim, dtype=dtype, device=device, generator=generator)
    k = torch.randn(batch, length, heads, key_dim, dtype=dtype, device=device, generator=generator)
    v = torch.randn(batch, length, heads, value_dim, dtype=dtype, device=device, generator=generator)
    g = (-torch.rand(batch, length, heads, device=device, generator=generator) * 0.1)
    beta = torch.rand(batch, length, heads, device=device, generator=generator)
    return q, k, v, g, beta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    from gptqmodel_torch.qwen_delta import torch_chunk_gated_delta_rule, torch_recurrent_gated_delta_rule
    from gptqmodel_torch.unit_lower_solve_cuda import unit_lower_solve

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    results = {}

    # Large-M prefill: batch 1, 16 heads, 2048 tokens, 128-wide key/value.
    for name, dtype in (("chunk_prefill_fp32", torch.float32), ("chunk_prefill_bf16", torch.bfloat16)):
        q, k, v, g, beta = _inputs(1, 16, 2048, 128, 128, dtype, device)
        state = torch.randn(1, 16, 128, 128, device=device) / 4

        def run(q=q, k=k, v=v, g=g, beta=beta, state=state):
            with torch.no_grad():
                torch_chunk_gated_delta_rule(
                    q, k, v, g, beta, chunk_size=64, initial_state=state,
                    output_final_state=True, use_qk_l2norm_in_kernel=True,
                    triangular_solver="cuda",
                )

        results[name] = _measure(run)

    # Small-M decode: recurrent path (1 token) and the padded chunk path.
    q, k, v, g, beta = _inputs(1, 16, 1, 128, 128, torch.float32, device)
    state = torch.randn(1, 16, 128, 128, device=device) / 4

    def recurrent_decode():
        with torch.no_grad():
            torch_recurrent_gated_delta_rule(
                q, k, v, g, beta, initial_state=state, output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )

    def chunk_decode():
        with torch.no_grad():
            torch_chunk_gated_delta_rule(
                q, k, v, g, beta, chunk_size=64, initial_state=state,
                output_final_state=True, use_qk_l2norm_in_kernel=True,
                triangular_solver="cuda",
            )

    results["recurrent_decode"] = _measure(recurrent_decode)
    results["chunk_decode"] = _measure(chunk_decode)

    # Compiled unit-lower solve, forward only and one-sided backward.
    systems, chunk, width = 512, 64, 128
    generator = torch.Generator(device=device).manual_seed(3)
    system = torch.randn(systems, chunk, chunk, device=device, generator=generator)
    rhs = torch.randn(systems, chunk, width, device=device, generator=generator)

    def solve_forward():
        with torch.no_grad():
            unit_lower_solve(system, rhs)

    results["unit_solve_forward"] = _measure(solve_forward)

    systems, chunk, width = 2048, 64, 64
    system = torch.randn(systems, chunk, chunk, device=device)
    rhs = torch.randn(systems, chunk, width, device=device, requires_grad=True)
    solution = unit_lower_solve(system, rhs)
    grad_out = torch.randn_like(solution)

    def rhs_only_backward():
        torch.autograd.grad(solution, rhs, grad_out, retain_graph=True)

    # Peak inside backward only, so the measurement excludes the forward outputs.
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    rhs_only_backward()
    torch.cuda.synchronize()
    peak_mib = (torch.cuda.max_memory_allocated() - before) / 2**20
    samples = []
    for _ in range(10):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        rhs_only_backward()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    results["unit_solve_backward_rhs_only"] = (peak_mib, statistics.median(samples))

    # Paged-KV single-query decode, dense pages (no packed-page codec scratch).
    from gptqmodel_torch.paged_kv_cuda import decode as paged_decode

    heads, page_width, page_count = 2, 64, 16
    q = torch.randn(4, 1, page_width, device=device, dtype=torch.float16)
    pages = [
        (
            torch.randn(heads, 16, page_width, device=device, dtype=torch.float16),
            torch.randn(heads, 16, page_width, device=device, dtype=torch.float16),
        )
        for _ in range(page_count)
    ]
    tail = (
        torch.randn(heads, 16, page_width, device=device, dtype=torch.float16),
        torch.randn(heads, 16, page_width, device=device, dtype=torch.float16),
    )

    def paged_dense():
        paged_decode(q, [*pages, tail], 16, None)

    results["paged_kv_decode"] = _measure(paged_dense)

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print(f"{'case':30} {'peak_MiB':10} {'median_ms':10}")
        for name, (peak, median) in results.items():
            print(f"{name:30} {peak:10.2f} {median:10.4f}")


if __name__ == "__main__":
    main()
