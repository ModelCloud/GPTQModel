#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure DeepSeek V4.1 Flash Q4NX routed-expert staging scratch and latency.

Both arms run in one process. The baseline arm reproduces the previous
``routed_q4nx`` staging (one full-batch FP16 prescale plane, one FP32 output
per chunk, and ``torch.cat`` over the chunks); the candidate arm calls the
current ``routed_q4nx``. Peak memory is
``torch.cuda.max_memory_allocated`` delta over the inputs and includes the
returned FP32 output. Latency uses the alternating protocol in
``scripts/bench_ab.py``.

Example:
    CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_exl3_routed_staging.py
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
from types import SimpleNamespace

import torch


try:
    from scripts.bench_ab import ab, format_result
except ImportError:  # direct invocation without PYTHONPATH=.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.bench_ab import ab, format_result

from gptqmodel.exllamav3.ext import _runtime_op
from gptqmodel.models.ports.deepseek_v41_flash.exl3 import V41Q4NXLinear, routed_q4nx
from gptqmodel.nn_modules.exllamav3_bf16_kernels import try_prescale


MIB = 1024 * 1024


class _Layer(torch.nn.Module):
    def __init__(self, width: int, intermediate: int, experts: int, device: torch.device):
        super().__init__()
        generator = torch.Generator(device=device).manual_seed(7)

        def projection(k: int, n: int) -> V41Q4NXLinear:
            trellis = torch.randint(
                -32768, 32768, (k // 16, n // 16, 40),
                dtype=torch.int16, device=device, generator=generator,
            )
            suh = torch.full((k,), 0.02, dtype=torch.float16, device=device)
            svh = torch.full((n,), 0.5, dtype=torch.float16, device=device)
            return V41Q4NXLinear.from_tensors(
                in_features=k, out_features=n, name="routed",
                tensors={
                    "trellis": trellis, "suh": suh, "svh": svh,
                    "q4nx": torch.ones((), dtype=torch.int32, device=device),
                },
            )

        self.experts = torch.nn.ModuleList()
        for _ in range(experts):
            expert = torch.nn.Module()
            expert.gate = projection(width, intermediate)
            expert.up = projection(width, intermediate)
            expert.down = projection(intermediate, width)
            expert.limit = 10.0
            self.experts.append(expert)
        self.router = SimpleNamespace(scale=1.0, normalize=True)
        self._q4nx_exact_decode = False
        self._q4nx_tables = None


def _legacy_routed_q4nx(layer, x, indices, weights):
    """The pre-change staging: full-batch prescale plus collected chunk outputs."""

    tables = layer._q4nx_tables
    op = _runtime_op("exl3_moe_coop")
    prepared = try_prescale(x.contiguous(), bound=tables.input_bound)
    if prepared is None:
        return None
    native_input, scales = prepared
    limit = layer.experts[0].limit
    topk = indices.size(1)
    ordered, order = indices.sort(dim=1)
    weights = weights.gather(1, order)
    width, intermediate = tables.width, tables.intermediate
    outputs = []
    for rows, ids, rw, scale in zip(
        native_input.split(256 // topk), ordered.split(256 // topk),
        weights.split(256 // topk), scales.split(256 // topk), strict=True,
    ):
        capacity = min(256, max(32, 2 * ids.numel()))
        had_g, had_u = rows.new_empty((2, capacity, width)).unbind(0)
        gu_g, gu_u = rows.new_empty((2, capacity, intermediate), dtype=torch.float32).unbind(0)
        act = rows.new_empty((capacity, intermediate))
        down = rows.new_empty((capacity, width), dtype=torch.float32)
        out = rows.new_empty(rows.shape, dtype=torch.float32)
        count = capacity * (intermediate // 128 + 2) + rows.size(0) * (width // 128) + 3
        counters = rows.new_zeros((count,), dtype=torch.int32)
        op(
            rows, ids, rw, -1, -1, width, *tables.pointers, None, None, None, *tables.rates,
            False, False, 0, limit, True, had_g, had_u, gu_g, gu_u, act,
            down, counters, out, q4nx=True, flash_input_scale=scale,
        )
        outputs.append(out)
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs)


def _inputs(tokens: int, width: int, experts: int, topk: int, device: torch.device):
    generator = torch.Generator(device=device).manual_seed(11)
    x = (torch.randn(tokens, width, device=device, generator=generator) * 0.1).bfloat16()
    scores = torch.rand(tokens, experts, device=device, generator=generator)
    indices = scores.sort(dim=1, stable=True).indices[:, :topk].contiguous()
    weights = torch.rand(tokens, topk, device=device, generator=generator) + 0.1
    weights = (weights / weights.sum(1, keepdim=True)).contiguous()
    return x, indices, weights


def _peak_mib(fn) -> float:
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - baseline) / MIB
    del out
    return peak


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--width", type=int, default=2048)
    parser.add_argument("--intermediate", type=int, default=1024)
    parser.add_argument("--experts", type=int, default=8)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 8, 32, 512, 2048, 4096, 8192])
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=10)
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    layer = _Layer(args.width, args.intermediate, args.experts, device).eval()

    for tokens in args.tokens:
        x, indices, weights = _inputs(tokens, args.width, args.experts, args.topk, device)

        def candidate():
            return routed_q4nx(layer, x, indices, weights)

        def baseline():
            return _legacy_routed_q4nx(layer, x, indices, weights)

        # Warm both arms (the first candidate call builds the routing tables).
        eager_candidate = candidate()
        eager_baseline = baseline()
        assert eager_candidate is not None and eager_baseline is not None
        bitwise = torch.equal(eager_candidate, eager_baseline)
        del eager_candidate, eager_baseline

        before_peak = _peak_mib(baseline)
        after_peak = _peak_mib(candidate)
        result = ab(
            baseline, candidate, rounds=args.rounds, iters=args.iters,
            warm_gpu_device=device,
        )
        print(
            f"tokens={tokens:5d}  peak {before_peak:7.1f} -> {after_peak:7.1f} MiB  "
            f"bitwise={bitwise}  {format_result('routed_q4nx', result)}"
        )


if __name__ == "__main__":
    main()
