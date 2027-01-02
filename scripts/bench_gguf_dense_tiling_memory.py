#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure GGUF dense-fallback tiling peak memory and A/B latency.

The candidate arm is the shipped ``GGUFTorchLinear`` / ``GGUFCudaKernel``
dense fallback.  The baseline arm is a test subclass of the same module that
only disables ``_can_tile_dense``, restoring the full-plane
dequantize-then-matmul path on the same commit.  Latency is interleaved by
``scripts/bench_ab.py`` and reports its measured noise floor.

Examples:
    CUDA_VISIBLE_DEVICES=0 /root/venv/bin/python \
        scripts/bench_gguf_dense_tiling_memory.py --mode torch \
        --dtype bfloat16 --in-features 4096 --out-features 4096 --rows 512
    CUDA_VISIBLE_DEVICES=0 /root/venv/bin/python \
        scripts/bench_gguf_dense_tiling_memory.py --mode cuda-exact-bias \
        --in-features 2048 --out-features 8192 --rows 2048
    /root/venv/bin/python scripts/bench_gguf_dense_tiling_memory.py \
        --mode torch --device cpu --threads 4 --dtype float32 \
        --in-features 4096 --out-features 4096 --rows 128
"""

from __future__ import annotations

import argparse
import gc
import json

import torch
from bench_ab import ab, format_result, self_check

from gptqmodel.nn_modules.qlinear.gguf import GGUFTorchLinear
from gptqmodel.nn_modules.qlinear.gguf_cpp import GGUFCppKernel, GGUFCudaKernel


MIB = 1024 * 1024
_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


class _FullPlaneGGUFTorchLinear(GGUFTorchLinear):
    TRAITS = GGUFTorchLinear.TRAITS
    SUPPORTS = GGUFTorchLinear.SUPPORTS
    CONSTRAINTS = GGUFTorchLinear.CONSTRAINTS

    def _can_tile_dense(self, *args, **kwargs):
        return False


class _FullPlaneGGUFCppKernel(GGUFCppKernel):
    TRAITS = GGUFCppKernel.TRAITS
    SUPPORTS = GGUFCppKernel.SUPPORTS
    CONSTRAINTS = GGUFCppKernel.CONSTRAINTS

    def _can_tile_dense(self, *args, **kwargs):
        return False


class _FullPlaneGGUFCudaKernel(GGUFCudaKernel):
    TRAITS = GGUFCudaKernel.TRAITS
    SUPPORTS = GGUFCudaKernel.SUPPORTS
    CONSTRAINTS = GGUFCudaKernel.CONSTRAINTS

    def _can_tile_dense(self, *args, **kwargs):
        return False


_PAIRS = {
    "torch": (GGUFTorchLinear, _FullPlaneGGUFTorchLinear),
    "cuda-exact-bias": (GGUFCudaKernel, _FullPlaneGGUFCudaKernel),
    "cpp-exact": (GGUFCppKernel, _FullPlaneGGUFCppKernel),
}


def _valid_qweight(
    bits: str, out_features: int, in_features: int, *, seed: int = 2026
) -> torch.Tensor:
    template = GGUFTorchLinear(
        bits=bits,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        register_buffers=True,
    )
    generator = torch.Generator().manual_seed(seed)
    qweight = torch.randint(
        0, 256, template.qweight.shape, generator=generator, dtype=torch.uint8
    )
    type_size = template.gguf_type_size
    blocks = qweight.view(out_features, -1, type_size)
    scale = torch.tensor([0.01], dtype=torch.float16).view(torch.uint8)
    qtype = template.gguf_tensor_qtype
    if qtype in {"Q4_0", "Q8_0", "Q2_0", "Q1_0", "Q1_0_g128"}:
        blocks[..., :2] = scale
    elif qtype in {"Q4_K", "Q5_K"}:
        blocks[..., :2] = scale
        blocks[..., 2:4] = scale
    elif qtype == "Q6_K":
        blocks[..., 208:210] = scale
    return qweight


def _build_pair(args, *, device: torch.device, dtype: torch.dtype, bias: bool):
    cls, baseline_cls = _PAIRS[args.mode]
    kwargs = {"exact_matmul": True} if args.mode == "cpp-exact" else {}
    if args.mode == "cuda-exact-bias":
        bias = True
    qweight = _valid_qweight(args.bits, args.out_features, args.in_features)
    modules = []
    for module_cls in (baseline_cls, cls):
        module = module_cls(
            bits=args.bits,
            group_size=-1,
            sym=True,
            desc_act=False,
            in_features=args.in_features,
            out_features=args.out_features,
            bias=bias,
            register_buffers=True,
            **kwargs,
        ).eval()
        module.qweight.copy_(qweight)
        if bias:
            generator = torch.Generator().manual_seed(7)
            module.bias.copy_(
                torch.randn(
                    args.out_features, generator=generator, dtype=torch.float32
                )
                * 0.01
            )
        module = module.to(device)
        modules.append(module)
    generator = torch.Generator(device=device).manual_seed(11)
    x = torch.randn(
        args.rows,
        args.in_features,
        dtype=dtype,
        device=device,
        generator=generator,
    )
    return modules[0], modules[1], x


def _gpu_peak(fn) -> float:
    for _ in range(2):
        out = fn()
        del out
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del out
    torch.cuda.empty_cache()
    return peak / MIB


def _cpu_peak(fn) -> float:
    for _ in range(2):
        out = fn()
        del out
    gc.collect()
    with torch.profiler.profile(profile_memory=True) as prof:
        out = fn()
        del out
    events = []
    for event in prof.events():
        value = getattr(event, "self_cpu_memory_usage", 0)
        if value:
            events.append((event.time_range.start, event.time_range.end, value))
    events.sort(key=lambda item: (item[0], item[1]))
    current = peak = 0
    for _start, _end, value in events:
        current += value
        peak = max(peak, current)
    return peak / MIB


def _run(args: argparse.Namespace) -> dict:
    device = torch.device(args.device)
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    dtype = _DTYPES[args.dtype]
    baseline, candidate, x = _build_pair(
        args, device=device, dtype=dtype, bias=args.bias
    )

    def make_call(module):
        def call():
            with torch.inference_mode():
                return module(x)

        return call

    base_fn = make_call(baseline)
    cand_fn = make_call(candidate)
    if device.type == "cuda":
        sync = torch.cuda.synchronize
    else:
        def sync():
            return None
    result = ab(
        base_fn,
        cand_fn,
        rounds=args.rounds,
        iters=args.iters,
        warmup=args.warmup,
        warm_gpu_seconds=args.warm_gpu if device.type == "cuda" else 0.0,
        warm_gpu_device=device,
        sync=sync,
    )
    if device.type == "cuda":
        peak_base = _gpu_peak(base_fn)
        peak_cand = _gpu_peak(cand_fn)
    else:
        peak_base = _cpu_peak(base_fn)
        peak_cand = _cpu_peak(cand_fn)
    return {
        "mode": args.mode,
        "device": str(device),
        "bits": args.bits,
        "dtype": args.dtype,
        "bias": bool(args.bias or args.mode == "cuda-exact-bias"),
        "rows": args.rows,
        "in_features": args.in_features,
        "out_features": args.out_features,
        "peak_before_mib": peak_base,
        "peak_after_mib": peak_cand,
        "median_before_ms": result.baseline.median,
        "median_after_ms": result.candidate.median,
        "speedup": result.speedup,
        "noise_floor_pct": result.noise_floor * 100.0,
        "verdict": result.verdict(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--mode",
        choices=sorted(_PAIRS),
        required=True,
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--bits", default="q8_0")
    parser.add_argument(
        "--dtype",
        choices=sorted(_DTYPES),
        default="bfloat16",
    )
    parser.add_argument("--in-features", type=int, default=4096)
    parser.add_argument("--out-features", type=int, default=4096)
    parser.add_argument("--rows", type=int, default=512)
    parser.add_argument("--bias", action="store_true")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--warm-gpu", type=float, default=1.5)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args(argv)

    if args.self_check:
        result = self_check(
            lambda: None,
            rounds=max(4, args.rounds),
            iters=max(1, args.iters),
            warmup=args.warmup,
            warm_gpu_seconds=0.0,
        )
        print(format_result("self-check", result))
        return 0

    print(json.dumps(_run(args), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
