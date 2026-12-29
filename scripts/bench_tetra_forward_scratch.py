#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure Tetra and LLVQ portable-forward transient VRAM and latency.

Run from the repository root:

    python -m scripts.bench_tetra_forward_scratch --device cuda:0

Both arms run in one process. The legacy arm performs the old full-width
``to(torch.float32)`` activation copy, retains the tile output list through the
FP32 concatenation, and allocates separate tail and bias outputs. The candidate
arm is the shipped ``TetraLinear.forward``; ``LLVQLinear`` shares it. Peak
memory is the CUDA allocator peak above the already-allocated inputs and
packed buffers; latency uses the alternating protocol from
``scripts/bench_ab.py``. Outputs are checked bitwise before timing.
"""

from __future__ import annotations

import argparse

import torch

from gptqmodel.nn_modules.qlinear._numerics import fp32_epilogue_context
from gptqmodel.nn_modules.qlinear.tetra_torch import DIM, TetraLinear
from gptqmodel.utils.backend import BACKEND
from scripts.bench_ab import ab


_MIB = 1024 * 1024
_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def _legacy_forward(module: TetraLinear, x: torch.Tensor) -> torch.Tensor:
    """The pre-change portable forward, kept as the A/B baseline arm."""

    if module.input_rows(x) == 0:
        return module.empty_linear_output(x)
    dtype = x.dtype
    with fp32_epilogue_context(x.device.type):
        x_rot = module._rotate_activations(x.to(torch.float32))
        if module.nblocks:
            x_main = x_rot[..., : module.nblocks * DIM]
            tile_rows = module._decode_tile_rows()
            if tile_rows >= module.out_features:
                out = torch.nn.functional.linear(x_main, module._decode_weights())
            else:
                tiles = []
                for start in range(0, module.out_features, tile_rows):
                    end = min(start + tile_rows, module.out_features)
                    weight = module._decode_rows(start, end)
                    tiles.append(torch.nn.functional.linear(x_main, weight))
                    del weight
                out = torch.cat(tiles, dim=-1)
        else:
            out = torch.zeros(
                (*x_rot.shape[:-1], module.out_features),
                dtype=torch.float32,
                device=x.device,
            )
        if module.tail_len:
            out = out + torch.nn.functional.linear(x_rot[..., module.nblocks * DIM :], module.tail.float())
        if module.bias is not None:
            out = out + module.bias.float()
    if module.adapter is not None:
        out = module.adapter.apply(x=x, out=out)
    return out.to(dtype)


def _build(in_features: int, out_features: int, *, bias: bool, device: torch.device):
    torch.manual_seed(0)
    module = TetraLinear(
        bits=2,
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        register_buffers=True,
        backend=BACKEND.TETRA_TORCH,
    ).to(device)
    with torch.no_grad():
        module.codes.random_(0, 256)
        module.row_scales.fill_(0.5)
        module.gain_centroids.fill_(1.0)
        module.rotation_signs.copy_(torch.where(torch.rand(in_features, device=device) > 0.5, 1.0, -1.0))
        module.rotation_small.copy_(torch.eye(module.rotation_k, device=device))
        if bias:
            module.bias.uniform_(-1.0, 1.0)
    return module.eval()


def _peak_bytes(fn) -> int:
    fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    output = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del output
    torch.cuda.empty_cache()
    return peak


def _run(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device required for the peak-allocation measurements")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    dtype = _DTYPES[args.dtype]
    module = _build(args.in_features, args.out_features, bias=args.bias, device=device)
    print(
        f"device={device} class={type(module).__name__} "
        f"shape={args.out_features}x{args.in_features} dtype={args.dtype}"
    )
    print(
        f"{'rows':>6} {'peak_before_MiB':>16} {'peak_after_MiB':>15} "
        f"{'delta_MiB':>10} {'median_before_ms':>18} {'median_after_ms':>17} "
        f"{'speedup':>8} {'noise_floor':>11} {'verdict':>13}"
    )
    for rows in args.rows:
        inputs = torch.randn(rows, args.in_features, device=device, dtype=dtype)
        with torch.inference_mode():
            expected = _legacy_forward(module, inputs)
            actual = module(inputs)
        if not torch.equal(expected, actual):
            raise SystemExit(f"rows={rows}: candidate output differs from baseline")
        del expected, actual
        torch.cuda.empty_cache()

        before = _peak_bytes(lambda: _legacy_forward(module, inputs))
        after = _peak_bytes(lambda: module(inputs))
        result = ab(
            lambda: _legacy_forward(module, inputs),
            lambda: module(inputs),
            rounds=args.rounds,
            iters=args.iters,
            warmup=args.warmup,
            warm_gpu_seconds=args.warm_gpu_seconds,
            sync=torch.cuda.synchronize,
        )
        print(
            f"{rows:6d} {before / _MIB:16.1f} {after / _MIB:15.1f} "
            f"{(before - after) / _MIB:10.1f} "
            f"{result.baseline.median:18.3f} {result.candidate.median:17.3f} "
            f"{result.speedup:8.2f} {result.noise_floor * 100:10.1f}% "
            f"{result.verdict():>13}"
        )
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--in-features", type=int, default=4096)
    parser.add_argument("--out-features", type=int, default=4096)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 16, 512, 2048, 8192])
    parser.add_argument("--dtype", choices=sorted(_DTYPES), default="float16")
    parser.add_argument("--bias", action="store_true")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--warm-gpu-seconds", type=float, default=1.0)
    _run(parser.parse_args())


if __name__ == "__main__":
    main()
