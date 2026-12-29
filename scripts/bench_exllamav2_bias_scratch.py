#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure ExLlamaV2 GPTQ/AWQ biased-forward scratch and latency.

Run from the repository root:

    python -m scripts.bench_exllamav2_bias_scratch

The legacy arm reproduces the pre-change epilogue: the native kernel returns
an FP32 output and the bias add allocates a second full-width FP32 plane. The
candidate arm folds the bias into the call-local output. Both arms run in one
process and share the same layer handle; latency uses the alternating protocol
from ``scripts/bench_ab.py``.
"""

from __future__ import annotations

import argparse
import gc

import torch

from gptqmodel.nn_modules.qlinear._numerics import fp32_bias_operand, fp32_epilogue_context
from gptqmodel.nn_modules.qlinear.exllamav2 import ExllamaV2Linear
from gptqmodel.nn_modules.qlinear.exllamav2_awq import AwqExllamaV2Linear
from gptqmodel.quantization.awq.utils.packing_utils import pack_awq
from gptqmodel.utils.exllamav2 import (
    ScratchSpace,
    exllamav2_awq_gemm_half_q_half,
)
from gptqmodel.utils.model import gptqmodel_post_init
from scripts.bench_ab import ab, format_result


_MIB = 1024 * 1024


def _peak_bytes(fn) -> int:
    with torch.inference_mode():
        fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    with torch.inference_mode():
        output = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del output
    return peak


def _build(kind: str, k: int, n: int):
    group = 128
    if kind == "gptq":
        layer = ExllamaV2Linear(
            bits=4,
            group_size=group,
            desc_act=False,
            sym=True,
            in_features=k,
            out_features=n,
            bias=True,
            register_buffers=True,
        ).cuda().eval()
        with torch.no_grad():
            layer.qweight.fill_(0x88888888 - 2**32)
            layer.qzeros.zero_()
            layer.scales.fill_(0.5)
            layer.g_idx.zero_()
            layer.bias.copy_(
                torch.linspace(-1.0, 1.0, n, dtype=torch.float16, device="cuda")
            )
        return gptqmodel_post_init(layer).eval()

    layer = AwqExllamaV2Linear(
        bits=4,
        group_size=group,
        desc_act=False,
        sym=True,
        in_features=k,
        out_features=n,
        bias=True,
        register_buffers=True,
    ).cuda().eval()
    codes = torch.full((k, n), 8, dtype=torch.int32, device="cuda")
    zeros = torch.zeros((k // group, n), dtype=torch.int32, device="cuda")
    qweight, qzeros = pack_awq(codes, zeros, 4)
    with torch.no_grad():
        layer.qweight.copy_(qweight)
        layer.qzeros.copy_(qzeros)
        layer.scales.fill_(0.5)
        layer.bias.copy_(torch.linspace(-1.0, 1.0, n, dtype=torch.float16, device="cuda"))
    layer.post_init(ScratchSpace(layer.scratch_space_fixed(), layer.qweight.device))
    return layer.eval()


def _legacy_gptq(layer: ExllamaV2Linear, x: torch.Tensor) -> torch.Tensor:
    x_dtype = x.dtype
    handle = layer._ensure_q_handle()
    wide_bias = layer.bias is not None
    if wide_bias and x.dtype != torch.float16:
        with fp32_epilogue_context(x.device.type):
            out = layer.ext_gemm_half_q_half(
                x, handle, layer.out_features, False, out_dtype=torch.float32
            )
    else:
        out = layer.ext_gemm_half_q_half(
            x,
            handle,
            layer.out_features,
            False,
            out_dtype=torch.float32 if wide_bias else None,
        )
    if layer.bias is not None:
        bias = layer.bias
        if bias.device != out.device or bias.dtype not in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
        ):
            bias = bias.to(device=out.device, dtype=torch.float32)
        out = out.float() + bias
    return out.to(dtype=x_dtype)


def _legacy_awq(layer: AwqExllamaV2Linear, x: torch.Tensor) -> torch.Tensor:
    layer._ensure_q_handle()
    input_dtype = x.dtype
    out_shape = x.shape[:-1] + (layer.out_features,)
    x = x.reshape(-1, x.shape[-1]).contiguous()
    wide_bias = layer.bias is not None
    out = torch.empty(
        (x.shape[0], layer.out_features),
        dtype=torch.float32 if wide_bias else x.dtype,
        device=x.device,
    )
    exllamav2_awq_gemm_half_q_half(x, layer.q_handle, out, False)
    if layer.bias is not None:
        out = out + fp32_bias_operand(layer.bias, out.device)
    if out.dtype != input_dtype:
        out = out.to(dtype=input_dtype)
    return out.view(out_shape)


def _run(kind: str, m: int, k: int, n: int, rounds: int, iters: int, warmup: int):
    layer = _build(kind, k, n)
    x = torch.randn((m, k), dtype=torch.float16, device="cuda")
    legacy = _legacy_gptq if kind == "gptq" else _legacy_awq
    with torch.inference_mode():
        before = legacy(layer, x)
        after = layer(x)
    assert torch.equal(before, after), f"{kind} legacy and candidate outputs differ"

    legacy_peak = _peak_bytes(lambda: legacy(layer, x))
    candidate_peak = _peak_bytes(lambda: layer(x))
    print(
        f"{kind.upper()} biased {m}x{k}->{n} FP16: "
        f"before {legacy_peak / _MIB:.1f} MiB, after {candidate_peak / _MIB:.1f} MiB"
    )
    result = ab(
        lambda: legacy(layer, x),
        lambda: layer(x),
        rounds=rounds,
        iters=iters,
        warmup=warmup,
        warm_gpu_seconds=0.0,
    )
    print(format_result(f"{kind.upper()} biased latency", result))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--in-features", type=int, default=256)
    parser.add_argument("--out-features", type=int, default=8192)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()
    for kind in ("gptq", "awq"):
        _run(
            kind,
            args.rows,
            args.in_features,
            args.out_features,
            args.rounds,
            args.iters,
            args.warmup,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
