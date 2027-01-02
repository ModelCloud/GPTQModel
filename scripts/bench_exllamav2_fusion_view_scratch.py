#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare fused-view ExLlamaV2 operands with and without compact staging copies.

The legacy arm mirrors the pre-change Python forward: it makes contiguous
copies of the row-major fused slices before cloning the native descriptor.  The
candidate arm calls the shipped forward, whose descriptor binds the slices
through their row strides.  Both arms run in one process with alternating
order through ``scripts/bench_ab.py``; peak is the Torch allocator peak above
the resident inputs, latency is the alternating A/B median.
"""

from __future__ import annotations

import argparse
import gc
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch

from gptqmodel.nn_modules.qlinear._adapter_output import finish_adapter, finish_awq_output
from gptqmodel.nn_modules.qlinear._numerics import fp32_bias_operand, fp32_epilogue_context
from gptqmodel.nn_modules.qlinear.exllamav2 import ExllamaV2Linear
from gptqmodel.nn_modules.qlinear.exllamav2_awq import AwqExllamaV2Linear
from gptqmodel.quantization.awq.utils.packing_utils import pack_awq
from gptqmodel.utils.exllamav2 import (
    ScratchSpace,
    exllamav2_awq_gemm_half_q_half,
    exllamav2_clone_q_matrix,
    exllamav2_free_q_matrix,
)
from gptqmodel.utils.model import gptqmodel_post_init
from scripts.bench_ab import ab, format_result


_MIB = 1024 * 1024


def _build(kind: str, k: int, n: int, bias: bool):
    device = torch.device("cuda")
    group = 128
    rows_idx = torch.arange(k, device=device, dtype=torch.int32)
    cols_idx = torch.arange(n, device=device, dtype=torch.int32)
    groups = rows_idx // group
    zeros = torch.full((k // group, n), 2, dtype=torch.int32, device=device)
    codes = 1 + ((rows_idx[:, None] + cols_idx[None, :]) % 5)
    scales = torch.full((k // group, n), 0.5, dtype=torch.float16, device=device)
    if kind == "gptq":
        layer = (
            ExllamaV2Linear(
                bits=4,
                group_size=group,
                desc_act=False,
                sym=True,
                in_features=k,
                out_features=n,
                bias=bias,
                register_buffers=True,
            )
            .cuda()
            .eval()
        )
        bit_shifts = torch.arange(8, device=device, dtype=torch.int32) * 4
        with torch.no_grad():
            layer.qweight.copy_(
                (codes.reshape(-1, 8, n) << bit_shifts[None, :, None]).sum(dim=1)
            )
            layer.qzeros.copy_((zeros.reshape(k // group, -1, 8) << bit_shifts).sum(dim=2))
            layer.scales.copy_(scales)
            layer.g_idx.copy_(groups)
            if bias:
                layer.bias.copy_(torch.linspace(-1.0, 1.0, n, dtype=torch.float16, device=device))
        layer = gptqmodel_post_init(layer).eval()
    else:
        layer = (
            AwqExllamaV2Linear(
                bits=4,
                group_size=group,
                desc_act=False,
                sym=True,
                in_features=k,
                out_features=n,
                bias=bias,
                register_buffers=True,
            )
            .cuda()
            .eval()
        )
        qweight, qzeros = pack_awq(codes, zeros, 4)
        with torch.no_grad():
            layer.qweight.copy_(qweight)
            layer.qzeros.copy_(qzeros)
            layer.scales.copy_(scales)
            if bias:
                layer.bias.copy_(torch.linspace(-1.0, 1.0, n, dtype=torch.float16, device=device))
        layer.post_init(ScratchSpace(layer.scratch_space_fixed(), layer.qweight.device))
        layer = layer.eval()

    qweight, qzeros, scale_t = layer.qweight, layer.qzeros, layer.scales
    base_weight = torch.empty((qweight.shape[0], n * 2), dtype=qweight.dtype, device=device)
    base_weight[:, :n].copy_(qweight)
    layer.qweight = base_weight[:, :n]
    base_zeros = torch.empty((qzeros.shape[0], qzeros.shape[1] * 2), dtype=qzeros.dtype, device=device)
    base_zeros[:, : qzeros.shape[1]].copy_(qzeros)
    layer.qzeros = base_zeros[:, : qzeros.shape[1]]
    base_scales = torch.empty((scale_t.shape[0], n * 2), dtype=scale_t.dtype, device=device)
    base_scales[:, :n].copy_(scale_t)
    layer.scales = base_scales[:, :n]
    layer._fusion_native_view = True
    return layer


def _legacy_gptq(layer: ExllamaV2Linear, x: torch.Tensor) -> torch.Tensor:
    x_dtype = x.dtype
    handle = layer._ensure_q_handle()
    tensors = [getattr(layer, name).contiguous() for name in ("qweight", "qzeros", "scales")]
    view = SimpleNamespace(
        qweight=tensors[0],
        qzeros=tensors[1],
        scales=tensors[2],
        q_handle=layer.q_handle,
        q_tensors=getattr(layer, "q_tensors", None),
    )
    handle, temporaries = exllamav2_clone_q_matrix(view, compact=False)
    wide_bias = layer.bias is not None
    try:
        if wide_bias and x.dtype != torch.float16:
            with fp32_epilogue_context(x.device.type):
                out = layer.ext_gemm_half_q_half(
                    x, handle, layer.out_features, False, out_dtype=torch.float32
                )
        else:
            out = layer.ext_gemm_half_q_half(
                x, handle, layer.out_features, False,
                out_dtype=torch.float32 if wide_bias else None,
            )
    finally:
        exllamav2_free_q_matrix(handle)
        del temporaries
    if layer.bias is not None:
        bias = layer.bias
        if bias.device != out.device or bias.dtype not in (
            torch.float16, torch.bfloat16, torch.float32
        ):
            bias = bias.to(device=out.device, dtype=torch.float32)
        if torch.is_grad_enabled() and (
            x.requires_grad or bias.requires_grad or out.requires_grad
        ):
            out = out.float() + bias
        else:
            out.add_(bias)
    return finish_adapter(x, out, layer.adapter, output_dtype=x_dtype)


def _legacy_awq(layer: AwqExllamaV2Linear, x: torch.Tensor) -> torch.Tensor:
    if layer.input_rows(x) == 0:
        return layer.empty_linear_output(x)
    layer._ensure_q_handle()
    input_dtype = x.dtype
    out_shape = x.shape[:-1] + (layer.out_features,)
    x = x.reshape(-1, x.shape[-1]).contiguous()
    adapter_x = x
    wide_bias = layer.bias is not None
    out = torch.empty(
        (x.shape[0], layer.out_features),
        dtype=torch.float32 if wide_bias else x.dtype,
        device=x.device,
    )
    tensors = [getattr(layer, name).contiguous() for name in ("qweight", "qzeros", "scales")]
    view = SimpleNamespace(
        qweight=tensors[0],
        qzeros=tensors[1],
        scales=tensors[2],
        q_handle=layer.q_handle,
        q_tensors=getattr(layer, "q_tensors", None),
    )
    handle, temporaries = exllamav2_clone_q_matrix(view, awq=True, compact=False)
    try:
        exllamav2_awq_gemm_half_q_half(x, handle, out, False)
    finally:
        exllamav2_free_q_matrix(handle, awq=True)
        del temporaries
    if layer.bias is not None:
        bias = fp32_bias_operand(layer.bias, out.device)
        if (
            torch.promote_types(out.dtype, bias.dtype) != out.dtype
            or (torch.is_grad_enabled() and (
                x.requires_grad or bias.requires_grad or out.requires_grad
            ))
        ):
            out = out + bias
        else:
            out.add_(bias)
    return finish_awq_output(adapter_x, out, layer.adapter, input_dtype).view(out_shape)


def _peak_mib(fn) -> float:
    with torch.inference_mode():
        fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    with torch.inference_mode():
        out = fn()
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - base) / _MIB
    del out
    return peak


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--in-features", type=int, default=4096)
    parser.add_argument("--out-features", type=int, default=11008)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 4, 16, 64, 512, 2048])
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--bias", action="store_true")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        print("no CUDA device visible")
        return 1
    results = []
    for kind in ("gptq", "awq"):
        layer = _build(kind, args.in_features, args.out_features, args.bias)
        legacy = _legacy_gptq if kind == "gptq" else _legacy_awq
        for rows in args.rows:
            x = torch.randn(
                (rows, args.in_features), dtype=torch.float16, device="cuda"
            )
            with torch.inference_mode():
                before = legacy(layer, x)
                after = layer(x)
            assert torch.equal(before, after), f"{kind} M={rows} outputs differ"
            legacy_call = partial(legacy, layer, x)
            candidate_call = partial(layer, x)
            legacy_peak = _peak_mib(legacy_call)
            candidate_peak = _peak_mib(candidate_call)
            iters = 20 if rows <= 512 else 10
            warmup = args.warmup if rows <= 512 else 1
            result = ab(
                legacy_call,
                candidate_call,
                rounds=args.rounds,
                iters=iters,
                warmup=warmup,
                warm_gpu_seconds=1.0,
            )
            print(
                f"{kind:4} M={rows:4}  peak {legacy_peak:7.2f} -> {candidate_peak:7.2f} MiB  "
                + format_result("", result).strip()
            )
            results.append(
                {
                    "kind": kind,
                    "rows": rows,
                    "legacy_peak_mib": round(legacy_peak, 2),
                    "candidate_peak_mib": round(candidate_peak, 2),
                    "legacy_ms": round(result.baseline.median, 4),
                    "candidate_ms": round(result.candidate.median, 4),
                    "speedup": round(result.speedup, 3),
                    "noise_floor": round(result.noise_floor, 3),
                    "verdict": result.verdict(),
                }
            )
            del x, before, after
            torch.cuda.empty_cache()
        del layer
        torch.cuda.empty_cache()
    if args.json is not None:
        args.json.write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
