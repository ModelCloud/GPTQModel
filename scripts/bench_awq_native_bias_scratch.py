#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure peak transient memory and latency for the native AWQ bias epilogue.

The baseline arm reproduces the pre-change host epilogue in the same process:
the kernel writes an FP32 output plane, the host adds the stored bias and
allocates a second activation-dtype plane for the cast.  The candidate arm
passes the bias into the kernel, which adds it to the FP32 reduction before
the single output rounding and writes only the visible output plane.

Peak is the ``torch.cuda.max_memory_allocated`` delta over the resident
packed module and input.  Latency uses the alternating ``scripts/bench_ab.py``
protocol.

Usage:
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \\
        scripts/bench_awq_native_bias_scratch.py --rounds 8 --iters 20
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


try:
    from scripts.bench_ab import ab, format_result, self_check
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.bench_ab import ab, format_result, self_check

from gptqmodel.nn_modules.qlinear.gemv_awq import AwqGEMVLinear
from gptqmodel.nn_modules.qlinear.gemv_fast_awq import (
    AwqGEMVFastLinear,
    pack_intweight,
)
from gptqmodel.quantization.awq.utils.packing_utils import pack_awq_columns
from gptqmodel.utils.awq import (
    awq_fast_gemm_forward_prefill,
    awq_fast_gemv_forward_decode,
    awq_gemmv2_forward,
    awq_gemv_forward,
)
from gptqmodel.utils.gemv import calculate_zeros_width


MIB = 1024 * 1024
GROUP_SIZE = 128


def _peak_mib(fn, *, warmups=3):
    with torch.inference_mode():
        for _ in range(warmups):
            fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    with torch.inference_mode():
        fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - baseline) / MIB


def _gemv_fast_buffers(in_features: int, out_features: int, seed: int = 0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    groups = in_features // GROUP_SIZE
    zeros_width = calculate_zeros_width(in_features, GROUP_SIZE, 8)
    codes = torch.randint(
        0, 16, (out_features, in_features), generator=generator, dtype=torch.int32
    )
    scales = (
        torch.rand(groups, out_features, generator=generator, dtype=torch.float32)
        * 0.5
        + 0.75
    ).half()
    zeros = torch.randint(
        0, 16, (groups, out_features), generator=generator, dtype=torch.int32
    )
    offsets = (-scales.float() * zeros.float()).half()
    qscales = torch.zeros((out_features, zeros_width * 8), dtype=torch.float16)
    qscales[:, :groups] = scales.T
    qzeros = torch.zeros((out_features, zeros_width * 8), dtype=torch.float16)
    qzeros[:, :groups] = offsets.T
    qweight = pack_intweight(codes.contiguous(), interleave=4, kstride=64)
    return codes, scales, offsets, qweight, qscales.T.contiguous(), qzeros.T.contiguous()


def _gemv_buffers(in_features: int, out_features: int, seed: int = 0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    groups = in_features // GROUP_SIZE
    zeros_width = calculate_zeros_width(in_features, GROUP_SIZE, 8)
    codes = torch.randint(
        0, 16, (out_features, in_features), generator=generator, dtype=torch.int32
    )
    scales = (
        torch.rand(out_features, groups, generator=generator, dtype=torch.float32)
        * 0.5
        + 0.75
    ).half()
    zeros = torch.randint(
        0, 16, (out_features, groups), generator=generator, dtype=torch.int32
    )
    qweight = pack_awq_columns(codes, 4)
    qscales = torch.zeros((out_features, zeros_width * 8), dtype=torch.float16)
    qscales[:, :groups] = scales
    padded_zeros = torch.zeros((out_features, zeros_width * 8), dtype=torch.int32)
    padded_zeros[:, :groups] = zeros
    qzeros = pack_awq_columns(padded_zeros, 4)
    return codes, scales, zeros, qweight, qscales, qzeros


def _gemv_fast_module(in_features, out_features, bias_dtype, seed=0):
    codes, scales, offsets, qweight, qscales, qzeros = _gemv_fast_buffers(
        in_features, out_features, seed
    )
    module = AwqGEMVFastLinear(
        bits=4,
        group_size=GROUP_SIZE,
        sym=False,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        pack_dtype=torch.int16,
        register_buffers=True,
    ).cuda().eval()
    module.qweight.copy_(qweight)
    module.scales.copy_(qscales)
    module.qzeros.copy_(qzeros)
    generator = torch.Generator(device="cuda").manual_seed(seed + 7)
    module.bias = torch.randn(
        out_features, generator=generator, device="cuda", dtype=bias_dtype
    )
    return module, codes, scales, offsets


def _gemv_module(in_features, out_features, bias_dtype, seed=0):
    codes, scales, zeros, qweight, qscales, qzeros = _gemv_buffers(
        in_features, out_features, seed
    )
    module = AwqGEMVLinear(
        bits=4,
        group_size=GROUP_SIZE,
        sym=False,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        register_buffers=True,
    ).cuda().eval()
    module.qweight.copy_(qweight)
    module.scales.copy_(qscales)
    module.qzeros.copy_(qzeros)
    generator = torch.Generator(device="cuda").manual_seed(seed + 11)
    module.bias = torch.randn(
        out_features, generator=generator, device="cuda", dtype=bias_dtype
    )
    return module, codes, scales, zeros


def _legacy_gemv_fast_forward(module, x):
    """The pre-change host bias epilogue for one GEMV_FAST module."""

    inputs = x
    input_dtype = inputs.dtype
    if input_dtype != torch.float16:
        inputs = inputs.to(dtype=torch.float16)
    if not inputs.is_contiguous():
        inputs = inputs.contiguous()
    zeros = module._runtime_zeros().contiguous()
    scales = module.scales.contiguous()
    wide_bias = module.bias is not None
    if inputs.dim() == 3 and inputs.shape[0] < 8 and inputs.shape[1] == 1:
        out = awq_fast_gemv_forward_decode(
            inputs,
            module.qweight,
            scales,
            zeros,
            inputs.numel() // inputs.shape[-1],
            module.out_features,
            module.in_features,
            module.group_size,
            fp32_output=wide_bias,
        )
    else:
        out = awq_fast_gemm_forward_prefill(
            inputs,
            module.qweight,
            scales,
            zeros,
            fp32_output=wide_bias,
        )
    if module.bias is not None:
        out.add_(module.bias)
    return out.to(dtype=input_dtype)


def _legacy_gemv_forward(module, x):
    """The pre-change host bias epilogue for one legacy GEMV module."""

    out_shape = x.shape[:-1] + (module.out_features,)
    inputs = x.reshape(-1, x.shape[-1])
    if not inputs.is_contiguous():
        inputs = inputs.contiguous()
    input_dtype = inputs.dtype
    if input_dtype != torch.float16:
        inputs = inputs.half()
    wide_bias = module.bias is not None
    if inputs.shape[0] > 8:
        out = awq_gemmv2_forward(
            inputs,
            module.qweight,
            module.scales,
            module.qzeros,
            module.group_size,
            module.split_k_iters,
            fp32_output=wide_bias,
        )
    else:
        out = awq_gemv_forward(
            inputs,
            module.qweight,
            module.scales,
            module.qzeros,
            module.group_size,
            fp32_output=wide_bias,
        )
    if module.bias is not None:
        out.add_(module.bias)
    return out.to(dtype=input_dtype).reshape(out_shape)


def _oracle_gemv_fast(x, codes, scales, offsets, bias):
    group_index = torch.arange(codes.shape[1]) // GROUP_SIZE
    weight = codes.double() * scales.double()[group_index].T + offsets.double()[group_index].T
    result = x.detach().float().cpu().double() @ weight.T
    return result + bias.detach().cpu().double()


def _oracle_gemv(x, codes, scales, zeros, bias):
    group_index = torch.arange(codes.shape[1]) // GROUP_SIZE
    scale = scales.double()[:, group_index]
    weight = codes.double() * scale - zeros.double()[:, group_index] * scale
    result = x.detach().float().cpu().double() @ weight.T
    return result + bias.detach().cpu().double()


def _rel_error(actual, oracle):
    actual64 = actual.detach().float().cpu().double()
    numerator = (actual64 - oracle).norm()
    denominator = oracle.norm()
    if denominator == 0:
        return numerator.item()
    return (numerator / denominator).item()


def _measure_case(label, module, x, baseline, candidate, oracle, rounds, iters):
    with torch.inference_mode():
        base_out = baseline()
        cand_out = candidate()
    if not torch.equal(base_out, cand_out):
        relative = (cand_out.float() - base_out.float()).norm() / base_out.float().norm()
        parity = f"rel {relative.item():.2e}"
    else:
        parity = "bitwise"
    oracle_error = _rel_error(cand_out, oracle)

    base_peak = _peak_mib(baseline)
    cand_peak = _peak_mib(candidate)

    result = ab(
        baseline,
        candidate,
        rounds=rounds,
        iters=iters,
        warmup=5,
        warm_gpu_seconds=1.5,
    )
    print(
        f"{label:34s} peak {base_peak:8.2f} -> {cand_peak:8.2f} MiB "
        f"({cand_peak / max(base_peak, 1e-9):5.2f}x)  "
        f"{format_result('', result).strip()}  parity {parity}  "
        f"fp64 rel {oracle_error:.2e}"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args(argv)

    if args.self_check:
        device = torch.device("cuda", torch.cuda.current_device())
        a = torch.randn(2048, 2048, dtype=torch.float16, device=device)
        b = torch.randn(2048, 2048, dtype=torch.float16, device=device)
        result = self_check(lambda: a @ b)
        print(format_result("A/A control", result))
        return 0 if not result.is_effect else 1

    in_features, out_features = 4096, 11008
    cases = []

    for rows in (512, 2048):
        for bias_dtype in (torch.float16, torch.float32):
            module, codes, scales, offsets = _gemv_fast_module(
                in_features, out_features, bias_dtype, seed=rows
            )
            x = torch.randn(rows, in_features, device="cuda", dtype=torch.float16)
            oracle = _oracle_gemv_fast(x, codes, scales, offsets, module.bias)
            cases.append(
                (
                    f"GEMV_FAST prefill M={rows} bias={bias_dtype}",
                    module,
                    x,
                    lambda m=module, t=x: _legacy_gemv_fast_forward(m, t),
                    lambda m=module, t=x: m(t),
                    oracle,
                )
            )

    for batch in (1, 4):
        module, codes, scales, offsets = _gemv_fast_module(
            in_features, out_features, torch.float16, seed=batch
        )
        x = torch.randn(batch, 1, in_features, device="cuda", dtype=torch.float16)
        oracle = _oracle_gemv_fast(
            x.reshape(batch, in_features), codes, scales, offsets, module.bias
        ).reshape(batch, 1, out_features)
        cases.append(
            (
                f"GEMV_FAST decode M={batch} bias=fp16",
                module,
                x,
                lambda m=module, t=x: _legacy_gemv_fast_forward(m, t),
                lambda m=module, t=x: m(t),
                oracle,
            )
        )

    for rows in (512, 2048):
        for bias_dtype in (torch.float16, torch.float32):
            module, codes, scales, zeros = _gemv_module(
                in_features, out_features, bias_dtype, seed=rows
            )
            x = torch.randn(rows, in_features, device="cuda", dtype=torch.float16)
            oracle = _oracle_gemv(x, codes, scales, zeros, module.bias)
            cases.append(
                (
                    f"GEMV prefill M={rows} bias={bias_dtype}",
                    module,
                    x,
                    lambda m=module, t=x: _legacy_gemv_forward(m, t),
                    lambda m=module, t=x: m(t),
                    oracle,
                )
            )

    for batch in (1, 4):
        module, codes, scales, zeros = _gemv_module(
            in_features, out_features, torch.float16, seed=batch
        )
        x = torch.randn(batch, in_features, device="cuda", dtype=torch.float16)
        oracle = _oracle_gemv(x, codes, scales, zeros, module.bias)
        cases.append(
            (
                f"GEMV decode M={batch} bias=fp16",
                module,
                x,
                lambda m=module, t=x: _legacy_gemv_forward(m, t),
                lambda m=module, t=x: m(t),
                oracle,
            )
        )

    print(
        "GPU:",
        torch.cuda.get_device_name(0),
        "capability",
        torch.cuda.get_device_capability(0),
    )
    for label, module, x, baseline, candidate, oracle in cases:
        _measure_case(
            label, module, x, baseline, candidate, oracle, args.rounds, args.iters
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
