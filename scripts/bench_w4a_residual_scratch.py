#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare residual W4A stream and packed-weight scratch before and after.

The baseline arms reproduce the pre-change implementation in one process:
full-layer E4M3 weight staging, the out-of-place MLP product, full-plane
RMSNorm and final-norm products, and full-plane token rescaling/decoding.
The candidate arms call the shipped helpers, which consume packed INT4 words
directly or bound the remaining planes to row chunks.  Peak CUDA memory is
``torch.cuda.max_memory_allocated`` above the caller's operands; latency uses
the alternating protocol in ``scripts/bench_ab.py``.

Usage:
    CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_w4a_residual_scratch.py --rounds 8 --iters 10
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch


try:
    from scripts.bench_ab import ab, format_result
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.bench_ab import ab, format_result

from gptqmodel.nn_modules.qlinear.w4a_activation import pack_activation
from gptqmodel.nn_modules.qlinear.w4a_cuda import fp8_linear
from gptqmodel.nn_modules.qlinear.w4a_floatx import W4AFP8Linear
from gptqmodel.nn_modules.qlinear.w4a_llama_stream import (
    _boundary_policy,
    _decode,
    _final_norm_forward,
    _headroom_scale,
    _mlp_forward,
    _norm_forward,
    _projections,
    pack_boundary,
)


MIB = 1024 * 1024


def _peak_mib(fn):
    with torch.inference_mode():
        out = fn()
        del out
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        out = fn()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - baseline
        del out
    return peak / MIB


def _bits_equal(left, right):
    if isinstance(left, tuple):
        return len(left) == len(right) and all(_bits_equal(a, b) for a, b in zip(left, right))
    if left.dtype != right.dtype or left.shape != right.shape:
        return False
    if left.dtype.is_floating_point:
        int_dtype = {1: torch.uint8, 2: torch.int16, 4: torch.int32}[left.element_size()]
        return torch.equal(left.contiguous().view(int_dtype), right.contiguous().view(int_dtype))
    return torch.equal(left, right)


def _report(name, baseline, candidate, rounds, iters):
    with torch.inference_mode():
        expected = baseline()
        actual = candidate()
        if not _bits_equal(expected, actual):
            raise AssertionError(f"{name}: candidate output differs from baseline")
        del expected, actual
    before = _peak_mib(baseline)
    after = _peak_mib(candidate)
    result = ab(baseline, candidate, rounds=rounds, iters=iters, warm_gpu_seconds=0.4)
    print(f"{name:34s} peak {before:7.2f} -> {after:7.2f} MiB  {format_result('', result).strip()}")


# ---------------------------------------------------------------------------
# Baseline reproductions of the pre-change stream helpers.
# ---------------------------------------------------------------------------

def _old_norm_forward(self, hidden_states):
    mode, recipe = _boundary_policy(self, "norm")
    x = hidden_states.exact(torch.float32)
    variance = x.square().mean(dim=-1, keepdim=True)
    inv_rms = torch.rsqrt(variance + self.variance_epsilon)
    if (getattr(self, "_w4a_preserve_norm_codes", False) and mode == "w4a_nvfp4"
            and hidden_states.mode == mode and hidden_states.recipe == recipe):
        return hidden_states._rescale_tokens(inv_rms.reshape(-1), validate_finiteness=False)
    y = x * inv_rms
    y.mul_(self.weight.float())
    consumers = getattr(self, "_w4a_output_scale_consumers", (None,))
    return pack_activation(
        y, mode, global_scale=_headroom_scale(recipe, consumers[0]),
        model_dtype=hidden_states.model_dtype, recipe=recipe, reference=y,
    )


def _old_final_norm_forward(self, hidden_states):
    from gptqmodel.nn_modules.qlinear.w4a_activation import W4AActivation

    if isinstance(hidden_states, W4AActivation):
        output_dtype = hidden_states.model_dtype
        if hidden_states.reference is not None:
            y = hidden_states.reference.to(output_dtype).float()
        else:
            y = hidden_states.decode().float()
    else:
        output_dtype = hidden_states.dtype
        y = hidden_states.float()
    variance = y.square().mean(dim=-1, keepdim=True)
    inv_rms = torch.rsqrt(variance + self.variance_epsilon)
    if y.requires_grad:
        y = y * inv_rms
    else:
        y.mul_(inv_rms)
    return self.weight * y.to(output_dtype)


def _old_mlp_forward(self, x):
    gate, up, down = _projections(self, self._w4a_projection_names)
    product = self.act_fn(_decode(gate(x))) * _decode(up(x))
    rotated = bool(down.online_full_had or down.online_partial_had)
    if rotated:
        product = down._apply_rotation_to_input(product)
    mode, recipe = _boundary_policy(self, "product")
    encoded = pack_boundary(
        self, "product", product, mode, model_dtype=x.model_dtype, recipe=recipe,
        global_scale=_headroom_scale(recipe, down),
        rotation_applied=rotated, reference=product,
    )
    return down(encoded)


def _old_rescale_tokens(carrier, factor):
    rows = carrier.codes.shape[0]
    width = carrier.shape[-1]
    if not bool(torch.isfinite(factor).all()):
        raise ValueError("Token multipliers must be finite.")
    combined = factor if carrier.token_scale is None else carrier.token_scale * factor
    reference = carrier.reference
    if reference is not None:
        reference = reference.reshape(rows, width)
        if reference.dtype == torch.float32:
            reference = reference * factor[:, None]
        else:
            reference = reference.float()
            reference.mul_(factor[:, None])
        reference = reference.to(carrier.model_dtype).reshape(carrier.shape)
    return replace(carrier, token_scale=combined.contiguous(), reference=reference)


def _old_decode_fp8(carrier, dtype):
    result = carrier.codes.float()
    result.mul_(carrier.scales[:, None])
    return result.reshape(carrier.shape).to(dtype)


def _encoded_output(carrier):
    return (
        carrier.reference,
        carrier.codes.view(torch.uint8),
        carrier.scales,
    )


def _layer(k, n):
    layer = (
        W4AFP8Linear(
            bits=4, group_size=128, sym=True, desc_act=False,
            in_features=k, out_features=n, bias=True,
        )
        .cuda()
        .eval()
    )
    layer.qweight.fill_(0x99999999 - 2**32)
    layer.qzeros.fill_(0x77777777)
    layer.scales.fill_(0.03125)
    layer.bias.fill_(0.0625)
    layer.post_init()
    return layer


def _weight_case(k, n, rows):
    layer = _layer(k, n)
    generator = torch.Generator(device="cuda").manual_seed(20260101 + rows)
    x = torch.randn((rows, k), generator=generator, device="cuda", dtype=torch.bfloat16)

    def baseline():
        return fp8_linear(
            x, layer.fp8_weight_operand(), layer.scales.contiguous(), layer.bias,
        )

    def candidate():
        return fp8_linear(
            x, layer._fp8_gemm_weight(rows), layer.scales.contiguous(), layer.bias,
        )

    return baseline, candidate


def _mlp_case(rows, width):
    generator = torch.Generator(device="cuda").manual_seed(20260102)
    gate_value = torch.randn((rows, width), generator=generator, device="cuda", dtype=torch.bfloat16)
    up_value = torch.randn((rows, width), generator=generator, device="cuda", dtype=torch.bfloat16)
    activation = pack_activation(
        torch.randn((rows, 128), generator=generator, device="cuda", dtype=torch.bfloat16),
        "w4afp8",
    )

    class Projection:
        def __init__(self, value):
            self.value = value
            self.online_full_had = False
            self.online_partial_had = False

        def __call__(self, x):
            return self.value

    class Down(Projection):
        def __call__(self, x):
            return x

    module = SimpleNamespace(
        _w4a_projection_names=("gate", "up", "down"),
        gate=Projection(gate_value),
        up=Projection(up_value),
        down=Down(torch.zeros(1, device="cuda", dtype=torch.bfloat16)),
        act_fn=torch.nn.SiLU(),
        _w4a_product_mode="w4afp8",
        _w4a_product_recipe=None,
    )

    def baseline():
        return _encoded_output(_old_mlp_forward(module, activation))

    def candidate():
        return _encoded_output(_mlp_forward(module, activation))

    return baseline, candidate


def _norm_case(rows, width, ref_dtype):
    generator = torch.Generator(device="cuda").manual_seed(20260103)
    reference = torch.randn((rows, width), generator=generator, device="cuda", dtype=ref_dtype)
    carrier = pack_activation(reference, "w4afp8", reference=reference)
    norm = SimpleNamespace(
        variance_epsilon=1e-5,
        weight=torch.randn(width, generator=generator, device="cuda", dtype=torch.bfloat16),
        _w4a_norm_mode="w4afp8",
        _w4a_norm_recipe=None,
        _w4a_preserve_norm_codes=False,
    )

    def baseline():
        return _encoded_output(_old_norm_forward(norm, carrier))

    def candidate():
        return _encoded_output(_norm_forward(norm, carrier))

    return baseline, candidate


def _final_norm_case(rows, width, weight_dtype):
    generator = torch.Generator(device="cuda").manual_seed(20260104)
    reference = torch.randn((rows, width), generator=generator, device="cuda", dtype=torch.float32)
    carrier = pack_activation(
        torch.randn((rows, width), generator=generator, device="cuda", dtype=torch.bfloat16),
        "w4afp8", reference=reference,
    )
    norm = SimpleNamespace(
        variance_epsilon=1e-5,
        weight=torch.randn(width, generator=generator, device="cuda", dtype=torch.float32).to(weight_dtype),
    )

    def baseline():
        return _old_final_norm_forward(norm, carrier)

    def candidate():
        return _final_norm_forward(norm, carrier)

    return baseline, candidate


def _rescale_case(rows, width, ref_dtype):
    generator = torch.Generator(device="cuda").manual_seed(20260105)
    base = torch.randn((rows, width), generator=generator, device=torch.device("cuda"), dtype=torch.bfloat16)
    reference = base if ref_dtype == torch.bfloat16 else base.float()
    carrier = pack_activation(
        base, "w4a_nvfp4", global_scale=torch.tensor(0.01, device="cuda"),
        recipe="nvidia", reference=reference,
    )
    factor = torch.rand((rows,), generator=generator, device=torch.device("cuda"))

    def baseline():
        rescaled = _old_rescale_tokens(carrier, factor)
        return rescaled.reference, rescaled.token_scale

    def candidate():
        rescaled = carrier.rescale_tokens(factor)
        return rescaled.reference, rescaled.token_scale

    return baseline, candidate


def _decode_case(rows, width):
    generator = torch.Generator(device="cuda").manual_seed(20260106)
    carrier = pack_activation(
        torch.randn((rows, width), generator=generator, device=torch.device("cuda"), dtype=torch.bfloat16),
        "w4afp8",
    )

    def baseline():
        return _old_decode_fp8(carrier, torch.bfloat16)

    def candidate():
        return carrier.decode(torch.bfloat16)

    return baseline, candidate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--iters", type=int, default=10)
    args = parser.parse_args(argv)

    if not torch.cuda.is_available() or torch.version.hip is not None:
        raise SystemExit("W4A residual benchmarks require an NVIDIA CUDA device")
    device = torch.device("cuda")
    print(
        f"device={torch.cuda.get_device_name(device)} "
        f"cap={torch.cuda.get_device_capability(device)} torch={torch.__version__} "
        f"rounds={args.rounds} iters={args.iters}"
    )

    cases = [
        ("fp8_weight decode 2048x2048 M8", *_weight_case(2048, 2048, 8)),
        ("fp8_weight prefill 4096x14336 M2048", *_weight_case(4096, 14336, 2048)),
        ("mlp_product 2048x14336", *_mlp_case(2048, 14336)),
        ("norm bf16-ref 2048x4096", *_norm_case(2048, 4096, torch.bfloat16)),
        ("norm bf16-ref 4096x4096", *_norm_case(4096, 4096, torch.bfloat16)),
        ("norm fp32-ref 2048x4096", *_norm_case(2048, 4096, torch.float32)),
        ("final_norm fp32-w 2048x4096", *_final_norm_case(2048, 4096, torch.float32)),
        ("final_norm bf16-w 4096x4096", *_final_norm_case(4096, 4096, torch.bfloat16)),
        ("rescale bf16-ref 2048x4096", *_rescale_case(2048, 4096, torch.bfloat16)),
        ("rescale bf16-ref 4096x4096", *_rescale_case(4096, 4096, torch.bfloat16)),
        ("rescale bf16-ref 8192x4096", *_rescale_case(8192, 4096, torch.bfloat16)),
        ("rescale fp32-ref 2048x4096", *_rescale_case(2048, 4096, torch.float32)),
        ("decode bf16 2048x4096", *_decode_case(2048, 4096)),
        ("decode bf16 4096x4096", *_decode_case(4096, 4096)),
    ]
    for name, baseline, candidate in cases:
        _report(name, baseline, candidate, args.rounds, args.iters)


if __name__ == "__main__":
    main()
