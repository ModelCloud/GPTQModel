#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure transient scratch peak and latency for W4A stream boundaries.

The W4A activation stream keeps the compute-precision residual on the carrier
and rebuilds the hardware operand at each boundary.  These helpers materialize
FP32 scratch around the carrier; this script records the live peak delta from
``torch.cuda.max_memory_allocated`` and a CUDA-event latency for one call, so
the same command can be run on a base and candidate checkout.

Usage:
    CUDA_VISIBLE_DEVICES=0 /root/venv/bin/python \
        scripts/bench_w4a_scratch_memory.py --rows 2048 --width 4096
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gptqmodel.nn_modules.qlinear.w4a_activation import pack_activation  # noqa: E402
from gptqmodel.nn_modules.qlinear.w4a_llama_stream import _add_stream, _norm_forward  # noqa: E402
from gptqmodel.quantization.activation_floatx import fp8_token_qdq  # noqa: E402


def _pack_fp8_reference(x: torch.Tensor, reference: torch.Tensor):
    return pack_activation(x, "w4afp8", reference=reference)


def _build_cases(rows: int, width: int, device: torch.device):
    generator = torch.Generator(device=device).manual_seed(20261228)
    bf16 = torch.bfloat16
    fp32 = torch.float32

    # Runtime norm consumes an FP32 residual reference; the first layer can
    # instead arrive with a model-dtype reference.
    norm_input = torch.randn((rows, width), generator=generator, device=device, dtype=fp32)
    norm_encoded = _pack_fp8_reference(norm_input, norm_input)
    norm = SimpleNamespace(
        variance_epsilon=1e-5,
        weight=torch.ones(width, device=device, dtype=bf16),
        _w4a_norm_mode="w4afp8",
        _w4a_norm_recipe=None,
        _w4a_preserve_norm_codes=False,
    )

    left = _pack_fp8_reference(
        torch.randn((rows, width), generator=generator, device=device, dtype=fp32),
        torch.randn((rows, width), generator=generator, device=device, dtype=fp32),
    )
    right = torch.randn((rows, width), generator=generator, device=device, dtype=bf16)
    owner = SimpleNamespace(_w4a_output_mode="w4afp8", _w4a_output_recipe=None)

    fp8_carrier = pack_activation(
        torch.randn((rows, width), generator=generator, device=device, dtype=bf16),
        "w4afp8",
    )
    nvfp4_dynamic = torch.randn((rows, width), generator=generator, device=device, dtype=fp32)
    scaled_base = torch.randn((rows, width), generator=generator, device=device, dtype=bf16)
    nvfp4_scaled = pack_activation(
        scaled_base,
        "w4a_nvfp4",
        global_scale=torch.tensor(0.01, device=device, dtype=fp32),
        recipe="nvidia",
        reference=scaled_base,
    )
    factor = torch.rand((rows,), device=device)
    qdq_input = torch.randn((rows, width), generator=generator, device=device, dtype=fp32)

    return {
        "norm_forward": (lambda: _norm_forward(norm, norm_encoded), norm_encoded),
        "add_stream": (lambda: _add_stream(left, right, owner=owner, boundary="output"), left),
        "decode_fp8": (lambda: fp8_carrier.decode(torch.float32), fp8_carrier),
        "rescale_tokens": (lambda: nvfp4_scaled.rescale_tokens(factor), nvfp4_scaled),
        "nvfp4_dynamic_pack": (
            lambda: pack_activation(nvfp4_dynamic, "w4a_nvfp4", recipe="nvidia"),
            nvfp4_dynamic,
        ),
        "fp8_token_qdq": (lambda: fp8_token_qdq(qdq_input), qdq_input),
    }


def _warmup(fn, rounds: int, device: torch.device) -> None:
    for _ in range(rounds):
        out = fn()
        del out
    torch.cuda.synchronize(device)


def _peak_bytes(fn, device: torch.device) -> int:
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    result = fn()
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - baseline
    del result
    return peak


def _latency_us(fn, device: torch.device, iters: int, rounds: int) -> float:
    samples = []
    for _ in range(rounds):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            out = fn()
            del out
        end.record()
        torch.cuda.synchronize(device)
        samples.append(start.elapsed_time(end) * 1000.0 / iters)
    return statistics.median(samples)


def _bitwise_parity(cases, device: torch.device) -> dict[str, bool]:
    """Independent Torch oracle for each changed operation."""
    result = {}
    gen = torch.Generator(device=device).manual_seed(77)

    norm_input = torch.randn((64, 256), generator=gen, device=device, dtype=torch.bfloat16)
    encoded = _pack_fp8_reference(norm_input, norm_input)
    norm = SimpleNamespace(
        variance_epsilon=1e-5, weight=torch.randn(256, device=device, dtype=torch.bfloat16),
        _w4a_norm_mode="w4afp8", _w4a_norm_recipe=None, _w4a_preserve_norm_codes=False,
    )
    actual = _norm_forward(norm, encoded)
    x32 = norm_input.float()
    variance = x32.square().mean(dim=-1, keepdim=True)
    y = (x32 * torch.rsqrt(variance + norm.variance_epsilon)) * norm.weight.float()
    result["norm_forward"] = torch.equal(actual.exact(torch.float32), y)

    left = _pack_fp8_reference(
        torch.randn((64, 256), generator=gen, device=device, dtype=torch.float32),
        torch.randn((64, 256), generator=gen, device=device, dtype=torch.float32),
    )
    right = torch.randn((64, 256), generator=gen, device=device, dtype=torch.bfloat16)
    owner = SimpleNamespace(_w4a_output_mode="w4afp8", _w4a_output_recipe=None)
    summed = _add_stream(left, right, owner=owner, boundary="output")
    result["add_stream"] = torch.equal(summed.reference, left.exact(torch.float32) + right.float())

    carrier = pack_activation(
        torch.randn((64, 256), generator=gen, device=device, dtype=torch.bfloat16), "w4afp8"
    )
    result["decode_fp8"] = torch.equal(
        carrier.decode(torch.float32),
        carrier.codes.float() * carrier.scales[:, None],
    )

    scaled_base = torch.randn((64, 256), generator=gen, device=device, dtype=torch.bfloat16)
    scaled = pack_activation(
        scaled_base, "w4a_nvfp4",
        global_scale=torch.tensor(0.01, device=device), recipe="nvidia",
        reference=scaled_base,
    )
    factor = torch.rand((64,), device=device)
    rescaled = scaled.rescale_tokens(factor)
    expected = (scaled.reference.reshape(64, 256).float() * factor[:, None]).to(
        scaled.model_dtype
    ).reshape(scaled.shape)
    result["rescale_tokens"] = torch.equal(rescaled.reference, expected)

    dynamic = torch.randn((64, 256), generator=gen, device=device, dtype=torch.float32)
    packed = pack_activation(dynamic, "w4a_nvfp4", recipe="nvidia")
    expected_scale = dynamic.abs().amax().float() / (448.0 * 6.0)
    result["nvfp4_dynamic_pack"] = torch.equal(packed.global_scale, expected_scale)

    qdq_in = torch.randn((64, 2048), generator=gen, device=device)
    actual_qdq = fp8_token_qdq(qdq_in)
    amax = qdq_in.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0, amax / 448.0, torch.ones_like(amax))
    expected_qdq = ((qdq_in / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * scale).to(
        qdq_in.dtype
    )
    result["fp8_token_qdq"] = torch.equal(actual_qdq, expected_qdq)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this benchmark")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    name = torch.cuda.get_device_name(device)
    cap = torch.cuda.get_device_capability(device)
    cases = _build_cases(args.rows, args.width, device)

    records = []
    for case_name, (fn, _) in cases.items():
        _warmup(fn, 3, device)
        peak = _peak_bytes(fn, device)
        latency = _latency_us(fn, device, args.iters, args.rounds)
        records.append({
            "case": case_name,
            "rows": args.rows,
            "width": args.width,
            "peak_mib": round(peak / 1024**2, 2),
            "latency_us": round(latency, 2),
        })

    parity = _bitwise_parity(cases, device)
    if args.json:
        print(json.dumps({
            "device": name, "capability": list(cap), "torch": torch.__version__,
            "records": records, "parity": parity,
        }, indent=2))
    else:
        print(f"device={name} cap={cap} torch={torch.__version__}")
        print(f"{'case':20s} {'peak_MiB':>10s} {'latency_us':>12s}")
        for record in records:
            print(f"{record['case']:20s} {record['peak_mib']:10.2f} {record['latency_us']:12.2f}")
        print("parity:", {key: bool(value) for key, value in parity.items()})
        if not all(parity.values()):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
