#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure the EXL3 Python fallback scratch and latency before and after.

The baseline arms reproduce the pre-chunking expressions in this script and
run against the same module/inputs as the candidate arms.  Latency uses the
alternating protocol in ``scripts/bench_ab.py``; peak memory is the extra live
allocation above the caller-held inputs.

Example:
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \\
        scripts/bench_exl3_fallback_scratch.py --device cuda:0 --json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from types import MethodType

import torch
from torch.profiler import ProfilerActivity, profile


try:
    from scripts.bench_ab import ab, format_result, self_check
except ImportError:  # direct invocation without PYTHONPATH=.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.bench_ab import ab, format_result, self_check

from gptqmodel.nn_modules import exllamav3 as exl3_bridge
from gptqmodel.nn_modules.exllamav3 import ExllamaV3Linear
from gptqmodel.nn_modules.exllamav3_torch import ExllamaV3TorchLinear
from gptqmodel.utils.torch import _torch_left_shift, _torch_right_shift


MIB = 1024 * 1024


def _baseline_prescale(module, x, row_amax):
    _, exponent = torch.frexp(row_amax / exl3_bridge._FP16_SAFE_AMAX)
    output_scale = torch.where(
        row_amax > exl3_bridge._FP16_SAFE_AMAX,
        torch.pow(2.0, exponent.to(row_amax.dtype)),
        torch.ones_like(row_amax),
    )
    normalized = x / output_scale
    suh = getattr(module, "suh", None)
    if suh is not None:
        inactive = (suh[:x.shape[-1]] == 0) & torch.isfinite(x)
        normalized.masked_fill_(inactive, 0)
    return normalized.to(torch.float16), output_scale


def _baseline_rescale(module, result, output_scale):
    bias = getattr(module, "bias", None)
    output = result.float() * output_scale.reshape(*result.shape[:-1], 1)
    if bias is None:
        return output
    bias = bias[:module.out_features].to(torch.float32)
    return output + bias


def _baseline_unpack_indices(module, tile_n_start=0, tile_n_end=None):
    trellis = getattr(module, "trellis", None)
    module._stored_features()
    if tile_n_end is None:
        tile_n_end = int(trellis.shape[1])
    packed = trellis[:, tile_n_start:tile_n_end]
    if getattr(module, "r4nx", None) is not None:
        return module._unpack_indices(tile_n_start, tile_n_end)
    if getattr(module, "q4nx", None) is not None:
        return module._unpack_indices(tile_n_start, tile_n_end)
    bits = module._bits_per_weight()
    words = (packed.to(torch.int32) & 0xFFFF).contiguous()
    words = words.view(*words.shape[:-1], -1, 2).flip(-1).reshape(*words.shape)
    if bits != int(bits):
        positions = torch.arange(1, 257, device=words.device, dtype=torch.long)
        offsets = (positions * int(bits) + positions // 2 - 16) % (16 * words.shape[-1])
        word_idx = offsets // 16
        joined = _torch_left_shift(words[..., word_idx], 16)
        joined = joined | words[..., (word_idx + 1) % words.shape[-1]]
        return (_torch_right_shift(joined, 16 - offsets % 16) & 0xFFFF).to(torch.long)
    bits = int(bits)
    mask = (1 << bits) - 1
    words = words.view(*words.shape[:-1], 16, bits)
    positions = torch.arange(16, device=words.device, dtype=torch.long)
    bit_offsets = positions * bits
    word_idx = bit_offsets // 16
    bit_in_word = bit_offsets % 16
    direct_shift = torch.where(
        bit_in_word + bits <= 16,
        16 - bit_in_word - bits,
        torch.zeros_like(bit_in_word),
    )
    value = (_torch_right_shift(words[..., word_idx], direct_shift) & mask).to(torch.long)
    if 16 % bits:
        bits_first = 16 - bit_in_word
        bits_second = (bits - bits_first).clamp_min(0)
        high = _torch_left_shift(
            words[..., word_idx] & ((1 << bits_first) - 1), bits_second
        )
        low = _torch_right_shift(
            words[..., (word_idx + 1).clamp_max(bits - 1)], 16 - bits_second
        )
        value = torch.where(bit_in_word + bits > 16, (high | low) & mask, value)
    symbols = value.reshape(*words.shape[:-2], 256)
    warmup = (16 + bits - 1) // bits - 1
    if warmup == 0:
        return symbols & 0xFFFF
    padded = torch.cat((symbols[..., -warmup:], symbols), dim=-1)
    windows = padded.unfold(-1, warmup + 1, 1)
    weights = torch.tensor(
        [1 << (bits * (warmup - index)) for index in range(warmup + 1)],
        dtype=torch.long,
        device=symbols.device,
    )
    return (windows * weights).sum(dim=-1) & 0xFFFF


def _cuda_peak_mib(fn, device) -> float:
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    out = fn()
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device)
    del out
    return (peak - baseline) / MIB


def _cpu_peak_mib(fn) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        with profile(
            activities=[ProfilerActivity.CPU],
            profile_memory=True,
            record_shapes=True,
            with_stack=True,
        ) as prof:
            out = fn()
    del out
    prof.export_memory_timeline("/tmp/exl3_fallback_scratch_mem.json", device="cpu")
    _, sizes = prof.mem_tl._coalesce_timeline("cpu")
    totals = [sum(row) for row in sizes]
    return (max(totals) - totals[0]) / MIB


def _measure_peak(fn, device) -> float:
    if device.type == "cuda":
        return _cuda_peak_mib(fn, device)
    return _cpu_peak_mib(fn)


def _assert_bitwise(label, actual, expected):
    assert actual.dtype == expected.dtype, (label, actual.dtype, expected.dtype)
    assert actual.shape == expected.shape, (label, actual.shape, expected.shape)
    width = 8 if actual.element_size() == 8 else 4 if actual.element_size() == 4 else 2
    view_dtype = {8: torch.int64, 4: torch.int32, 2: torch.int16}[width]
    assert torch.equal(
        actual.contiguous().view(view_dtype), expected.contiguous().view(view_dtype)
    ), label


def _prescale_inputs(device, rows, width, seed=1701):
    torch.manual_seed(seed)
    module = object.__new__(ExllamaV3Linear)
    module.out_features = width
    module.bias = None
    module.suh = (torch.rand(width, device=device) * 0.02 + 0.001).half()
    x = (torch.randn(rows, width, device=device) * 0.3).to(torch.bfloat16)
    if rows > 1:
        x[0, 5] = 1e5
    row_amax = module._row_amax(x)
    return module, x, row_amax


def _rescale_inputs(device, rows, width, seed=1702):
    torch.manual_seed(seed)
    module = object.__new__(ExllamaV3Linear)
    module.out_features = width
    module.bias = (torch.randn(width, device=device) * 0.1).to(torch.float16)
    result = torch.randn(rows, width, device=device, dtype=torch.float32)
    scale = torch.full((rows, 1), 2.0**17, device=device, dtype=torch.float64)
    scale[0] = 1.0
    return module, result, scale


def _torch_module(device, dim, bits=3):
    generator = torch.Generator().manual_seed(90210)
    words = 16 * bits
    trellis = torch.randint(
        -32768, 32767, (dim // 16, dim // 16, words),
        dtype=torch.int16, generator=generator,
    ).to(device)
    suh = (torch.rand(dim, generator=generator) * 0.02 + 0.001).to(torch.float16).to(device)
    svh = (torch.rand(dim, generator=generator) * 0.02 + 0.001).to(torch.float16).to(device)
    return ExllamaV3TorchLinear.from_tensors(
        in_features=dim, out_features=dim, name="fallback_scratch",
        tensors={"trellis": trellis, "suh": suh, "svh": svh},
    )


def _bench_case(label, baseline_fn, candidate_fn, device, rounds, iters, warmup):
    baseline_out = baseline_fn()
    candidate_out = candidate_fn()
    if isinstance(baseline_out, tuple):
        for index, (actual, expected) in enumerate(zip(candidate_out, baseline_out)):
            _assert_bitwise(f"{label}[{index}]", actual, expected)
    else:
        _assert_bitwise(label, candidate_out, baseline_out)
    del baseline_out, candidate_out

    baseline_peak = _measure_peak(baseline_fn, device)
    candidate_peak = _measure_peak(candidate_fn, device)
    result = ab(
        baseline_fn,
        candidate_fn,
        rounds=rounds,
        iters=iters,
        warmup=warmup,
        warm_gpu_seconds=0.5 if device.type == "cuda" else 0.0,
        warm_gpu_device=device if device.type == "cuda" else None,
    )
    print(
        f"{label}: peak {baseline_peak:7.1f} -> {candidate_peak:7.1f} MiB; "
        + format_result("latency", result)
    )
    return {
        "case": label,
        "peak_mib_before": round(baseline_peak, 2),
        "peak_mib_after": round(candidate_peak, 2),
        "median_ms_before": round(result.baseline.median, 4),
        "median_ms_after": round(result.candidate.median, 4),
        "speedup": round(result.speedup, 3),
        "noise_floor_pct": round(result.noise_floor * 100, 1),
        "verdict": result.verdict(),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument("--prefill-rows", type=int, default=2048)
    parser.add_argument("--dim", type=int, default=1024,
                        help="Torch fallback forward dimension")
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--json", default=None)
    args = parser.parse_args(argv)

    device = torch.device(args.device)
    rows, width = args.prefill_rows, args.width
    if device.type == "cuda":
        check = self_check(
            lambda: torch.randn(1024, 1024, device=device) @ torch.randn(1024, 1024, device=device),
            rounds=min(args.rounds, 6), iters=10, warmup=2,
        )
        print(format_result("A/A control", check))

    records = []

    # Pre-scale: decode (one row) and prefill (full batch).
    module, x, row_amax = _prescale_inputs(device, 1, width)
    records.append(_bench_case(
        "prescale decode M=1",
        lambda: _baseline_prescale(module, x, row_amax),
        lambda: module._prescale_from_row_amax(x, row_amax),
        device, args.rounds, args.iters, args.warmup,
    ))
    module, x, row_amax = _prescale_inputs(device, rows, width)
    records.append(_bench_case(
        f"prescale prefill M={rows}",
        lambda: _baseline_prescale(module, x, row_amax),
        lambda: module._prescale_from_row_amax(x, row_amax),
        device, args.rounds, max(4, args.iters // 5), args.warmup,
    ))

    # Re-scale: decode and prefill.
    module, result, scale = _rescale_inputs(device, 1, width)
    records.append(_bench_case(
        "rescale decode M=1",
        lambda: _baseline_rescale(module, result, scale),
        lambda: module._rescale_native_output(result, scale),
        device, args.rounds, args.iters, args.warmup,
    ))
    module, result, scale = _rescale_inputs(device, rows, width)
    records.append(_bench_case(
        f"rescale prefill M={rows}",
        lambda: _baseline_rescale(module, result, scale),
        lambda: module._rescale_native_output(result, scale),
        device, args.rounds, max(4, args.iters // 5), args.warmup,
    ))

    # Torch fallback window unpack and full forward at decode/prefill.
    dim = args.dim
    module = _torch_module(device, dim, args.bits)
    tiles = dim // 16
    records.append(_bench_case(
        f"torch unpack tiles={tiles}x{tiles} bits={args.bits}",
        lambda: _baseline_unpack_indices(module, 0, tiles),
        lambda: module._unpack_indices(0, tiles),
        device, args.rounds, max(4, args.iters // 5), args.warmup,
    ))

    baseline_module = ExllamaV3TorchLinear.from_tensors(
        in_features=dim, out_features=dim, name="fallback_scratch_base",
        tensors={
            "trellis": module.trellis,
            "suh": module.suh,
            "svh": module.svh,
        },
    )
    baseline_module._unpack_indices = MethodType(_baseline_unpack_indices, baseline_module)
    for label, tokens in (("decode M=1", 1), ("prefill M=512", 512)):
        x = torch.randn(tokens, dim, dtype=torch.bfloat16, device=device)
        records.append(_bench_case(
            f"torch forward {label}",
            lambda: baseline_module._forward_eager(x),
            lambda: module._forward_eager(x),
            device, args.rounds, max(4, args.iters // 10), args.warmup,
        ))

    if args.json:
        Path(args.json).write_text(json.dumps(records, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
