#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure W4A nibble-decode and NVFP4 weight-packing scratch and latency.

The same command runs on a base and candidate checkout so the before/after
numbers come from one process each with identical shapes and fixtures.

Usage:
    CUDA_VISIBLE_DEVICES=0 /root/venv/bin/python \
        scripts/bench_w4a_packing_memory.py --k 4096 --n 4096
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gptqmodel.nn_modules.qlinear.w4a_floatx import W4AFP8Linear, unpack_int4_codes  # noqa: E402
from gptqmodel.nn_modules.qlinear.w4a_nvfp4 import W4ANVFP4Linear  # noqa: E402


_MIB = 1024 * 1024


def _peak_bytes(fn) -> int:
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    result = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del result
    torch.cuda.empty_cache()
    return peak


def _median_ms(fn, iters: int, rounds: int) -> float:
    fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(rounds):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            result = fn()
            del result
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) / iters)
    return statistics.median(samples)


def _shift_unpack_reference(packed: torch.Tensor) -> torch.Tensor:
    shifts = torch.arange(8, dtype=torch.int64, device=packed.device) * 4
    return ((packed.to(torch.int64).unsqueeze(1) >> shifts.view(1, 8, 1)) & 15).reshape(
        packed.shape[0] * 8, packed.shape[1]
    )


def _build_nvfp4_module(k: int, n: int, device: torch.device):
    # The module's constructor validates the device capability.  The packing
    # path below is pure Torch and runs on every CUDA device, so bypass only
    # the constructor gate while keeping the real post_init.
    original = W4ANVFP4Linear.validate
    W4ANVFP4Linear.validate = classmethod(lambda _cls, **kwargs: (True, None))
    try:
        module = W4ANVFP4Linear(
            bits=4, group_size=128, sym=True, desc_act=False,
            in_features=k, out_features=n, bias=False,
        ).to(device).eval()
    finally:
        W4ANVFP4Linear.validate = original
    generator = torch.Generator(device=device).manual_seed(20261229)
    module.qweight.copy_(torch.randint(
        0, 2**31 - 1, module.qweight.shape, generator=generator, dtype=torch.int64, device=device
    ).to(torch.int32))
    module.qzeros.fill_(0x77777777)
    module.scales.fill_(0.125)
    module.activation_global_scale.fill_(0.03125)
    return module


def _build_strided_fp8_layer(k: int, n: int, device: torch.device):
    layer = W4AFP8Linear(
        bits=4, group_size=128, sym=True, desc_act=False,
        in_features=k, out_features=n, bias=False,
    ).to(device).eval()
    storage = torch.empty((k // 8, n + 16), device=device, dtype=torch.int32)
    qweight = storage[:, :n]
    qweight.fill_(0x99999999 - 2**32)
    layer.qweight = qweight
    layer.qzeros.fill_(0x77777777)
    layer.scales.fill_(0.125)
    layer.post_init()
    return layer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--k", type=int, default=4096)
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this benchmark")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    k, n = args.k, args.n

    generator = torch.Generator(device=device).manual_seed(20261228)
    packed = torch.randint(
        0, 2**31 - 1, (k // 8, n), generator=generator, dtype=torch.int64, device=device
    ).to(torch.int32)
    unpack_parity = torch.equal(
        unpack_int4_codes(packed).to(torch.int64), _shift_unpack_reference(packed)
    )

    module = _build_nvfp4_module(k, n, device)
    parity_module = _build_nvfp4_module(k, n, device)
    parity_module.post_init()
    # The packed planes are fixed after the first build; compare their bytes
    # across a second build rather than against a removed implementation.
    first = parity_module._weight_both.view(torch.uint8).clone()
    parity_module.post_init()
    post_parity = torch.equal(first, parity_module._weight_both.view(torch.uint8))

    strided = _build_strided_fp8_layer(k, n, device)
    contiguous = W4AFP8Linear(
        bits=4, group_size=128, sym=True, desc_act=False,
        in_features=k, out_features=n, bias=False,
    ).to(device).eval()
    contiguous.qweight.copy_(strided.qweight)
    contiguous.qzeros.fill_(0x77777777)
    contiguous.scales.fill_(0.125)
    contiguous.post_init()
    operand_parity = torch.equal(
        strided.fp8_weight_operand().view(torch.uint8),
        contiguous.fp8_weight_operand().view(torch.uint8),
    )

    cases = {
        "unpack_int4_codes": (
            lambda: unpack_int4_codes(packed),
            f"unpack 4-bit words {k} x {n}",
        ),
        "nvfp4_post_init": (
            module.post_init,
            f"W4ANVFP4Linear.post_init {k} x {n}",
        ),
        "strided_fp8_weight_operand": (
            strided.fp8_weight_operand,
            f"W4AFP8Linear.fp8_weight_operand strided {k} x {n}",
        ),
    }
    records = []
    for name, (fn, description) in cases.items():
        peak = _peak_bytes(fn)
        latency = _median_ms(fn, args.iters, args.rounds)
        records.append({
            "case": name,
            "description": description,
            "peak_mib": round(peak / _MIB, 2),
            "latency_ms": round(latency, 4),
        })

    result = {
        "device": torch.cuda.get_device_name(device),
        "capability": list(torch.cuda.get_device_capability(device)),
        "torch": torch.__version__,
        "k": k,
        "n": n,
        "records": records,
        "parity": {
            "unpack_int4_codes": unpack_parity,
            "nvfp4_post_init": post_parity,
            "strided_fp8_weight_operand": operand_parity,
        },
    }
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"device={result['device']} cap={result['capability']} torch={result['torch']}")
        print(f"{'case':30s} {'peak_MiB':>10s} {'latency_ms':>12s}")
        for record in records:
            print(
                f"{record['case']:30s} {record['peak_mib']:10.2f} "
                f"{record['latency_ms']:12.4f}"
            )
        print("parity:", result["parity"])
    if not all(result["parity"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
