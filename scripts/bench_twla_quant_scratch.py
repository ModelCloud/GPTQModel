#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""A/B peak memory and latency for TWLA quantization and forward staging.

The baseline arm is loaded from a separate checkout of the pre-change tree and
the candidate arm from this tree, in one process.  Both arms run through
``scripts/bench_ab.py`` with alternating round order.  Peak is the CUDA
allocator delta above the preallocated inputs.

Example:
    CUDA_VISIBLE_DEVICES=3 python scripts/bench_twla_quant_scratch.py \
        --baseline-root /tmp/twla_feedback_base --device cuda:0
"""

from __future__ import annotations

import argparse
import sys
import types
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from scripts.bench_ab import ab, format_result


_MIB = 1024 * 1024


def _load_module(name: str, path: Path, package: str):
    module = types.ModuleType(name)
    module.__package__ = package
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(path.read_text(), str(path), "exec"), module.__dict__)
    return module


def _load_baseline(root: Path):
    base_twla = _load_module(
        "gptqmodel.quantization._base_twla",
        root / "gptqmodel/quantization/twla.py",
        "gptqmodel.quantization",
    )
    candidate_twla = sys.modules["gptqmodel.quantization.twla"]
    sys.modules["gptqmodel.quantization.twla"] = base_twla
    try:
        base_qlinear = _load_module(
            "gptqmodel.nn_modules.qlinear._base_twla",
            root / "gptqmodel/nn_modules/qlinear/twla.py",
            "gptqmodel.nn_modules.qlinear",
        )
    finally:
        sys.modules["gptqmodel.quantization.twla"] = candidate_twla
    return base_twla, base_qlinear.TwlaTorchLinear


def _peak_mib(fn, inputs=()) -> float:
    del inputs
    fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    result = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    del result
    torch.cuda.empty_cache()
    return peak / _MIB


def _same(left, right) -> bool:
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            torch.equal(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(
            torch.equal(a, b) for a, b in zip(left, right, strict=True)
        )
    return torch.equal(left, right)


def _compare(label, baseline, candidate, *, rounds, iters):
    before, after = baseline(), candidate()
    if not _same(before, after):
        raise SystemExit(f"{label}: candidate differs from baseline")
    del before, after
    peak_before = _peak_mib(baseline)
    peak_after = _peak_mib(candidate)
    result = ab(
        baseline,
        candidate,
        rounds=rounds,
        iters=iters,
        warmup=2,
        warm_gpu_seconds=1.0,
    )
    print(
        f"{label}: peak {peak_before:.1f} -> {peak_after:.1f} MiB; "
        + format_result("", result).lstrip(": ")
    )


def _bench_quant(device, base_twla, cand_twla, rounds):
    torch.manual_seed(20261231)
    rows, cols = 2048, 4096
    weight = torch.randn(rows, cols, device=device) * 0.5
    trits = torch.randint(-1, 2, (rows, cols), dtype=torch.int8, device=device)

    _compare(
        "pack_trits 2048x4096",
        lambda: base_twla.pack_trits(trits),
        lambda: cand_twla.pack_trits(trits),
        rounds=rounds,
        iters=10,
    )
    _compare(
        "e2m_atq 2048x4096 iters=4",
        lambda: base_twla.e2m_atq(weight, None, iters=4),
        lambda: cand_twla.e2m_atq(weight, None, iters=4),
        rounds=rounds,
        iters=5,
    )
    per_channel = {
        "group_size": -1,
        "blocksize": cols,
        "e2m_iters": 4,
        "metadata_dtype": torch.float16,
    }
    _compare(
        "twla_block_quantize per-channel 2048x4096",
        lambda: base_twla.twla_block_quantize(weight, None, None, **per_channel),
        lambda: cand_twla.twla_block_quantize(weight, None, None, **per_channel),
        rounds=rounds,
        iters=5,
    )
    grouped = {
        "group_size": 128,
        "blocksize": 128,
        "e2m_iters": 4,
        "metadata_dtype": torch.float16,
    }
    _compare(
        "twla_block_quantize grouped 2048x4096",
        lambda: base_twla.twla_block_quantize(weight, None, None, **grouped),
        lambda: cand_twla.twla_block_quantize(weight, None, None, **grouped),
        rounds=rounds,
        iters=5,
    )
    padded = torch.randn(2048, 4100, device=device, dtype=torch.float16)
    _compare(
        "quantize_activation pad 2048x4100 g128",
        lambda: base_twla.quantize_activation(padded, 4, group_size=128),
        lambda: cand_twla.quantize_activation(padded, 4, group_size=128),
        rounds=rounds,
        iters=20,
    )
    exact = torch.randn(2048, 4096, device=device, dtype=torch.float16)
    _compare(
        "quantize_activation exact 2048x4096 g128",
        lambda: base_twla.quantize_activation(exact, 4, group_size=128),
        lambda: cand_twla.quantize_activation(exact, 4, group_size=128),
        rounds=rounds,
        iters=20,
    )


def _make_kernel(cls, device):
    kernel = cls(
        2,
        4096,
        4096,
        bias=False,
        group_size=128,
        sym=False,
        desc_act=False,
        dtype=torch.float16,
        bias_dtype=torch.float16,
    ).to(device)
    kernel._allocate_buffers(bias=False, device=device)
    trits = torch.randint(
        -1,
        2,
        (4096, 4096),
        dtype=torch.int8,
        generator=torch.Generator().manual_seed(17),
    )
    from gptqmodel.quantization.twla import pack_trits

    kernel.qweight.copy_(pack_trits(trits).to(device))
    kernel.scales.fill_(0.01)
    kernel.shifts.zero_()
    kernel.g_idx.copy_(torch.arange(4096, device=device, dtype=torch.int32) // 128)
    kernel.twla_l.copy_(torch.eye(kernel.dim_l, device=device))
    kernel.twla_r.copy_(torch.eye(kernel.dim_r, device=device))
    kernel.twla_enabled.fill_(1)
    kernel.act_bits.fill_(16)
    kernel.act_clip.fill_(1.0)
    kernel.post_init()
    return kernel.eval()


def _bench_forward(device, base_cls, cand_cls, rounds):
    base_kernel = _make_kernel(base_cls, device)
    cand_kernel = _make_kernel(cand_cls, device)
    with torch.no_grad():
        for name in (
            "qweight",
            "scales",
            "shifts",
            "g_idx",
            "twla_l",
            "twla_r",
            "twla_enabled",
            "act_bits",
            "act_clip",
        ):
            getattr(base_kernel, name).copy_(getattr(cand_kernel, name))

    def forward(kernel, x):
        with torch.inference_mode():
            return kernel(x)

    for regime, rows, iters in (
        ("decode", 1, 20),
        ("decode", 16, 20),
        ("prefill", 512, 8),
        ("prefill", 2048, 5),
    ):
        x = torch.randn(rows, 4096, device=device, dtype=torch.float16)
        _compare(
            f"{regime} M={rows} 4096x4096 fp16 kotms",
            lambda: forward(base_kernel, x),
            lambda: forward(cand_kernel, x),
            rounds=rounds,
            iters=iters,
        )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline-root", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rounds", type=int, default=4)
    args = parser.parse_args(argv)
    if args.rounds < 4:
        parser.error("--rounds must be at least 4")
    device = torch.device(args.device)
    if device.type != "cuda":
        parser.error("--device must name a CUDA/ROCm device")
    base_twla, base_cls = _load_baseline(Path(args.baseline_root))
    from gptqmodel.nn_modules.qlinear.twla import TwlaTorchLinear
    from gptqmodel.quantization import twla as cand_twla

    _bench_quant(device, base_twla, cand_twla, args.rounds)
    _bench_forward(device, base_cls, TwlaTorchLinear, args.rounds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
