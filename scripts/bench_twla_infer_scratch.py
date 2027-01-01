#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""A/B peak memory and latency for TWLA inference scratch bounds.

The baseline arm is loaded from a separate checkout of the pre-change tree and
the candidate arm from this tree, in one process.  Both arms run through
``scripts/bench_ab.py`` with alternating round order.  Peak CUDA memory is the
allocator delta above the preallocated inputs and kernel; live peak is the
Python tensor storage peak tracked by a TorchDispatchMode probe.

Example:
    CUDA_VISIBLE_DEVICES=0 python scripts/bench_twla_infer_scratch.py \
        --baseline-root /tmp/twla_base --device cuda:0
"""

from __future__ import annotations

import argparse
import sys
import types
import weakref
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils._python_dispatch import TorchDispatchMode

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
    base_gemm = _load_module(
        "gptqmodel.nn_modules.qlinear._base_twla_gemm_triton",
        root / "gptqmodel/nn_modules/qlinear/twla_gemm_triton.py",
        "gptqmodel.nn_modules.qlinear",
    )
    base_twla = _load_module(
        "gptqmodel.nn_modules.qlinear._base_twla",
        root / "gptqmodel/nn_modules/qlinear/twla.py",
        "gptqmodel.nn_modules.qlinear",
    )
    # The baseline kernel must use its own launcher, not the candidate's
    # module-level lazy import.
    base_twla._twla_gpu_gemm = lambda: base_gemm.twla_gemm
    return base_twla


class _LiveBytesProbe(TorchDispatchMode):
    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self.peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        dead = [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]
        for ptr in dead:
            del self._refs[ptr]

    def _track(self, result):
        if isinstance(result, torch.Tensor):
            items = [result]
        elif isinstance(result, (tuple, list)):
            items = [item for item in result if isinstance(item, torch.Tensor)]
        else:
            items = []
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._refs or ptr in self._ignore:
                continue
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, sum(size for _, size in self._refs.values()))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _live_peak_mib(fn, inputs) -> float:
    probe = _LiveBytesProbe(inputs)
    with probe:
        result = fn()
    del result
    return probe.peak / _MIB


def _cuda_peak_mib(fn) -> float:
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


def _make_kernel(cls, device, in_features, out_features, group_size, kotms, act_bits, dtype):
    kernel = cls(
        bits=2,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        group_size=group_size,
        sym=False,
        desc_act=False,
        dtype=dtype,
        bias_dtype=dtype,
        register_buffers=False,
    ).to(device)
    kernel._allocate_buffers(bias=False, device=device)
    generator = torch.Generator().manual_seed(20261228)
    trits = torch.randint(
        -1, 2, (out_features, in_features), dtype=torch.int8, generator=generator
    )
    from gptqmodel.quantization.twla import pack_trits

    groups = 1 if group_size == -1 else (in_features + group_size - 1) // group_size
    with torch.no_grad():
        kernel.qweight.copy_(pack_trits(trits).to(device))
        kernel.scales.copy_(
            (torch.randn(groups, out_features, generator=generator) * 0.05)
            .to(torch.float16)
            .to(device)
        )
        kernel.shifts.copy_(
            (torch.randn(groups, out_features, generator=generator) * 0.01)
            .to(torch.float16)
            .to(device)
        )
        if group_size == -1:
            kernel.g_idx.zero_()
        else:
            kernel.g_idx.copy_(
                (torch.arange(in_features, dtype=torch.int32) // group_size).to(device)
            )
        kernel.twla_l.copy_(torch.eye(kernel.dim_l, device=device))
        kernel.twla_r.copy_(torch.eye(kernel.dim_r, device=device))
        kernel.twla_enabled.fill_(1 if kotms else 0)
        kernel.act_bits.fill_(act_bits)
        kernel.act_clip.fill_(1.0)
    kernel.post_init()
    return kernel.eval()


def _check_outputs(base_out, cand_out):
    if torch.equal(base_out, cand_out):
        return "bitwise"
    diff = base_out.double() - cand_out.double()
    relative = diff.norm().item() / max(base_out.double().norm().item(), 1e-12)
    max_abs = diff.abs().max().item()
    if base_out.dtype == torch.float16:
        torch.testing.assert_close(cand_out, base_out, rtol=2e-3, atol=2e-3)
    else:
        assert relative <= 1e-5, (
            f"FP32 candidate differs from baseline by normalized {relative:.3e}"
        )
    return f"norm {relative:.2e} max {max_abs:.2e}"


CASES = [
    # label, in, out, group, rows, dtype, kotms, act_bits, portable, iters
    ("decode M=1 portable per-channel fp16", 4096, 4096, -1, 1, torch.float16, False, 16, True, 50),
    ("decode M=8 portable per-channel fp16", 4096, 4096, -1, 8, torch.float16, False, 16, True, 50),
    ("decode M=1 portable grouped fp16", 4096, 4096, 128, 1, torch.float16, False, 16, True, 50),
    ("decode M=8 portable grouped fp16", 4096, 4096, 128, 8, torch.float16, False, 16, True, 50),
    ("decode M=1 fused KOTMS fp16", 4096, 1024, 128, 1, torch.float16, True, 16, False, 50),
    ("decode M=8 fused KOTMS fp16", 4096, 1024, 128, 8, torch.float16, True, 16, False, 50),
    ("decode M=1 fused act4 fp16", 4096, 1024, 128, 1, torch.float16, False, 4, False, 50),
    ("decode M=8 fused act4 fp16", 4096, 1024, 128, 8, torch.float16, False, 4, False, 50),
    ("prefill M=2048 portable per-channel fp16", 4096, 4096, -1, 2048, torch.float16, False, 16, True, 5),
    ("prefill M=2048 portable grouped fp16", 4096, 4096, 128, 2048, torch.float16, False, 16, True, 5),
    ("prefill M=2048 fused KOTMS fp16", 4096, 1024, 128, 2048, torch.float16, True, 16, False, 5),
    ("prefill M=2048 fused act4 fp16", 4096, 1024, 128, 2048, torch.float16, False, 4, False, 5),
    ("prefill M=2048 portable per-channel fp32", 4096, 4096, -1, 2048, torch.float32, False, 16, True, 5),
    ("prefill M=2048 fused KOTMS 16k fp16", 16384, 4096, 128, 2048, torch.float16, True, 16, False, 2),
    ("prefill M=2048 fused act4 16k fp16", 16384, 1024, 128, 2048, torch.float16, False, 4, False, 2),
]


def _bench_case(device, base_cls, cand_cls, base_twla, cand_twla, case, rounds):
    label, in_f, out_f, group_size, rows, dtype, kotms, act_bits, portable, iters = case
    torch.manual_seed(20261228)
    base_kernel = _make_kernel(
        base_cls, device, in_f, out_f, group_size, kotms, act_bits, dtype
    )
    cand_kernel = _make_kernel(
        cand_cls, device, in_f, out_f, group_size, kotms, act_bits, dtype
    )
    x = torch.randn(rows, in_f, device=device, dtype=dtype)

    def run(kernel):
        with torch.inference_mode():
            return kernel(x)

    base_orig = base_twla._twla_gpu_gemm
    cand_orig = cand_twla._twla_gpu_gemm
    if portable:
        base_twla._twla_gpu_gemm = lambda: None
        cand_twla._twla_gpu_gemm = lambda: None
    try:
        base_out = run(base_kernel)
        cand_out = run(cand_kernel)
        parity = _check_outputs(base_out, cand_out)
        del base_out, cand_out
        def base_fn():
            return run(base_kernel)

        def cand_fn():
            return run(cand_kernel)
        live_before = _live_peak_mib(base_fn, (x,))
        live_after = _live_peak_mib(cand_fn, (x,))
        cuda_before = _cuda_peak_mib(base_fn) if device.type == "cuda" else float("nan")
        cuda_after = _cuda_peak_mib(cand_fn) if device.type == "cuda" else float("nan")
        result = ab(
            base_fn,
            cand_fn,
            rounds=rounds,
            iters=iters,
            warmup=2,
            warm_gpu_seconds=1.0 if device.type == "cuda" else 0.0,
            warm_gpu_device=device if device.type == "cuda" else None,
        )
    finally:
        base_twla._twla_gpu_gemm = base_orig
        cand_twla._twla_gpu_gemm = cand_orig
    print(
        f"{label:42s} live {live_before:7.1f} -> {live_after:7.1f} MiB"
        f" | cuda {cuda_before:7.1f} -> {cuda_after:7.1f} MiB"
        f" | {format_result('', result).lstrip(': ')}"
        f" | parity {parity}"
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
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable for this device")
    base_twla = _load_baseline(Path(args.baseline_root))
    import gptqmodel.nn_modules.qlinear.twla as cand_twla

    for case in CASES:
        _bench_case(
            device,
            base_twla.TwlaTorchLinear,
            cand_twla.TwlaTorchLinear,
            base_twla,
            cand_twla,
            case,
            args.rounds,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
