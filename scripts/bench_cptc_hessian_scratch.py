#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare CPTC Hessian sketch scratch before and after chunking.

Both arms run in one process. The baseline ``HessianSketch`` is loaded from
``--baseline-root`` (a checkout of the base commit), and the candidate is the
working tree. Peak GPU memory is ``torch.cuda.max_memory_allocated`` over the
resident sketch and inputs; CPU peak is live tensor storage from a
``TorchDispatchMode`` probe. Latency uses ``scripts/bench_ab.py``.

Usage:
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_cptc_hessian_scratch.py --baseline-root /tmp/base
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import weakref
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode


try:
    from scripts.bench_ab import ab, format_result
except ImportError:  # direct invocation without PYTHONPATH=.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.bench_ab import ab, format_result

from gptqmodel.quantization.cptc_hessian import HessianSketch


MIB = 1024 * 1024


class _LiveBytesProbe(TorchDispatchMode):
    """Track peak live tensor storage allocated during one CPU call."""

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
        for ptr in [p for p, (ref, _) in self._refs.items() if ref() is None]:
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
        self.peak = max(self.peak, self.live_bytes())

    def live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _load_baseline(root: str):
    path = Path(root).resolve() / "gptqmodel/quantization/cptc_hessian.py"
    spec = importlib.util.spec_from_file_location(
        "gptqmodel.quantization._cptc_hessian_baseline", path
    )
    module = importlib.util.module_from_spec(spec)
    module.__package__ = "gptqmodel.quantization"
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.HessianSketch


def _gpu_peak(fn):
    fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - baseline) / MIB


def _cpu_peak(fn, ignore):
    probe = _LiveBytesProbe(ignore)
    with probe:
        fn()
    return probe.peak / MIB


def _relative_error(a: torch.Tensor, b: torch.Tensor) -> str:
    if a.shape != b.shape or a.dtype != b.dtype:
        return "shape/dtype mismatch"
    if torch.equal(a, b):
        return "bitwise"
    ref = b.detach().cpu().double()
    cur = a.detach().cpu().double()
    return f"rel={((cur - ref).norm() / ref.norm().clamp_min(1e-12)).item():.2e}"


def _run_case(
    label,
    base_cls,
    cand_cls,
    tokens,
    in_features,
    out_features,
    dtype,
    *,
    device,
    rounds,
    iters,
    cpu,
):
    generator = torch.Generator(device="cpu").manual_seed(20261231)
    x = torch.randn((tokens, in_features), generator=generator).to(
        device=device, dtype=dtype
    )
    dy = torch.randn((tokens, out_features), generator=generator).to(
        device=device, dtype=dtype
    )
    base_sketch = base_cls.empty(in_features, out_features, device)
    cand_sketch = cand_cls.empty(in_features, out_features, device)

    def base_fn():
        base_sketch.add(x[None], dy[None])

    def cand_fn():
        cand_sketch.add(x[None], dy[None])

    if cpu:
        ignore = (x, dy, base_sketch.input, base_sketch.output, cand_sketch.input, cand_sketch.output)
        base_peak = _cpu_peak(base_fn, ignore)
        cand_peak = _cpu_peak(cand_fn, ignore)
        result = ab(
            base_fn, cand_fn, rounds=rounds, iters=iters, warmup=2,
            warm_gpu_seconds=0, sync=lambda: None,
        )
    else:
        base_peak = _gpu_peak(base_fn)
        cand_peak = _gpu_peak(cand_fn)
        result = ab(
            base_fn, cand_fn, rounds=rounds, iters=iters, warmup=2,
            warm_gpu_seconds=0.5,
        )
    parity_in = _relative_error(cand_sketch.input, base_sketch.input)
    parity_out = _relative_error(cand_sketch.output, base_sketch.output)
    print(
        f"{label:38} peak {base_peak:8.2f} -> {cand_peak:8.2f} MiB  "
        f"{format_result('', result).strip()}  "
        f"parity input={parity_in} output={parity_out}"
    )


GPU_CASES = (
    ("short decode 1x4096->11008", 1, 4096, 11008),
    ("short decode 16x4096->11008", 16, 4096, 11008),
    ("short prefill 512x4096->11008", 512, 4096, 11008),
    ("short prefill 2048x4096->11008", 2048, 4096, 11008),
    ("short prefill 2048x11008->4096", 2048, 11008, 4096),
    ("short boundary 4095x4096->11008", 4095, 4096, 11008),
    ("direct prefill 4096x4096->11008", 4096, 4096, 11008),
    ("direct prefill 4096x11008->4096", 4096, 11008, 4096),
    ("direct prefill 8192x4096->11008", 8192, 4096, 11008),
)

CPU_CASES = (
    ("short 1024x2048->4096", 1024, 2048, 4096),
    ("direct 4096x2048->2048", 4096, 2048, 2048),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--baseline-root", required=True)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--cpu-rounds", type=int, default=4)
    parser.add_argument("--cpu-iters", type=int, default=3)
    parser.add_argument("--skip-cpu", action="store_true")
    parser.add_argument(
        "--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32")
    )
    args = parser.parse_args()

    dtype = getattr(torch, args.dtype)
    base_cls = _load_baseline(args.baseline_root)
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable")
        torch.cuda.set_device(device)
        print(
            f"device={torch.cuda.get_device_name(device)} "
            f"torch={torch.__version__} dtype={args.dtype}"
        )
        for label, tokens, k, n in GPU_CASES:
            _run_case(
                label, base_cls, HessianSketch, tokens, k, n, dtype,
                device=device, rounds=args.rounds, iters=args.iters, cpu=False,
            )

    if not args.skip_cpu:
        torch.set_num_threads(4)
        print(f"cpu threads={torch.get_num_threads()} dtype={args.dtype}")
        for label, tokens, k, n in CPU_CASES:
            _run_case(
                label, base_cls, HessianSketch, tokens, k, n, dtype,
                device=torch.device("cpu"), rounds=args.cpu_rounds,
                iters=args.cpu_iters, cpu=True,
            )


if __name__ == "__main__":
    main()
