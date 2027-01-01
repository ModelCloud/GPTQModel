#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare Astro preprocessing peak scratch and latency before and after.

Both arms run in one process.  The baseline ``astro_preprocess`` is loaded
from ``--baseline-root`` (a checkout of the base commit), and the candidate is
the working tree.  Peak GPU memory is ``torch.cuda.max_memory_allocated``
above the resident weight and Hessian; CPU peak is live tensor storage from a
``TorchDispatchMode`` probe.  Latency uses ``scripts/bench_ab.py``.

Usage:
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_astro_scratch.py --baseline-root /path/to/base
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

from gptqmodel.quantization.astro import astro_preprocess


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
    path = Path(root).resolve() / "gptqmodel/quantization/astro.py"
    spec = importlib.util.spec_from_file_location(
        "gptqmodel.quantization._astro_baseline", path
    )
    module = importlib.util.module_from_spec(spec)
    module.__package__ = "gptqmodel.quantization"
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.astro_preprocess


def _gpu_peak(fn):
    out = fn()
    del out
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - baseline) / MIB
    return peak, out


def _cpu_peak(fn, ignore):
    probe = _LiveBytesProbe(ignore)
    with probe:
        out = fn()
    return probe.peak / MIB, out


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
    factory,
    *,
    device,
    rounds,
    iters,
    cpu,
):
    base_fn, cand_fn, ignore = factory(device)

    if cpu:
        base_peak, base_out = _cpu_peak(base_fn, ignore)
        cand_peak, cand_out = _cpu_peak(cand_fn, ignore)
        result = ab(
            base_fn,
            cand_fn,
            rounds=rounds,
            iters=iters,
            warmup=1,
            warm_gpu_seconds=0,
            sync=lambda: None,
        )
    else:
        base_peak, base_out = _gpu_peak(base_fn)
        cand_peak, cand_out = _gpu_peak(cand_fn)
        result = ab(
            base_fn,
            cand_fn,
            rounds=rounds,
            iters=iters,
            warmup=1,
            warm_gpu_seconds=0.5,
        )
    parity = _relative_error(cand_out, base_out)
    print(
        f"{label:32} peak {base_peak:8.2f} -> {cand_peak:8.2f} MiB  "
        f"{format_result('', result).strip()}  parity={parity}"
    )
    del base_out, cand_out


GPU_CASES = (
    ("qkv 16384x1024 it2", 16384, 1024, 2, 128, 6, 4),
    ("qkv 16384x1024 it20", 16384, 1024, 20, 128, 5, 2),
    ("wide 8192x2048 it2", 8192, 2048, 2, 128, 6, 4),
    ("square 4096x4096 it2", 4096, 4096, 2, 128, 6, 4),
    ("mlp 14336x4096 it2", 14336, 4096, 2, 128, 5, 2),
    ("down 4096x14336 it1", 4096, 14336, 1, 128, 4, 1),
)

CPU_CASES = (
    ("qkv 4096x1024 it2", 4096, 1024, 2, 128, 5, 3),
    ("wide 1024x2048 it2", 1024, 2048, 2, 128, 5, 3),
)


def _inputs(rows, columns, device, cpu):
    generator = torch.Generator(device="cpu").manual_seed(20270101)
    dtype = torch.float32 if cpu else torch.float16
    weight = torch.randn((rows, columns), generator=generator, dtype=dtype).to(device)
    factor = torch.randn((columns, columns), generator=generator, dtype=torch.float32).to(
        device
    )
    hessian = factor.T @ factor + torch.eye(columns, dtype=torch.float32, device=device)
    del factor
    return weight, hessian


def _make_case(base_preprocess, rows, columns, iterations, group_size, device, cpu):
    weight, hessian = _inputs(rows, columns, device, cpu)

    def base_fn():
        return base_preprocess(
            weight,
            hessian,
            beta=1e-3,
            iterations=iterations,
            group_size=group_size,
            device=device,
        )

    def cand_fn():
        return astro_preprocess(
            weight,
            hessian,
            beta=1e-3,
            iterations=iterations,
            group_size=group_size,
            device=device,
        )

    return (lambda _device: (base_fn, cand_fn, (weight, hessian)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--baseline-root", required=True)
    parser.add_argument("--cpu-rounds", type=int, default=4)
    parser.add_argument("--skip-cpu", action="store_true")
    parser.add_argument("--skip-gpu", action="store_true")
    parser.add_argument(
        "--case", action="append", default=None, help="limit to matching label substring"
    )
    args = parser.parse_args()

    base_preprocess = _load_baseline(args.baseline_root)
    device = torch.device(args.device)
    if not args.skip_gpu:
        if device.type == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA is unavailable")
        if device.type == "cuda":
            torch.cuda.set_device(device)
        print(
            f"device={torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu'} "
            f"torch={torch.__version__}"
        )
        for label, rows, cols, iters, group, rounds, bench_iters in GPU_CASES:
            if args.case and not any(token in label for token in args.case):
                continue
            factory = _make_case(
                base_preprocess, rows, cols, iters, group, device, cpu=False
            )
            _run_case(
                label,
                factory,
                device=device,
                rounds=rounds,
                iters=bench_iters,
                cpu=False,
            )

    if not args.skip_cpu:
        torch.set_num_threads(4)
        print(f"cpu threads={torch.get_num_threads()}")
        cpu = torch.device("cpu")
        for label, rows, cols, iters, group, rounds, bench_iters in CPU_CASES:
            if args.case and not any(token in label for token in args.case):
                continue
            factory = _make_case(
                base_preprocess, rows, cols, iters, group, cpu, cpu=True
            )
            _run_case(
                label,
                factory,
                device=cpu,
                rounds=min(rounds, args.cpu_rounds),
                iters=bench_iters,
                cpu=True,
            )


if __name__ == "__main__":
    main()
