#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare mixed Hadamard repair transient scratch before and after tiling.

Both arms run in one process.  The baseline arm loads
``gptqmodel/quantization/rotation/hadamard_utils.py`` from
``--baseline-root`` (a checkout of the base commit); the candidate arm uses the
working tree.  CPU peak is live tensor storage from a ``TorchDispatchMode``
probe with inputs excluded.  CUDA peak is
``torch.cuda.max_memory_allocated() - baseline`` over the inputs.  Latency uses
``scripts/bench_ab.py``.

The ``fallback`` cases disable the native repair kernel for both arms so the
FP64 repair path (CPU, ROCm, pre-SM80, tracing) can be compared directly.

Usage:
    CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_hadamard_repair_scratch.py \
        --baseline-root /root/gptqmodel-agents/r10/base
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

from gptqmodel.quantization.rotation import hadamard_utils as candidate


MIB = 1024 * 1024


class _LiveBytesProbe(TorchDispatchMode):
    """Track peak live tensor storage allocated during one CPU call."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self._peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        for ptr in [p for p, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[ptr]

    def _live(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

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
        self._peak = max(self._peak, self._live())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _load_baseline_module(root: str):
    path = Path(root).resolve() / "gptqmodel" / "quantization" / "rotation" / "hadamard_utils.py"
    spec = importlib.util.spec_from_file_location("_r10_baseline_hadamard_utils", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["_r10_baseline_hadamard_utils"] = module
    spec.loader.exec_module(module)
    return module


def _make_inputs(device, dtype, width, rows, mode):
    factor, order = candidate.get_hadK(width)
    inner = width // order
    if mode == "finite":
        x = torch.randn(rows, width, device=device, dtype=torch.float32).to(dtype)
    else:
        exponent = {torch.float16: 15, torch.bfloat16: 127, torch.float32: 127}[dtype]
        row = (factor[0].double() * 2.0**exponent).repeat_interleave(inner)
        x = row.to(device=device, dtype=dtype).unsqueeze(0).repeat(rows, 1)
    return x, factor.to(device=device, dtype=dtype), order


def _cpu_peak(fn, ignore=()):
    probe = _LiveBytesProbe(ignore)
    with probe, torch.inference_mode():
        out = fn()
    return probe._peak / MIB, out


def _cuda_peak(fn):
    with torch.inference_mode():
        fn()  # compile kernels and prime the cuBLAS handle
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        out = fn()
        torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - baseline) / MIB, out


def _parity(candidate_out, baseline_out):
    if candidate_out.shape != baseline_out.shape or candidate_out.dtype != baseline_out.dtype:
        return "shape/dtype mismatch"
    if torch.equal(candidate_out, baseline_out):
        return "bitwise"
    finite = torch.isfinite(candidate_out)
    if not torch.equal(finite, torch.isfinite(baseline_out)):
        return "nonfinite-mask mismatch"
    if not finite.any():
        return "nonfinite-only"
    ref = baseline_out[finite].double()
    cur = candidate_out[finite].double()
    relative = ((cur - ref).abs() / ref.abs().clamp_min(1e-12)).max().item()
    return f"rel={relative:.2e}"


def _run_case(label, baseline_fn, candidate_fn, *, device, rounds, iters, cpu, ignore=()):
    if cpu:
        base_peak, base_out = _cpu_peak(baseline_fn, ignore)
        cand_peak, cand_out = _cpu_peak(candidate_fn, ignore)
        result = ab(
            baseline_fn, candidate_fn,
            rounds=rounds, iters=iters, warmup=1, warm_gpu_seconds=0, sync=lambda: None,
        )
    else:
        base_peak, base_out = _cuda_peak(baseline_fn)
        cand_peak, cand_out = _cuda_peak(candidate_fn)
        result = ab(
            baseline_fn, candidate_fn,
            rounds=rounds, iters=iters, warmup=2, warm_gpu_seconds=0.5,
        )
    print(
        f"{label:52s} peak {base_peak:8.2f} -> {cand_peak:8.2f} MiB  "
        f"{format_result('', result).strip()}  parity={_parity(cand_out, base_out)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--baseline-root", required=True)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--cpu-rounds", type=int, default=4)
    parser.add_argument("--cpu-iters", type=int, default=1)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--skip-cpu", action="store_true")
    parser.add_argument("--skip-cuda", action="store_true")
    parser.add_argument("--skip-fallback", action="store_true")
    args = parser.parse_args()

    baseline = _load_baseline_module(args.baseline_root)
    if args.cpu_threads:
        torch.set_num_threads(args.cpu_threads)

    device = torch.device(args.device)
    cuda = device.type == "cuda" and torch.cuda.is_available()
    if cuda:
        torch.cuda.set_device(device)
        print(
            f"device={torch.cuda.get_device_name(device)} "
            f"torch={torch.__version__} cpu_threads={torch.get_num_threads()}"
        )
    else:
        print(f"device=cpu torch={torch.__version__} cpu_threads={torch.get_num_threads()}")

    def run(arm, x, factor, order):
        return arm.apply_online_hadamard(x, True, False, factor, order)

    if cuda and not args.skip_cuda:
        print("\n# CUDA native repair kernel")
        for dtype, width, rows, mode in [
            (torch.float16, 5120, 16, "finite"),
            (torch.float16, 11008, 16, "overflow"),
            (torch.bfloat16, 11008, 16, "finite"),
            (torch.float16, 11008, 2048, "finite"),
            (torch.float16, 11008, 8192, "finite"),
            (torch.float16, 11008, 8192, "overflow"),
            (torch.float32, 11008, 2048, "finite"),
        ]:
            x, factor, order = _make_inputs(device, dtype, width, rows, mode)
            _run_case(
                f"cuda {str(dtype).split('.')[-1]:8s} M={rows:<5d} W={width:<5d} {mode}",
                lambda a=baseline: run(a, x, factor, order),
                lambda a=candidate: run(a, x, factor, order),
                device=device, rounds=args.rounds, iters=args.iters, cpu=False,
            )
            del x, factor
            torch.cuda.empty_cache()

        if not args.skip_fallback:
            from gptqmodel_torch import hadamard_cuda

            print("\n# CUDA fallback repair (native repair disabled)")
            original = hadamard_cuda.repair_mixed_output
            hadamard_cuda.repair_mixed_output = lambda *a, **k: None
            try:
                for dtype, width, rows, mode in [
                    (torch.float16, 5120, 2048, "finite"),
                    (torch.float16, 5120, 2048, "overflow"),
                    (torch.float16, 11008, 2048, "overflow"),
                    (torch.float32, 11008, 2048, "overflow"),
                ]:
                    x, factor, order = _make_inputs(device, dtype, width, rows, mode)
                    _run_case(
                        f"cuda-fallback {str(dtype).split('.')[-1]:8s} M={rows:<5d} W={width:<5d} {mode}",
                        lambda a=baseline: run(a, x, factor, order),
                        lambda a=candidate: run(a, x, factor, order),
                        device=device, rounds=args.rounds, iters=max(1, args.iters // 2),
                        cpu=False,
                    )
                    del x, factor
                    torch.cuda.empty_cache()
            finally:
                hadamard_cuda.repair_mixed_output = original

    if not args.skip_cpu:
        print("\n# CPU repair and factor path")
        for dtype, width, rows, mode in [
            (torch.float32, 5120, 16, "finite"),
            (torch.float16, 5120, 16, "overflow"),
            (torch.float32, 11008, 2048, "finite"),
            (torch.float32, 11008, 2048, "overflow"),
            (torch.float16, 11008, 2048, "overflow"),
        ]:
            x, factor, order = _make_inputs("cpu", dtype, width, rows, mode)
            _run_case(
                f"cpu {str(dtype).split('.')[-1]:8s} M={rows:<5d} W={width:<5d} {mode}",
                lambda a=baseline: run(a, x, factor, order),
                lambda a=candidate: run(a, x, factor, order),
                device=device, rounds=args.cpu_rounds, iters=args.cpu_iters,
                cpu=True, ignore=(x, factor),
            )
            del x, factor


if __name__ == "__main__":
    main()
