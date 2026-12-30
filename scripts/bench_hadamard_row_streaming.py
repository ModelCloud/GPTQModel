#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare row-streamed Hadamard scratch and latency before and after tiling.

Both arms run in one process: the baseline arm loads
``gptqmodel/quantization/rotation/hadamard_utils.py`` from ``--baseline-root``
(a checkout of the base commit), and the candidate arm uses the working tree.
CPU peak is live tensor storage from a ``TorchDispatchMode`` probe with the
inputs excluded; CUDA peak is ``torch.cuda.max_memory_allocated() - baseline``
over the inputs.  Latency uses ``scripts/bench_ab.py`` with alternating arms.

Example:
    CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_hadamard_row_streaming.py \
        --baseline-root /root/gptqmodel-agents/r11/hadamard_residual_base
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
    spec = importlib.util.spec_from_file_location("_r11_baseline_hadamard_utils", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["_r11_baseline_hadamard_utils"] = module
    spec.loader.exec_module(module)
    return module


def _cpu_peak(fn, ignore=()):
    probe = _LiveBytesProbe(ignore)
    with probe, torch.inference_mode():
        out = fn()
    return probe._peak / MIB, out


def _cuda_peak(fn):
    with torch.inference_mode():
        fn()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        out = fn()
        torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - baseline) / MIB, out


def _parity(candidate_out, baseline_out):
    if candidate_out.shape != baseline_out.shape or candidate_out.dtype != baseline_out.dtype:
        return "shape/dtype mismatch"
    return "bitwise" if torch.equal(candidate_out, baseline_out) else "mismatch"


def _run_case(label, baseline_fn, candidate_fn, *, cpu, rounds, iters, ignore=(), parity=True):
    if cpu:
        base_peak, base_out = _cpu_peak(baseline_fn, ignore)
        cand_peak, cand_out = _cpu_peak(candidate_fn, ignore)
        result = ab(
            baseline_fn,
            candidate_fn,
            rounds=rounds,
            iters=iters,
            warmup=1,
            warm_gpu_seconds=0,
            sync=lambda: None,
        )
    else:
        base_peak, base_out = _cuda_peak(baseline_fn)
        cand_peak, cand_out = _cuda_peak(candidate_fn)
        result = ab(
            baseline_fn,
            candidate_fn,
            rounds=rounds,
            iters=iters,
            warmup=2,
            warm_gpu_seconds=0.5,
        )
    parity_text = _parity(cand_out, base_out) if parity else "n/a"
    print(
        f"{label:44s} peak {base_peak:8.2f} -> {cand_peak:8.2f} MiB  "
        f"{format_result('', result).strip()}  parity={parity_text}"
    )


def _online(module, x, factor, order):
    return module.apply_online_hadamard(x, True, False, factor, order)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--baseline-root", required=True)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--cpu-rounds", type=int, default=4)
    parser.add_argument("--cpu-iters", type=int, default=1)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--skip-cpu", action="store_true")
    parser.add_argument("--skip-cuda", action="store_true")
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

    if cuda and not args.skip_cuda:
        print("\n# CUDA mixed-width online Hadamard")
        for rows in (1, 16, 2048, 4096):
            width = 11008
            x = torch.randn(rows, width, dtype=torch.bfloat16, device=device)
            factor, order = candidate.get_hadK(width)
            factor = factor.to(device=device, dtype=x.dtype)
            _run_case(
                f"cuda mixed bf16 M={rows} W={width}",
                lambda: _online(baseline, x, factor, order),
                lambda: _online(candidate, x, factor, order),
                cpu=False,
                rounds=args.rounds,
                iters=args.iters,
            )
            del x, factor
            torch.cuda.empty_cache()

        print("\n# CUDA portable power-of-two Hadamard")
        for rows in (16, 4096):
            width = 4096
            x = torch.randn(rows, width, dtype=torch.float16, device=device)
            _run_case(
                f"cuda portable fp16 M={rows} W={width}",
                lambda: baseline.matmul_hadU_cuda(x, None, 1, portable=True),
                lambda: candidate.matmul_hadU_cuda(x, None, 1, portable=True),
                cpu=False,
                rounds=args.rounds,
                iters=args.iters,
            )
            del x
            torch.cuda.empty_cache()

        print("\n# CUDA exact weight and folded-weight Hadamard")
        linear = torch.nn.Linear(11008, 4096, bias=False, dtype=torch.float16, device=device)
        _run_case(
            "cuda apply_exact_had 11008->4096 fp16",
            lambda: baseline.apply_exact_had_to_linear(linear, had_dim=-1, output=False),
            lambda: candidate.apply_exact_had_to_linear(linear, had_dim=-1, output=False),
            cpu=False,
            rounds=args.rounds,
            iters=args.iters,
            parity=False,
        )
        del linear
        weight = torch.randn(11008, 4096, dtype=torch.float16, device=device)
        factor, order = candidate.get_hadK(11008)
        factor = factor.to(device=device, dtype=weight.dtype)
        _run_case(
            "cuda fold online Hadamard 11008x4096 fp16",
            lambda: baseline.fold_online_hadamard_weight(
                weight,
                online_full_had=True,
                online_partial_had=False,
                had_K=factor,
                K=order,
            ),
            lambda: candidate.fold_online_hadamard_weight(
                weight,
                online_full_had=True,
                online_partial_had=False,
                had_K=factor,
                K=order,
            ),
            cpu=False,
            rounds=args.rounds,
            iters=args.iters,
        )
        del weight, factor
        torch.cuda.empty_cache()

    if not args.skip_cpu:
        print("\n# CPU portable and mixed-width Hadamard")
        for rows in (16, 4096):
            width = 4096
            x = torch.randn(rows, width, dtype=torch.float16)
            _run_case(
                f"cpu portable fp16 M={rows} W={width}",
                lambda: baseline._TorchHadamardTransform.hadamard_transform(x, 1 / 64),
                lambda: candidate._TorchHadamardTransform.hadamard_transform(x, 1 / 64),
                cpu=True,
                rounds=args.cpu_rounds,
                iters=args.cpu_iters,
                ignore=(x,),
            )
            del x
        for rows in (16, 2048):
            width = 11008
            x = torch.randn(rows, width, dtype=torch.bfloat16)
            factor, order = candidate.get_hadK(width)
            factor = factor.to(dtype=x.dtype)
            _run_case(
                f"cpu mixed bf16 M={rows} W={width}",
                lambda: _online(baseline, x, factor, order),
                lambda: _online(candidate, x, factor, order),
                cpu=True,
                rounds=args.cpu_rounds,
                iters=args.cpu_iters,
                ignore=(x, factor),
            )
            del x, factor


if __name__ == "__main__":
    main()
