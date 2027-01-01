#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure Paro grouped best-state snapshot scratch before and after.

The candidate arm runs the current checkout.  The baseline arm loads the
pre-change ``paro_processor`` module from ``--baseline-root`` under a private
module name while resolving its unchanged dependencies from this checkout.
Latency uses the alternating protocol in ``scripts/bench_ab.py``; peak memory
alternates the arms as well and reports the largest additional tensor storage
or CUDA allocation observed during the measured call.
"""

from __future__ import annotations

import argparse
import sys
import types
import weakref
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.looper.paro_processor import ParoProcessor
from scripts.bench_ab import ab


ACTIVE_PREFIXES = ("q", "k", "v", "o", "gate", "up", "down")


def _load_baseline_processor(root: Path):
    path = root / "gptqmodel/looper/paro_processor.py"
    module = types.ModuleType("gptqmodel.looper._base_paro_processor")
    module.__package__ = "gptqmodel.looper"
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    exec(compile(path.read_text(), str(path), "exec"), module.__dict__)
    return module


class _LiveStorageProbe(TorchDispatchMode):
    """Peak additional live Torch storage created during one call."""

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
        for ptr in [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[ptr]

    def _track(self, result):
        tensors = []
        if isinstance(result, torch.Tensor):
            tensors = [result]
        elif isinstance(result, (tuple, list)):
            tensors = [item for item in result if isinstance(item, torch.Tensor)]
        self._clean()
        for tensor in tensors:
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


class _Layer(nn.Module):
    def __init__(self, device: torch.device):
        super().__init__()
        for name, out_features, in_features in (
            ("q", 4096, 4096),
            ("k", 4096, 4096),
            ("v", 4096, 4096),
            ("o", 4096, 4096),
            ("gate", 14336, 4096),
            ("up", 14336, 4096),
            ("down", 4096, 14336),
        ):
            linear = nn.Linear(
                in_features,
                out_features,
                bias=False,
                device="meta",
                dtype=torch.float32,
            ).to_empty(device=device)
            setattr(self, name, linear)


def _state_tensors(layer: nn.Module) -> list[torch.Tensor]:
    return [tensor for tensor in layer.state_dict().values() if isinstance(tensor, torch.Tensor)]


def _snapshot_kwargs(target_device):
    return {
        "active_prefixes": ACTIVE_PREFIXES,
        "target_device": target_device,
        "target_dtype": torch.float32,
    }


def _cuda_peak_delta(fn) -> int:
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del result
    return peak


def _cpu_live_peak(fn, ignore) -> int:
    probe = _LiveStorageProbe(ignore=ignore)
    with probe:
        result = fn()
    peak = probe.peak
    del result
    return peak


def _run_peak(fn, device, ignore=()):
    if device.type == "cuda":
        return _cuda_peak_delta(fn)
    return _cpu_live_peak(fn, ignore)


def _measure_case(
    name: str,
    base_proc,
    cand_proc,
    layer: nn.Module,
    *,
    target_device,
    refresh: bool,
    device: torch.device,
    rounds: int,
    iters: int,
):
    kwargs = _snapshot_kwargs(target_device)
    source_tensors = _state_tensors(layer)

    def base_call(snapshot=None):
        return base_proc._snapshot_group_best_state(layer, **kwargs)

    def cand_call(snapshot=None):
        return cand_proc._snapshot_group_best_state(layer, **kwargs, snapshot=snapshot)

    def prepare():
        base_snapshot = base_call()
        cand_snapshot = cand_call()
        return base_snapshot, cand_snapshot

    if refresh:
        base_state = [None]
        cand_state = [None]
        base_state[0], cand_state[0] = prepare()

        def base_fn():
            base_state[0] = base_call()
            return base_state[0]

        def cand_fn():
            cand_state[0] = cand_call(cand_state[0])
            return cand_state[0]

        base_ignore = source_tensors + list(base_state[0].values())
        cand_ignore = source_tensors + list(cand_state[0].values())
    else:
        def base_fn():
            return base_call()

        def cand_fn():
            return cand_call()

        base_ignore = source_tensors
        cand_ignore = source_tensors

    base_peaks = []
    cand_peaks = []
    peak_device = (
        torch.device("cpu")
        if target_device is not None and torch.device(target_device).type == "cpu"
        else device
    )
    for round_index in range(rounds):
        order = (("base", base_fn, base_ignore), ("cand", cand_fn, cand_ignore))
        if round_index % 2:
            order = tuple(reversed(order))
        for arm, fn, ignore in order:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            peak = _run_peak(fn, peak_device, ignore)
            if arm == "base":
                base_peaks.append(peak)
            else:
                cand_peaks.append(peak)
        if refresh:
            # Refresh each arm's held snapshot so the next round starts from the
            # same old-snapshot-plus-new-allocation condition.
            base_state[0], cand_state[0] = prepare()
            base_ignore = source_tensors + list(base_state[0].values())
            cand_ignore = source_tensors + list(cand_state[0].values())

    base_median = sorted(base_peaks)[len(base_peaks) // 2]
    cand_median = sorted(cand_peaks)[len(cand_peaks) // 2]

    def base_timed():
        return base_call()

    def cand_timed():
        return cand_call()

    if refresh:
        base_state[0], cand_state[0] = prepare()

        def base_timed():
            base_state[0] = base_call()
            return base_state[0]

        def cand_timed():
            cand_state[0] = cand_call(cand_state[0])
            return cand_state[0]

    sync = torch.cuda.synchronize if device.type == "cuda" else None
    result = ab(
        base_timed,
        cand_timed,
        rounds=rounds,
        iters=iters,
        warmup=1,
        warm_gpu_seconds=0.5,
        warm_gpu_device=device if device.type == "cuda" else None,
        sync=sync,
    )
    print(
        f"{name}: peak base {base_median / 1048576:.2f} MiB  "
        f"candidate {cand_median / 1048576:.2f} MiB  "
        f"saved {(base_median - cand_median) / 1048576:.2f} MiB  "
        f"| latency base {result.baseline.median:.4f} ms  "
        f"candidate {result.candidate.median:.4f} ms  "
        f"noise {result.noise_floor * 100:.1f}%  {result.verdict()}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--iters", type=int, default=4)
    args = parser.parse_args(argv)
    if args.rounds < 4:
        parser.error("--rounds must be at least 4")
    if args.iters < 1:
        parser.error("--iters must be positive")

    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.cuda.set_device(device)

    baseline_module = _load_baseline_processor(args.baseline_root)
    base_proc = object.__new__(baseline_module.ParoProcessor)
    cand_proc = object.__new__(ParoProcessor)
    layer = _Layer(device)

    for name, target_device, refresh in (
        ("initial_gpu_to_cpu", torch.device("cpu"), False),
        ("refresh_gpu_to_cpu", torch.device("cpu"), True),
        ("initial_gpu_to_gpu", None, False),
        ("refresh_gpu_to_gpu", None, True),
    ):
        _measure_case(
            name,
            base_proc,
            cand_proc,
            layer,
            target_device=target_device,
            refresh=refresh,
            device=device,
            rounds=args.rounds,
            iters=args.iters,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
