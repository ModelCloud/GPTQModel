# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Measure TesseraQ quantization-time transient memory and latency.

Run one tree at a time with the same command; each line reports the median of
``--rounds`` synchronized calls.  Peak memory is the live allocator delta
around the measured call, excluding inputs prepared beforehand.  The optional
``--save-parity`` / ``--check-parity`` pair records and compares the quantized
payloads bitwise across the base and branch trees.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.looper.input_cache import CapturedAttentionMasks, InputCache
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.tesseraq_processor import TesseraQProcessor
from gptqmodel.quantization.config import TesseraQConfig
from gptqmodel.quantization.tesseraq import (
    build_grid,
    finalize,
    hardening_scores,
    initialize_state,
    select_hardening,
    soft_dequant,
)


MIB = 1024 * 1024
DEVICE = torch.device("cpu")
SCENARIOS = [
    "build_grid_2048",
    "init_2048",
    "soft_fwd_2048",
    "soft_fwd_bwd_2048",
    "hardening_2048",
    "finalize_2048",
    "processor_1024",
    "processor_2048",
]


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes of tensors produced during one call."""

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

    def live_bytes(self):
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
        self.peak = max(self.peak, self.live_bytes())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


class _Prepared:
    def __init__(self, callable, ignore=()):
        self.callable = callable
        self.ignore = list(ignore)


def _grid_and_state(weight):
    grid = build_grid(weight, bits=4, group_size=128)
    state = initialize_state(weight, grid)
    return grid, state


def _prepare_processor(size):
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(size, size, bias=False, device=DEVICE)

        def forward(self, hidden):
            return self.proj(hidden)

    torch.manual_seed(11)
    block = Block()
    module = NamedModule(block.proj, "proj", "layers.0.proj", 0)
    batches = [torch.randn(1, 4, size, device=DEVICE) for _ in range(4)]
    with torch.inference_mode():
        targets = [[block(batch)] for batch in batches]

    def callable():
        processor = TesseraQProcessor(
            tokenizer=None,
            qcfg=TesseraQConfig(
                bits=4,
                group_size=128,
                rounds=1,
                thresholds=(0.8,),
                iterations=1,
                batch_size=4,
                learning_rate=1e-3,
                optimize_scale=True,
                seed=42,
            ),
            calibration=None,
        )
        processor.preprocess(module)
        processor._optimize_layer(
            layer_index=0,
            pristine=block,
            noisy_inputs=[[batch] for batch in batches],
            clean_inputs=[[batch] for batch in batches],
            layer_kwargs=[{} for _ in batches],
            targets=targets,
            layer_module=block,
            position_ids=None,
            attention_masks=None,
        )
        return processor._layer_results["layers.0.proj"]

    return _Prepared(callable)


def _prepare(name):
    if name in (
        "build_grid_2048",
        "init_2048",
        "soft_fwd_2048",
        "soft_fwd_bwd_2048",
        "hardening_2048",
        "finalize_2048",
    ):
        weight = torch.randn(2048, 2048, device=DEVICE)
        if name == "build_grid_2048":
            return _Prepared(lambda: build_grid(weight, 4, 128), [weight])
        grid, state = _grid_and_state(weight)
        if name == "init_2048":
            return _Prepared(
                lambda: initialize_state(weight, grid),
                [weight, grid.scale, grid.zero, grid.g_idx],
            )
        if name in ("soft_fwd_2048", "soft_fwd_bwd_2048"):
            state.nu.requires_grad_(True)
            state.v.requires_grad_(True)
            if name == "soft_fwd_2048":

                def callable():
                    return soft_dequant(weight, grid, state)
            else:

                def callable():
                    state.nu.grad = None
                    state.v.grad = None
                    output = soft_dequant(weight, grid, state)
                    output.sum().backward()
                    return output

            ignore = [
                weight,
                grid.scale,
                grid.zero,
                grid.g_idx,
                state.nu,
                state.v,
                state.hard_mask,
                state.hard_code,
            ]
            return _Prepared(callable, ignore)
        if name == "hardening_2048":
            ignore = [
                weight,
                grid.scale,
                grid.zero,
                grid.g_idx,
                state.nu,
                state.v,
                state.hard_mask,
                state.hard_code,
            ]
            return _Prepared(lambda: select_hardening(state, 0.8), ignore)
        if name == "finalize_2048":
            ignore = [
                weight,
                grid.scale,
                grid.zero,
                grid.g_idx,
                state.nu,
                state.v,
                state.hard_mask,
                state.hard_code,
            ]
            return _Prepared(lambda: finalize(weight, grid, state), ignore)
    if name in ("processor_1024", "processor_2048"):
        return _prepare_processor(int(name.split("_")[1]))
    raise ValueError(name)


def _gpu_peak(callable):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    started = time.perf_counter()
    result = callable()
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - started) * 1000.0
    peak = (torch.cuda.max_memory_allocated() - baseline) / MIB
    del result
    return peak, elapsed


def _cpu_peak(callable, ignore):
    probe = _LiveBytesProbe(ignore)
    started = time.perf_counter()
    with probe:
        result = callable()
    elapsed = (time.perf_counter() - started) * 1000.0
    del result
    return probe.peak / MIB, elapsed


def _measure(name, device, rounds):
    prepared = _prepare(name)
    prepared.callable()
    del prepared
    peaks, times = [], []
    for _ in range(rounds):
        prepared = _prepare(name)
        if device == "cuda":
            peak, elapsed = _gpu_peak(prepared.callable)
        else:
            peak, elapsed = _cpu_peak(prepared.callable, prepared.ignore)
        peaks.append(peak)
        times.append(elapsed)
        del prepared
    return statistics.median(peaks), statistics.median(times), peaks, times


def _parity_payload(device):
    """Deterministic math and processor payload used for cross-tree parity."""
    generator = torch.Generator().manual_seed(7)
    weight = torch.round(torch.randn((24, 40), generator=generator) * 8.0) / 8.0
    weight = weight.to(device)
    grid = build_grid(weight, bits=4, group_size=8)
    state = initialize_state(weight, grid)
    payload = {"soft": soft_dequant(weight, grid, state).cpu()}
    hard = state
    for index, threshold in enumerate((0.8, 0.5, 0.2)):
        hard = select_hardening(hard, threshold)
        payload[f"mask_{index}"] = hard.hard_mask.cpu()
        payload[f"code_{index}"] = hard.hard_code.cpu()
        payload[f"scores_{index}"] = hardening_scores(hard).cpu()
    result = finalize(weight, grid, hard)
    for name in ("codes", "scales", "zeros", "g_idx", "dequantized"):
        payload[f"final_{name}"] = getattr(result, name).cpu()
    return payload


def _run_processor_fixture(device):
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj1 = torch.nn.Linear(24, 20, bias=True, device=device)
            self.proj2 = torch.nn.Linear(20, 12, bias=False, device=device)

        def forward(self, hidden):
            return self.proj2(torch.relu(self.proj1(hidden)))

    torch.manual_seed(13)
    block = Block()
    with torch.no_grad():
        for parameter in block.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.2)
    inputs = [torch.randn(1, 3, 24, device=device) for _ in range(4)]
    masks = CapturedAttentionMasks()
    for index in range(4):
        keep = torch.tensor([[True, index % 2 == 0, False]], device=device)
        masks.capture(None, keep)
    with torch.inference_mode():
        targets = [[block(item)] for item in inputs]
    processor = TesseraQProcessor(
        tokenizer=None,
        qcfg=TesseraQConfig(
            bits=3,
            group_size=6,
            rounds=2,
            thresholds=(0.7, 0.25),
            iterations=2,
            batch_size=3,
            learning_rate=1e-2,
            scale_learning_rate=1e-2,
            optimize_scale=True,
            seed=9,
        ),
        calibration=None,
    )
    for name, module in (("proj1", block.proj1), ("proj2", block.proj2)):
        processor.preprocess(NamedModule(module, name, f"layers.0.{name}", 0))
    processor.receive_pristine_layer_module(layer_index=0, layer_module=block)
    processor.receive_input_cache(
        InputCache(
            [[item] for item in inputs],
            [{} for _ in inputs],
            [None for _ in inputs],
            [None for _ in inputs],
        )
    )
    processor.clean_group_layer_inputs(layer_index=0, layer_inputs=[[item] for item in inputs])
    processor.receive_layer_forward_context(
        layer_index=0,
        layer_inputs=[[item] for item in inputs],
        layer_input_kwargs=[{} for _ in inputs],
        layer_outputs=targets,
        attention_masks=masks,
        layer_module=block,
    )
    payload = {}
    for key in ("layers.0.proj1", "layers.0.proj2"):
        result = processor._layer_results[key]
        for field in ("codes", "scales", "zeros", "g_idx", "dequantized"):
            payload[f"{key}_{field}"] = getattr(result, field).cpu()
        payload[f"{key}_loss_before"] = torch.tensor(result.loss_before)
        payload[f"{key}_loss_after"] = torch.tensor(result.loss_after)
    return payload


def _bit_equal(actual, expected):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False
    if actual.is_floating_point():
        width = actual.element_size()
        view = {2: torch.int16, 4: torch.int32, 8: torch.int64}[width]
        return torch.equal(
            actual.contiguous().reshape(-1).view(view),
            expected.contiguous().reshape(-1).view(view),
        )
    return torch.equal(actual, expected)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--scenarios", default=",".join(SCENARIOS))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--out", default="")
    parser.add_argument("--save-parity", default="")
    parser.add_argument("--check-parity", default="")
    args = parser.parse_args()
    global DEVICE
    DEVICE = torch.device(args.device)
    if args.device == "cpu":
        torch.set_num_threads(8)
    if args.save_parity:
        payload = _parity_payload(DEVICE)
        payload.update(_run_processor_fixture(DEVICE))
        torch.save(payload, args.save_parity)
        print(f"saved {len(payload)} parity tensors to {args.save_parity}")
        return
    if args.check_parity:
        expected = torch.load(args.check_parity, weights_only=True)
        actual = _parity_payload(DEVICE)
        actual.update(_run_processor_fixture(DEVICE))
        mismatches = [key for key in sorted(expected) if not _bit_equal(actual[key], expected[key])]
        if mismatches:
            raise SystemExit(f"parity mismatches: {mismatches}")
        print(f"parity ok: {len(expected)} tensors matched bitwise")
        return
    names = [name for name in args.scenarios.split(",") if name]
    results = {}
    for name in names:
        peak, elapsed, peaks, times = _measure(name, args.device, args.rounds)
        results[name] = {
            "peak_mib": peak,
            "ms": elapsed,
            "peak_runs": peaks,
            "ms_runs": times,
        }
        print(f"{name:22s} peak {peak:8.2f} MiB  median {elapsed:9.2f} ms", flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump({"device": args.device, "results": results}, handle, indent=2)


if __name__ == "__main__":
    main()
