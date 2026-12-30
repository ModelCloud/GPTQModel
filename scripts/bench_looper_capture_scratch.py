#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Peak live memory and latency for looper capture scratch.

Covers four capture hot paths whose scratch followed the activation size:
the generic all-kept mask gather, GPTQ's per-sample masked copy, AWQ's host
capture staging, AWQ's routed-expert padding scan, and NativeProcessor's
per-sample split.  Each arm performs the same row selection; the candidate
keeps all-kept samples as views and reduces routed rows directly.

Run one process with both arms for an interleaved before/after:

    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_looper_capture_scratch.py --device cuda \
        --case all --batch 1 --seq 2048 --hidden 4096 --rounds 5

Run a single arm on separate trees for a same-command A/B with ``--mode``.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import statistics
import threading
import time
import weakref
from types import SimpleNamespace

import torch
from torch import nn

from gptqmodel.looper.awq_processor import AWQProcessor
from gptqmodel.looper.gptq_processor import GPTQProcessor
from gptqmodel.looper.native_processor import NativeProcessor
from gptqmodel.utils.attn_mask import apply_keep_mask_bt
from gptqmodel.utils.looper_helpers import bind_processor_masks


MIB = 1024 * 1024


def _rss_bytes():
    with open("/proc/self/status", encoding="ascii") as status:
        for line in status:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("VmRSS missing from /proc/self/status")


class _RssPeak:
    def __init__(self):
        self.peak = 0
        self.base = 0
        self._stop = False
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self._stop:
            value = _rss_bytes()
            if value > self.peak:
                self.peak = value
            time.sleep(0.0005)

    def __enter__(self):
        gc.collect()
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except OSError:
            pass
        self.base = _rss_bytes()
        self.peak = self.base
        self._thread.start()
        return self

    def __exit__(self, *_exc):
        self._stop = True
        self._thread.join()
        self.peak = max(self.peak, _rss_bytes())
        return False


def _measure(fn, device, rounds, warmup):
    for _ in range(warmup):
        result = fn()
        del result
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    latencies = []
    peaks = []
    for _ in range(rounds):
        gc.collect()
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
            start = time.perf_counter()
            result = fn()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated() - baseline
            del result
            torch.cuda.empty_cache()
        else:
            with _RssPeak() as rss:
                start = time.perf_counter()
                result = fn()
                elapsed = time.perf_counter() - start
            peak = max(rss.peak - rss.base, 0)
            del result
        gc.collect()
        latencies.append(elapsed)
        peaks.append(peak)

    return {
        "peak_median": statistics.median(peaks),
        "peak_min": min(peaks),
        "peak_max": max(peaks),
        "latency_median": statistics.median(latencies),
        "latency_min": min(latencies),
        "latency_max": max(latencies),
    }


def _bind(processor, mask):
    bind_processor_masks(processor, mask, padding_mask=mask)


def _masked_case(args, device, dtype, *, validate=True):
    x = torch.randn(args.batch, args.seq, args.hidden, dtype=dtype, device=device)
    keep = torch.ones(args.batch, args.seq, dtype=torch.bool, device=device)

    def baseline():
        return x[keep]

    def candidate():
        return apply_keep_mask_bt(x, keep, all_kept=True)

    if validate:
        expected = baseline()
        actual = candidate()
        assert torch.equal(expected, actual)
        del expected, actual
    return baseline, candidate, {"shape": [args.batch, args.seq, args.hidden]}


def _gptq_case(args, device, dtype, *, validate=True):
    layer = nn.Linear(args.hidden, 2, bias=False, device=device, dtype=dtype)
    x = torch.randn(args.batch, args.seq, args.hidden, dtype=dtype, device=device)
    keep = torch.ones(args.batch, args.seq, dtype=torch.bool, device=device)
    processor = GPTQProcessor.__new__(GPTQProcessor)
    processor.tasks = {
        "linear": SimpleNamespace(
            module=layer,
            needs_module_output=False,
            add_batch=lambda *args, **kwargs: None,
        )
    }
    processor._batch_tls = SimpleNamespace(index=0)
    processor._mask_tls = threading.local()
    processor.qcfg = None
    processor._activation_headroom_probe = False
    processor._moe_affinity = None
    processor.preserve_batch_keep_mask = True
    _bind(processor, keep)
    hook = processor.pre_process_fwd_hook("linear")

    def baseline():
        kept = []
        for sample_index in range(x.shape[0]):
            sample_keep = keep[sample_index]
            input_keep = sample_keep.to(device=x.device)
            sample_inp = x[sample_index : sample_index + 1, input_keep, :].contiguous()
            kept.append(sample_inp)
        return kept

    def candidate():
        hook(layer, (x,), None)

    # The legacy arm keeps its copies to return; compare the selected values
    # through the candidate hook before timing.
    if validate:
        captured = []
        task = processor.tasks["linear"]
        original_add = task.add_batch

        def capture(inp, out, batch_index=None):
            captured.append(inp)
            return original_add(inp, out, batch_index=batch_index)

        task.add_batch = capture
        candidate()
        task.add_batch = original_add
        expected = baseline()
        assert len(captured) == len(expected)
        for actual, wanted in zip(captured, expected):
            torch.testing.assert_close(actual, wanted)
        del captured, expected, actual, wanted
    return baseline, candidate, {"shape": [args.batch, args.seq, args.hidden]}


def _awq_processor(device, mask):
    processor = object.__new__(AWQProcessor)
    processor.lock = threading.Lock()
    processor._batch_tls = threading.local()
    processor._batch_tls.index = 0
    processor._mask_tls = threading.local()
    processor._capture_host_cache = {}
    processor._capture_sampled_cache = {}
    processor._capture_host_batch = None
    _bind(processor, mask)
    return processor


def _awq_host_case(args, device, dtype, *, validate=True):
    x = torch.randn(args.batch, args.seq, args.hidden, dtype=dtype, device=device)
    mask = torch.ones(args.batch, args.seq, dtype=torch.bool, device=device)
    processor = _awq_processor(device, mask)

    def baseline():
        # Legacy ``_materialize_host_feature`` body: same bookkeeping and host
        # cache as the candidate, but always boolean-gathers the mask.
        with processor.lock:
            processor._capture_host_cache.clear()
            processor._capture_sampled_cache.clear()
            processor._capture_host_batch = None
        batch_index = processor.current_batch_index()
        if processor._capture_host_batch != batch_index:
            with processor.lock:
                processor._capture_host_cache.clear()
                processor._capture_sampled_cache.clear()
                processor._capture_host_batch = batch_index
        key = processor._capture_share_key(x)
        if key is not None:
            cached = processor._capture_host_cache.get(key)
            if cached is not None and cached[0]() is x:
                return cached[1]
        host = processor._drop_padding_only_rows(x)
        flattened = host.reshape(-1, *host.shape[2:])
        host = flattened[mask.reshape(-1)].contiguous()
        host = host.unsqueeze(0)
        if host.device.type != "cpu":
            host = host.detach().cpu()
        else:
            host = host.detach()
        if key is not None:
            with processor.lock:
                processor._capture_host_cache[key] = (weakref.ref(x), host)
        return host

    def candidate():
        with processor.lock:
            processor._capture_host_cache.clear()
            processor._capture_sampled_cache.clear()
            processor._capture_host_batch = None
        return processor._materialize_host_feature(x)

    if validate:
        expected = baseline()
        actual = candidate()
        assert torch.equal(expected, actual)
        del expected, actual
    return baseline, candidate, {"shape": [args.batch, args.seq, args.hidden]}


def _awq_routed_case(args, device, dtype, *, padded: bool = False, validate=True):
    x = torch.randn(args.rows, args.hidden, dtype=dtype, device=device)
    if padded:
        # The routed subset carries padding rows for this expert.  Keep a
        # quarter of the rows so the compact copy is half the boolean plane.
        x[args.rows // 4 :] = 0
    # A routed subset is smaller than the full [B*S] grid; the mask only marks
    # that padding was present, which triggers the row-zero scan.
    mask = torch.tensor([[True, True, False], [True, False, False]], device=device)
    processor = _awq_processor(device, mask)

    def baseline():
        keep_rows = (x != 0).any(dim=-1)
        if bool(keep_rows.all()):
            return x
        return x[keep_rows].contiguous()

    def candidate():
        return processor._drop_padding_only_rows(x)

    if validate:
        expected = baseline()
        actual = candidate()
        assert torch.equal(expected, actual)
        del expected, actual
    return (
        baseline,
        candidate,
        {
            "shape": [args.rows, args.hidden],
            "padded_rows": args.rows * 3 // 4 if padded else 0,
        },
    )


def _native_case(args, device, dtype, *, validate=True):
    x = torch.randn(args.batch, args.seq, args.hidden, dtype=dtype, device=device)
    mask = torch.ones(args.batch, args.seq, dtype=torch.bool, device=device)
    processor = NativeProcessor.__new__(NativeProcessor)
    processor._native_share_lock = threading.Lock()
    processor._native_share_caches = {}

    def baseline():
        sample = x[0]
        return [sample[mask[0]].to(device="cpu")]

    def candidate():
        processor._release_native_share_cache()
        return processor._split_batch_samples(x, mask, torch.device("cpu"), batch_index=0)

    if validate:
        expected = baseline()
        actual = candidate()
        assert len(actual) == 1 and torch.equal(expected[0], actual[0])
        del expected, actual
    return baseline, candidate, {"shape": [args.batch, args.seq, args.hidden]}


_CASES = {
    "masked": _masked_case,
    "gptq": _gptq_case,
    "awq_host": _awq_host_case,
    "awq_routed": _awq_routed_case,
    "awq_routed_padded": lambda args, device, dtype, validate=True: _awq_routed_case(
        args, device, dtype, padded=True, validate=validate
    ),
    "native": _native_case,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument(
        "--case",
        default="all",
        choices=["all", *sorted(_CASES)],
    )
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seq", type=int, default=2048)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--rows", type=int, default=8192)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument(
        "--mode",
        default="both",
        choices=["baseline", "candidate", "both"],
    )
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)

    cases = sorted(_CASES) if args.case == "all" else [args.case]
    modes = ["baseline", "candidate"] if args.mode == "both" else [args.mode]
    for case in cases:
        baseline, candidate, shape = _CASES[case](args, device, dtype, validate=args.mode != "baseline")
        arms = {"baseline": baseline, "candidate": candidate}
        print(f"case={case} device={args.device} dtype={args.dtype} shape={shape}")
        for mode in modes:
            result = _measure(arms[mode], device, args.rounds, args.warmup)
            unit = "MiB" if device.type == "cuda" else "MiB"
            print(
                f"  {mode:9s} peak_median={result['peak_median'] / MIB:8.2f} {unit} "
                f"({result['peak_min'] / MIB:.2f}-{result['peak_max'] / MIB:.2f}) "
                f"latency_median={result['latency_median'] * 1e3:8.3f} ms "
                f"({result['latency_min'] * 1e3:.3f}-{result['latency_max'] * 1e3:.3f})"
            )


if __name__ == "__main__":
    main()
