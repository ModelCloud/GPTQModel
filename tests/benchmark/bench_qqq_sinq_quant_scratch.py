# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure QQQ/SINQ quantization-time transient memory and latency.

Run one tree at a time with the same command; each line reports the median
of ``--rounds`` synchronized calls.  Peak memory is the live allocator delta
around the measured quantization call, excluding inputs prepared beforehand.
"""

from __future__ import annotations

import argparse
import statistics
import time
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization.config import QuantizeConfig, SINQConfig
from gptqmodel.quantization.qqq import QQQ
from gptqmodel.quantization.sinq import SINQ
from gptqmodel.quantization.sinq_awq import compute_sinq_awq_scale


MIB = 1024 * 1024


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


def _linear(rows, cols, dtype, device):
    layer = torch.nn.Linear(cols, rows, bias=False, device=device, dtype=dtype)
    generator = torch.Generator().manual_seed(7001 + rows * 13 + cols)
    weight = torch.randn((rows, cols), generator=generator).to(
        device=device, dtype=dtype
    )
    with torch.no_grad():
        layer.weight.copy_(weight)
    return layer


def _gpu_peak_around(run):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    result = run()
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - baseline) / MIB
    del result
    return peak


def _measure(prepare, device, rounds):
    prepared = prepare()
    prepared.callable()
    del prepared
    if device == "cuda":
        peaks = []
        times = []
        for _ in range(rounds):
            prepared = prepare()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
            started = time.perf_counter()
            result = prepared.callable()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - started) * 1000.0)
            peaks.append((torch.cuda.max_memory_allocated() - baseline) / MIB)
            del result, prepared
        return statistics.median(peaks), statistics.median(times)

    prepared = prepare()
    probe = _LiveBytesProbe(prepared.ignore)
    with probe:
        result = prepared.callable()
    del result, prepared
    times = []
    for _ in range(rounds):
        prepared = prepare()
        started = time.perf_counter()
        result = prepared.callable()
        times.append((time.perf_counter() - started) * 1000.0)
        del result, prepared
    return probe.peak / MIB, statistics.median(times)


class _Prepared:
    def __init__(self, callable, ignore=()):
        self.callable = callable
        self.ignore = ignore


def _prepare_qqq(layer, device, group_size):
    cols = layer.in_features
    identity = torch.eye(cols, dtype=torch.float32, device=device)
    task = QQQ(
        layer,
        QuantizeConfig(
            bits=4, group_size=group_size, sym=True, desc_act=False
        ),
    )
    task.quantizer.configure(
        4, perchannel=True, sym=True, groupsize=group_size
    )
    task.H = identity.clone()
    task._materialized_samples = cols
    task.nsamples = cols
    ignore = [
        layer.weight,
        task.H,
        task.quantizer.maxq,
        task.quantizer.scale,
        task.quantizer.zero,
    ]
    return _Prepared(
        lambda: task.quantize(blocksize=128),
        ignore=ignore,
    )


def _prepare_sinq(layer, config):
    task = SINQ(layer, config)
    ignore = [
        layer.weight,
        task.quantizer.maxq,
        task.quantizer.scale,
        task.quantizer.zero,
    ]
    return _Prepared(lambda: task.quantize(), ignore=ignore)


def _prepare_codebook(task, normalized, row_scale, codes, codebook):
    def call():
        return task._fit_codebook_tiles(
            normalized, row_scale, codebook, codes_out=codes, validate=False
        )

    return _Prepared(call, ignore=[normalized, row_scale, codes])


def _benchmark(device, rounds):
    torch.set_num_threads(1)
    print(f"device={device} rounds={rounds} threads=1")

    if device == "cuda":
        qqq_size = 4096
        sinq_size = 4096
        awq_size = 2048
    else:
        qqq_size = 256
        sinq_size = 1024
        awq_size = 0

    layer = _linear(qqq_size, qqq_size, torch.float16, device)

    def prepare_qqq():
        return _prepare_qqq(layer, device, 128)

    prepare = prepare_qqq
    peak, ms = _measure(prepare, device, rounds)
    print(f"QQQ {device} {qqq_size}x{qqq_size} fp16 g128 peak={peak:.2f}MiB ms={ms:.3f}")

    for codebook, bits in (("uniform", 4), ("nf4", 4)):
        layer = _linear(sinq_size, sinq_size, torch.float16, device)
        config = SINQConfig(
            bits=bits,
            group_size=128,
            tiling_mode="1d",
            codebook=codebook,
            kurtosis_threshold=None,
            sinkhorn_iters=2,
        )

        def prepare_sinq():
            return _prepare_sinq(layer, config)

        prepare = prepare_sinq
        peak, ms = _measure(prepare, device, rounds)
        print(
            f"SINQ-{codebook} {device} {sinq_size}x{sinq_size} fp16 g128 "
            f"peak={peak:.2f}MiB ms={ms:.3f}"
        )

    layer = _linear(64, 64, torch.float32, device)
    task = SINQ(
        layer,
        SINQConfig(
            bits=4,
            group_size=32,
            tiling_mode="1d",
            codebook="nf4",
            kurtosis_threshold=None,
        ),
    )
    normalized = torch.randn(
        (4, 512, 512),
        generator=torch.Generator().manual_seed(4021),
        dtype=torch.float32,
    ).to(device)
    row_scale = torch.linspace(
        0.5, 2.0, 4 * 512, dtype=torch.float32, device=device
    ).reshape(4, 512, 1)
    codes = torch.empty_like(normalized, dtype=torch.uint8)

    def prepare_codebook():
        return _prepare_codebook(task, normalized, row_scale, codes, "nf4")

    prepare = prepare_codebook
    peak, ms = _measure(prepare, device, rounds)
    print(
        f"SINQ-codebook {device} 4x512x512 nf4 peak={peak:.2f}MiB ms={ms:.3f}"
    )

    if device == "cuda":
        layer = _linear(awq_size, awq_size, torch.float16, device)
        activations = torch.randn(
            (awq_size, awq_size),
            generator=torch.Generator().manual_seed(8801),
            dtype=torch.float16,
        ).to(device)
        config = SINQConfig(
            bits=4,
            group_size=128,
            tiling_mode="1d",
            codebook="uniform",
            kurtosis_threshold=None,
        )

        def prepare():
            return _Prepared(
                lambda: compute_sinq_awq_scale(
                    layer, activations, config, grid=20, search="full"
                ),
                ignore=[layer.weight, activations],
            )

        peak, ms = _measure(prepare, device, rounds)
        print(
            f"A-SINQ {device} {awq_size}x{awq_size} fp16 tokens={awq_size} "
            f"peak={peak:.2f}MiB ms={ms:.3f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--rounds", type=int, default=7)
    args = parser.parse_args()
    _benchmark(args.device, args.rounds)
