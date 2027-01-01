#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Measure VPTQ processor EoRA diff, pack-payload and finite-check scratch.

The baseline arm replays the pre-change expression from this script; the
candidate arm calls the shipped processor helpers. Both arms alternate inside
one process through ``scripts/bench_ab.py`` and report peak live bytes beside
the measured noise floor.
"""

from __future__ import annotations

import argparse
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.vptq_processor import VPTQProcessor
from gptqmodel.quantization.config import CalibrationConfig, VPTQConfig
from gptqmodel.quantization.vptq import VPTQQuantResult
from gptqmodel.utils.vptq import vptq_weight_is_finite
from scripts.bench_ab import ab, format_result


_MIB = 1024 * 1024


class _LiveBytes(TorchDispatchMode):
    """Track peak live tensor storage split by host and accelerator."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }
        self.host_peak = 0
        self.device_peak = 0

    def _clean(self):
        for ptr, (ref, _, _) in list(self._refs.items()):
            if ref() is None:
                del self._refs[ptr]

    def _live(self):
        self._clean()
        host = 0
        device = 0
        for _, size, is_cuda in self._refs.values():
            if is_cuda:
                device += size
            else:
                host += size
        return host, device

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._clean()

        def walk(value):
            if isinstance(value, torch.Tensor):
                yield value
            elif isinstance(value, (tuple, list)):
                for item in value:
                    yield from walk(item)

        for tensor in walk(result):
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._ignore or ptr in self._refs:
                continue
            self._refs[ptr] = (
                weakref.ref(storage),
                storage.nbytes(),
                tensor.is_cuda,
            )
        host, device = self._live()
        self.host_peak = max(self.host_peak, host)
        self.device_peak = max(self.device_peak, device)
        return result


def _measure_peak(fn, ignore=(), rounds=3):
    host_peak = 0
    device_peak = 0
    for _ in range(rounds):
        probe = _LiveBytes(ignore=ignore)
        with probe:
            fn()
        host_peak = max(host_peak, probe.host_peak)
        device_peak = max(device_peak, probe.device_peak)
    return host_peak / _MIB, device_peak / _MIB


def _processor():
    processor = VPTQProcessor(
        tokenizer=None, qcfg=VPTQConfig(), calibration=CalibrationConfig()
    )
    processor.draw_progress = lambda *args, **kwargs: None
    processor.record_stat_row = lambda *args, **kwargs: None
    return processor


def _named(rows, columns, dtype, device):
    linear = torch.nn.Linear(
        columns, rows, bias=False, dtype=dtype, device=device
    )
    return NamedModule(linear, name="proj", full_name="layer.0.proj", layer_index=0)


class _FakeTask:
    nsamples = 4

    def __init__(self, result):
        self._result = result

    def quantize(self):
        return self._result, 0.1, 0.2

    def free(self):
        pass


def _result(weight, dtype):
    return VPTQQuantResult(
        centroids={1: torch.zeros(2, 4, dtype=dtype)},
        indices={1: torch.zeros(1, 2, dtype=torch.int32)},
        res_centroids={},
        res_indices={},
        quantized_weight=weight,
    )


def _legacy_process(processor, named, result):
    wq = result.quantized_weight
    replay = processor._replay_weight(named, wq)
    if processor.calculate_w_wq_diff:
        diff = named.weight.data.to(dtype=torch.float32) - replay.to(
            dtype=torch.float32
        )
    else:
        diff = None
    result = processor._result_to_cpu(result)
    with processor.lock:
        named.state["vptq_result"] = result
        if processor.calculate_w_wq_diff:
            named.state["w_wq_diff"] = diff
            named.state["wq"] = replay.detach().to(device="cpu", copy=True)
    named.weight.data = replay


def _diff_arms(processor, rows, columns, dtype, device):
    source = torch.randn(rows, columns, dtype=dtype, device=device)
    quantized = (source.float() * 0.75).to(dtype)

    def baseline():
        return source.to(torch.float32) - quantized.to(torch.float32)

    def candidate():
        return processor._w_wq_diff(source, quantized)

    return baseline, candidate, (source, quantized)


def _payload_arms(processor, rows, columns, dtype, device):
    source = torch.randn(rows, columns, dtype=dtype, device=device)
    quantized = (source.float() * 0.75).to(dtype)
    named = _named(rows, columns, dtype, device)

    def baseline():
        named.weight.data = source
        named.state.clear()
        result = _result(quantized, dtype)
        _legacy_process(processor, named, result)
        # The pack path checked finiteness after the host copy.
        torch.isfinite(named.state["vptq_result"].quantized_weight).all()

    def candidate():
        named.weight.data = source
        named.state.clear()
        result = _result(quantized, dtype)
        processor.tasks = {"proj": _FakeTask(result)}
        processor.process(named)

    return baseline, candidate, (source, quantized, named.module.weight)


def _finite_arms(rows, columns, dtype, device):
    weight = torch.randn(rows, columns, dtype=dtype, device=device)

    def baseline():
        return bool(torch.isfinite(weight).all())

    def candidate():
        return vptq_weight_is_finite(weight)

    return baseline, candidate, (weight,)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--op", choices=("diff", "payload", "finite"), default="diff"
    )
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--columns", type=int, default=4096)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--peak-rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=6101)
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available for this benchmark.")
    processor = _processor()
    if args.op == "diff":
        processor.calculate_w_wq_diff = True
        baseline, candidate, ignore = _diff_arms(
            processor, args.rows, args.columns, dtype, device
        )
    elif args.op == "payload":
        processor.calculate_w_wq_diff = True
        baseline, candidate, ignore = _payload_arms(
            processor, args.rows, args.columns, dtype, device
        )
    else:
        baseline, candidate, ignore = _finite_arms(
            args.rows, args.columns, dtype, device
        )

    baseline_host, baseline_dev = _measure_peak(
        baseline, ignore=ignore, rounds=args.peak_rounds
    )
    candidate_host, candidate_dev = _measure_peak(
        candidate, ignore=ignore, rounds=args.peak_rounds
    )
    result = ab(
        baseline,
        candidate,
        rounds=args.rounds,
        iters=args.iters,
        warmup=1,
        warm_gpu_seconds=0.5 if device.type == "cuda" else 0.0,
    )
    print(
        f"op={args.op} shape={args.rows}x{args.columns} dtype={args.dtype} "
        f"device={device} host_peak={baseline_host:.2f}->{candidate_host:.2f} MiB "
        f"device_peak={baseline_dev:.2f}->{candidate_dev:.2f} MiB"
    )
    print(format_result("latency", result))


if __name__ == "__main__":
    main()
