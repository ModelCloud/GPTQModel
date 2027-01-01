# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Peak transient memory and latency for the GPTVQ processor diff/replay stage.

Run one scenario per process from a fixed CPU thread count:

    PYTHONPATH=. CUDA_VISIBLE_DEVICES="" /root/venv/bin/python \
        tests/benchmark/bench_gptvq_processor_memory.py --threads 8

Use ``--save`` on one tree and ``--load`` on the other to compare the FP32
difference and staged replay payload bit for bit.
"""

from __future__ import annotations

import argparse
import json
import time
import weakref

import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.looper.gptvq_processor import GPTVQProcessor
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.quantization import gptvq_codec as codec
from gptqmodel.quantization.config import CalibrationConfig, GPTVQConfig
from gptqmodel.quantization.gptvq import GPTVQQuantResult


MIB = 1024 * 1024


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes of tensors produced by Torch ops in one call."""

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


def _bit_equal(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False
    if actual.numel() == 0:
        return True
    return torch.equal(
        actual.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
        expected.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
    )


def _build(device, rows=2048):
    generator = torch.Generator(device=device).manual_seed(73)
    weight = torch.randn((rows, rows), generator=generator, dtype=torch.float16, device=device)
    replay = torch.randn((rows, rows), generator=generator, dtype=torch.float16, device=device)
    linear = nn.Linear(rows, rows, bias=False, dtype=torch.float16, device=device)
    with torch.no_grad():
        linear.weight.copy_(weight)
    source = linear.weight.data.clone()
    named = NamedModule(linear, name="proj", full_name="proj", layer_index=0)
    groups = codec.gptvq_group_count(rows, rows)
    indices = torch.zeros((groups, codec.GPTVQ_GROUP_BYTES), dtype=torch.uint8)
    codebook = torch.zeros((groups, codec.GPTVQ_CODEBOOK_SIZE, 2), dtype=torch.int8)
    scale = torch.ones((groups,), dtype=torch.float32)

    class _Task:
        nsamples = 1

        def quantize(self):
            result = GPTVQQuantResult(
                indices=indices,
                codebook=codebook,
                codebook_scale=scale,
                quantized_weight=replay,
                in_features=rows,
                out_features=rows,
                bits=2,
                group_size=2048,
                group_rows=8,
                group_columns=256,
                vector_size=2,
                index_bits=4,
                layout_version=codec.GPTVQ_LAYOUT_VERSION,
                stats={"damp": 0.01},
            )
            return result, 0.0, 0.0

        def free(self):
            pass

    processor = GPTVQProcessor(
        tokenizer=None,
        qcfg=GPTVQConfig(kmeans_iters=1),
        calibration=CalibrationConfig(),
        calculate_w_wq_diff=True,
    )
    processor.draw_progress = lambda *args, **kwargs: None
    processor.record_stat_row = lambda *args, **kwargs: None
    processor.tasks["proj"] = _Task()
    return named, processor, source, replay, (indices, codebook, scale)


def _run_once(named, processor, source):
    named.weight.data = source
    named.state.clear()
    processor.process(named)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--save", default="")
    parser.add_argument("--load", default="")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    named, processor, source, replay, payload = _build(device, args.rows)
    ignore = (source, replay, *payload)

    _run_once(named, processor, source)
    if device.type == "cuda":
        torch.cuda.synchronize()
        named.state.clear()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
    else:
        named.state.clear()
    probe = _LiveBytesProbe(ignore)
    with probe:
        _run_once(named, processor, source)
    if device.type == "cuda":
        torch.cuda.synchronize()
        cuda_peak = (torch.cuda.max_memory_allocated() - baseline) / MIB
    else:
        cuda_peak = None
    live_peak = probe.peak / MIB
    diff = named.state["w_wq_diff"].detach().cpu().clone()
    staged_wq = named.state["wq"]
    staged_same_storage = (
        staged_wq.device == named.weight.device
        and staged_wq.untyped_storage().data_ptr()
        == named.weight.data.untyped_storage().data_ptr()
    )
    module_weight = named.weight.data.detach().cpu().clone()

    for _ in range(args.warmup):
        _run_once(named, processor, source)
    if device.type == "cuda":
        torch.cuda.synchronize()
    samples = []
    for _ in range(args.runs):
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        _run_once(named, processor, source)
        if device.type == "cuda":
            torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)
    ordered = sorted(samples)
    report = {
        "peak_live_mib": live_peak,
        "cuda_peak_mib": cuda_peak,
        "staged_wq_on_device": staged_same_storage,
        "timing": {
            "min_ms": ordered[0] * 1000.0,
            "median_ms": ordered[len(ordered) // 2] * 1000.0,
            "runs": args.runs,
        },
    }
    if args.load:
        reference = torch.load(args.load, map_location="cpu", weights_only=False)
        report["parity"] = {
            "diff": _bit_equal(diff, reference["diff"]),
            "module_weight": _bit_equal(module_weight, reference["module_weight"]),
        }
    if args.save:
        torch.save({"diff": diff, "module_weight": module_weight}, args.save)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
