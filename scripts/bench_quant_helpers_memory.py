#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure quantization-helper scratch peaks and latency before/after.

Run the same command on the baseline and candidate checkouts.  Peak memory is
the synchronized ``torch.cuda.max_memory_allocated`` delta on CUDA and the
live-storage peak of a ``TorchDispatchMode`` probe on CPU (pre-allocated
inputs excluded).  Latency is the median wall-clock time per call after
warmup.

Usage:
    PYTHONPATH=. /root/venv/bin/python scripts/bench_quant_helpers_memory.py --device cpu --iters 3
    CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. /root/venv/bin/python scripts/bench_quant_helpers_memory.py --device cuda:0 --iters 5
"""

from __future__ import annotations

import argparse
import statistics
import time
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear.w4a_activation import W4AActivation
from gptqmodel.nn_modules.qlinear.w4a_boundary import NVFP4BoundaryQuantizer
from gptqmodel.quantization.activation_calibration import measure_nvfp4_producers
from gptqmodel.quantization.activation_floatx import (
    _nvfp4_mse_quantize_blocks,
    fp8_token_qdq,
    nvfp4_block_qdq,
    nvfp4_global_scale,
)
from gptqmodel.quantization.config import (
    Fallback,
    FallbackStrategy,
    SmoothMAD,
    SmoothRowCol,
)
from gptqmodel.quantization.fallback_smooth import mse_optimal_quant, smooth_block
from gptqmodel.quantization.feed import iter_feed_chunks
from gptqmodel.quantization.quantizer import quantize_prepared


MIB = 1024 * 1024


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live bytes of tensors produced by Torch ops during one call."""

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
        for ptr in [
            ptr for ptr, (ref, _) in self._refs.items() if ref() is None
        ]:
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
        self.peak = max(
            self.peak, sum(size for _, size in self._refs.values())
        )

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _peak_bytes(device, inputs, fn):
    _sync(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
        result = fn()
        _sync(device)
        peak = torch.cuda.max_memory_allocated(device) - baseline
        del result
        return peak
    with _LiveBytesProbe(inputs) as probe:
        result = fn()
    del result
    return probe.peak


def _median_ms(device, fn, warmup, iters):
    for _ in range(warmup):
        fn()
    _sync(device)
    samples = []
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        _sync(device)
        samples.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(samples)


class _CalibrationActivation(W4AActivation):
    """Decode a bounded carrier chunk without invoking the Triton decoder."""

    def decode(self, dtype=None):
        out = self.codes.to(dtype or self.model_dtype)
        if self.token_scale is not None:
            out = out * self.token_scale[:, None]
        return out


class _FakeBoundary(NVFP4BoundaryQuantizer):
    def __init__(self, key, value):
        super().__init__(key, device=value.codes.device)
        self.value = value

    def forward(self, x, mode, **kwargs):
        return self.value


class _FakeModel(torch.nn.Module):
    def __init__(self, reference, quantizer):
        super().__init__()
        self.reference = reference
        self.quantizer = quantizer

    def forward(self, input_ids, use_cache=False):
        return self.quantizer(self.reference, "w4a_nvfp4")


class _FakeEmbedding:
    def __init__(self, device):
        self.weight = torch.zeros(1, device=device)


class _FakeCore:
    def __init__(self, model, device):
        self.model = model
        self.device = device

    def modules(self):
        return self.model.modules()

    def get_input_embeddings(self):
        return _FakeEmbedding(self.device)


def _benchmark_cases(device, size):
    rows, columns = size
    cases = []

    # NVFP4 block QDQ.
    qdq_rows = rows
    qdq_columns = columns * 2 if device.type == "cuda" else columns
    qdq_x = torch.randn(
        (qdq_rows, qdq_columns),
        dtype=torch.bfloat16,
        device=device,
    )
    global_scale = nvfp4_global_scale(
        qdq_x.float().abs().amax()
    ).to(device=device)
    cases.append((
        "nvfp4_block_qdq least_squares",
        (qdq_x, global_scale),
        lambda qdq_x=qdq_x, global_scale=global_scale: nvfp4_block_qdq(
            qdq_x.reshape(1, qdq_rows, qdq_columns),
            global_scale,
            "least_squares",
        ),
    ))

    # Direct NVFP4 block-scale search over an activation larger than one chunk.
    search_blocks = 600_000
    blocks = torch.randn(
        (1, search_blocks, 16),
        dtype=torch.float32,
        device=device,
    )
    search_scale = nvfp4_global_scale(
        blocks.abs().amax()
    ).to(device=device)
    cases.append((
        "nvfp4_block_search least_squares",
        (blocks, search_scale),
        lambda: _nvfp4_mse_quantize_blocks(
            blocks, search_scale, "least_squares"
        ),
    ))

    # SmoothMSE shrink search with channel saliency.
    mse_rows, mse_columns = rows, columns
    block = torch.randn(
        (mse_rows, mse_columns),
        dtype=torch.float16,
        device=device,
    )
    weights = torch.rand(mse_columns, device=device) + 0.1
    qcfg = type("Q", (), {"sym": True})()
    cases.append((
        "smooth_mse shrink search",
        (block, weights),
        lambda: mse_optimal_quant(
            block,
            qcfg,
            15,
            steps=32,
            maxshrink=0.8,
            weights=weights,
        ),
    ))

    # quantize_prepared rounding and affine reconstruction.
    prep_rows = 512 if device.type == "cpu" else 2048
    prep_columns = 1024 if device.type == "cpu" else 4096
    prep_x = torch.randn(
        (prep_rows, prep_columns),
        dtype=torch.bfloat16,
        device=device,
    )
    prep_scale = torch.rand((prep_rows, 1), device=device) + 0.1
    prep_zero = torch.full((prep_rows, 1), 8.0, device=device)
    for groupwise in (False, True):
        cases.append((
            f"quantize_prepared groupwise={groupwise}",
            (prep_x, prep_scale, prep_zero),
            lambda groupwise=groupwise, x=prep_x, scale=prep_scale, zero=prep_zero: quantize_prepared(
                x, scale, zero, 15, groupwise
            ),
        ))

    # FEED first pair chunk.
    experts, hidden, chunk_rows = 512, 4096, 128
    weight = torch.randn(
        (experts, hidden), dtype=torch.float16, device=device
    )
    logits = torch.zeros((chunk_rows, experts), device=device)

    class _Router(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = weight
            self.top_k = 1

        def forward(self, hidden_states):
            return logits

    def norm(hidden_states):
        return hidden_states

    def feed_chunk():
        return next(
            iter_feed_chunks(
                _Router(), norm, torch.float16, chunk_rows=chunk_rows
            )
        )

    cases.append((
        "feed pair difference cast",
        (weight, logits),
        feed_chunk,
    ))

    # Held-out NVFP4 producer measurement.
    cal_rows, cal_width = 4096, 512
    reference = torch.randn(
        (cal_rows, cal_width), dtype=torch.float32, device=device
    )
    decoded_target = (reference * 0.5).contiguous()
    token_scale = torch.linspace(
        0.5, 1.5, cal_rows, device=device
    )
    scales = torch.empty(
        (
            cal_width // 128,
            ((cal_rows + 127) // 128) * 128 * 8,
        ),
        device=device,
    )
    global_scale = torch.tensor(1.0, device=device)
    encoded = _CalibrationActivation(
        "w4a_nvfp4",
        decoded_target,
        scales,
        (cal_rows, cal_width),
        torch.float32,
        global_scale,
        "nvidia",
        token_scale=token_scale,
    )
    core = _FakeCore(
        _FakeModel(reference, _FakeBoundary("producer", encoded)),
        device,
    )
    sample = torch.tensor([0], device=device)
    cases.append((
        "measure_nvfp4_producers held-out",
        (reference, decoded_target, token_scale, scales, global_scale, sample),
        lambda: measure_nvfp4_producers(core, [sample]),
    ))

    # Wide-block smoothers (group_size=-1 full weight) and a typical group.
    smooth_block_fp16 = torch.randn(
        (rows, columns * 2), dtype=torch.float16, device=device
    )
    smooth_mad = Fallback(
        strategy=FallbackStrategy.RTN, threshold=True, smooth=SmoothMAD(k=2.75)
    )
    cases.append((
        "smooth_block SmoothMAD wide",
        (smooth_block_fp16,),
        lambda: smooth_block(
            smooth_block_fp16, smooth_mad, group_size=columns * 2, maxq=15
        ),
    ))
    smooth_group_fp16 = torch.randn(
        (rows * 4, 128), dtype=torch.float16, device=device
    )
    cases.append((
        "smooth_block SmoothMAD group128",
        (smooth_group_fp16,),
        lambda: smooth_block(
            smooth_group_fp16, smooth_mad, group_size=128, maxq=15
        ),
    ))
    smooth_rowcol = Fallback(
        strategy=FallbackStrategy.RTN,
        threshold=True,
        smooth=SmoothRowCol(axis="col"),
    )
    cases.append((
        "smooth_block SmoothRowCol col wide",
        (smooth_block_fp16,),
        lambda: smooth_block(
            smooth_block_fp16, smooth_rowcol, group_size=columns * 2
        ),
    ))

    # FP8 per-token QDQ on a large half-precision activation.
    fp8_rows = rows * 2
    fp8_width = columns * 2
    fp8_x = torch.randn(
        (fp8_rows, fp8_width), dtype=torch.bfloat16, device=device
    )
    cases.append((
        "fp8_token_qdq bf16",
        (fp8_x,),
        lambda: fp8_token_qdq(fp8_x),
    ))
    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--size", type=int, default=2048)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()

    device = torch.device(args.device)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.empty_cache()

    torch.manual_seed(20261230)
    print(
        f"# device={device} size={args.size} torch={torch.__version__} "
        f"cuda={torch.cuda.get_device_name(device) if device.type == 'cuda' else 'n/a'} "
        f"threads={torch.get_num_threads()}"
    )
    print(f"{'operation':40s} {'peak MiB':>10s} {'latency ms':>12s}")

    for name, inputs, fn in _benchmark_cases(device, (args.size, args.size)):
        peak = _peak_bytes(device, inputs, fn)
        latency = _median_ms(device, fn, args.warmup, args.iters)
        print(
            f"{name:40s} {peak / MIB:10.2f} {latency:12.3f}"
        )
        del inputs, fn


if __name__ == "__main__":
    main()
