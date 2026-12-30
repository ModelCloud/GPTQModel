#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure staged-GSQ initialization and eager-relaxation scratch and latency.

Run the same command on a baseline checkout and the candidate checkout.  Peak
memory is the synchronized ``torch.cuda.max_memory_allocated`` delta around one
call; latency is the median of synchronized forward+backward or construction
calls.  Inputs are pre-allocated outside the measured window.

Example:

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python scripts/bench_gsq_training_scratch.py \
        --device cuda:0 --shape 2048x2048 --bits 2 3 4
"""

from __future__ import annotations

import argparse
import gc
import statistics
import time
from functools import partial

import torch

from gptqmodel.quantization.gsq_training import GSQScalarTrainingModule


MIB = 1024 * 1024


def _inputs(rows, columns, group_size, bits, *, device, dtype=torch.bfloat16):
    torch.manual_seed(19)
    dense = torch.randn(rows, columns, device=device, dtype=dtype) * .02
    scales = (
        dense.abs().view(rows, columns // group_size, group_size).amax(-1).clamp_min(1e-3) / 2.5
    ).float()
    extended = scales.repeat_interleave(group_size, 1)
    levels = (dense.float() / extended).round().clamp(
        -(2 ** (bits - 1)), 2 ** (bits - 1) - 1,
    )
    weight = (levels * extended).to(dtype)
    noise = torch.randn(
        4 if bits == 2 else 5, rows, columns, device=device, dtype=dtype,
    )
    return weight, scales, noise


def _sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def _peak_delta(device, function):
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    _sync(device)
    baseline = torch.cuda.memory_allocated(device) if device.type == 'cuda' else 0
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    result = function()
    _sync(device)
    peak = (
        torch.cuda.max_memory_allocated(device) - baseline
        if device.type == 'cuda' else 0
    )
    return peak, result


def _median_ms(device, function, *, warmup=1, iters=5):
    for _ in range(warmup):
        result = function()
        del result
    samples = []
    for _ in range(iters):
        _sync(device)
        start = time.perf_counter()
        result = function()
        _sync(device)
        samples.append((time.perf_counter() - start) * 1000.0)
        del result
    return statistics.median(samples)


def _parse_shape(value):
    rows, columns = value.lower().split('x')
    return int(rows), int(columns)


def _build_module(weight, scales, group_size, bits, noise):
    return GSQScalarTrainingModule(
        weight, scales, group_size, bits=bits, noise=noise,
        logits_dtype=torch.float32,
    )


def _run_step(module, uniform, upstream):
    module.zero_grad(set_to_none=True)
    output = module(
        uniform=uniform, temperature=.7, multiplier=125.,
    )
    (output * upstream).sum().backward()
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--shape', action='append', default=None,
                        help='output x input shape, repeatable (default: 2048x2048, 4096x4096)')
    parser.add_argument('--bits', type=int, nargs='+', choices=(2, 3, 4),
                        help='bit widths (default: 2 3 4)')
    parser.add_argument('--group-size', type=int, default=64)
    parser.add_argument('--iters', type=int, default=5)
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA device requested but CUDA is unavailable')
    shapes = args.shape or ['2048x2048', '4096x4096']
    bit_widths = args.bits or [2, 3, 4]
    for shape in shapes:
        rows, columns = _parse_shape(shape)
        if columns % args.group_size:
            parser.error(f'{shape} input width is not divisible by group size {args.group_size}')
        for bits in bit_widths:
            weight, scales, noise = _inputs(
                rows, columns, args.group_size, bits, device=device,
            )
            build = partial(_build_module, weight, scales, args.group_size, bits, noise)
            init_peak, module = _peak_delta(device, build)
            del module
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            init_ms = _median_ms(device, build, iters=args.iters)
            module = build()
            uniform = torch.rand_like(module.logits)
            upstream = torch.randn(rows, columns, device=device, dtype=torch.float32)
            step = partial(_run_step, module, uniform, upstream)
            step_peak, output = _peak_delta(device, step)
            del output
            step_ms = _median_ms(device, step, iters=args.iters)
            print(
                f'shape={rows}x{columns} bits={bits} '
                f'init_peak={init_peak / MIB:.1f} MiB init_ms={init_ms:.2f} '
                f'step_peak={step_peak / MIB:.1f} MiB step_ms={step_ms:.2f}'
            )
            del module, uniform, upstream, weight, scales, noise
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
