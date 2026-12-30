#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure transient scratch and latency for residual-quantizer helpers.

Run the same command against the baseline and candidate checkouts to compare
the exponent screen, greedy flip sweep, reconstruction metric, MDBF encoder
and A-SINQ weight-stat/proxy helpers.
"""

from __future__ import annotations

import argparse
import statistics
import time
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization import macaq, mdbf
from gptqmodel.quantization.config import MDBFConfig
from gptqmodel.quantization.sinq_awq import (
    _awq_weight_mean,
    _candidate_step_error_tensor,
)


MIB = 1024 * 1024


class _LiveBytesProbe(TorchDispatchMode):
    """CPU peak probe counting storages produced by the measured call."""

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

    def live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        self.peak = max(self.peak, self.live_bytes())
        return result


def _peak_mib(fn, inputs, device):
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        base = torch.cuda.memory_allocated(device)
        fn()
        torch.cuda.synchronize(device)
        return (torch.cuda.max_memory_allocated(device) - base) / MIB
    probe = _LiveBytesProbe(inputs)
    with probe:
        fn()
    return probe.peak / MIB


def _median_ms(fn, rounds, device):
    samples = []
    for _ in range(rounds):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        samples.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(samples)


def _cases(device):
    generator = torch.Generator(device=device).manual_seed(20261229)

    mdbf_shape = (1024, 2048)
    mdbf_weight = torch.randn(*mdbf_shape, generator=generator, device=device) * 0.02
    mdbf_rank = mdbf.mdbf_rank(*mdbf_shape, 1.5, 2, 1)
    mdbf_config = MDBFConfig(
        target_bits=1.5, envelope_rank=2, paths=1, admm_steps=1
    )

    macaq_shape = (1024, 4096)
    weight = torch.randn(*macaq_shape, generator=generator, device=device) * 0.02
    diagonal = torch.rand(macaq_shape[1], generator=generator, device=device) + 0.1
    signed_index, _, scale_element = macaq.mxfp4_rtn_signed_index(weight, 32)
    activations = torch.randn(
        macaq_shape[1], macaq_shape[1], generator=generator, device=device
    )
    hessian = activations.T @ activations + 1e-2 * torch.eye(
        macaq_shape[1], device=device
    )
    dequantized = torch.randn(*macaq_shape, generator=generator, device=device) * 0.02

    sinq_shape = (2048, 4096)
    sinq_weight = torch.randn(*sinq_shape, generator=generator, device=device) * 0.02
    x_mean = torch.rand(sinq_shape[1], generator=generator, device=device) + 0.1
    scale = torch.rand(sinq_shape[1], generator=generator, device=device) + 0.5

    return [
        (
            "mdbf_encode",
            lambda: mdbf.encode_mdbf(mdbf_weight, mdbf_rank, mdbf_config),
            (mdbf_weight,),
        ),
        (
            "macaq_screen",
            lambda: macaq.screen_block_exponents(weight, diagonal),
            (weight, diagonal),
        ),
        (
            "macaq_flip",
            lambda: macaq.flip_refine_levels(
                signed_index.clone(),
                scale_element,
                weight,
                hessian,
                2,
                fast=True,
                compile_flip=False,
            ),
            (signed_index, scale_element, weight, hessian),
        ),
        (
            "macaq_metric",
            lambda: macaq.Macaq.hessian_weighted_error(
                weight_original=weight,
                dequantized=dequantized,
                hessian=hessian,
            ),
            (weight, dequantized, hessian),
        ),
        (
            "sinq_proxy",
            lambda: _candidate_step_error_tensor(
                sinq_weight, x_mean, scale, 128, 15
            ),
            (sinq_weight, x_mean, scale),
        ),
        (
            "sinq_weight_mean",
            lambda: _awq_weight_mean(sinq_weight, 128),
            (sinq_weight,),
        ),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--case", default="")
    args = parser.parse_args()
    device = torch.device(args.device)

    for name, fn, inputs in _cases(device):
        if args.case and args.case != name:
            continue
        fn()
        peak = _peak_mib(fn, inputs, device)
        fn()
        median = _median_ms(fn, args.rounds, device)
        print(f"{name} device={device} peak={peak:.2f}MiB median={median:.2f}ms")


if __name__ == "__main__":
    main()
