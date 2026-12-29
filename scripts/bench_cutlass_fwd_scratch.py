# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure forward-path transient memory for Machete and Swordfish wrappers.

The native kernels are SM90/SM100-only, so the harness substitutes call-local
stand-ins that allocate the same output, weight and activation tensors the
native calls produce.  It measures peak GPU memory and median wall time for
the Python forward wrappers before and after the bounded-scratch change.
"""

from __future__ import annotations

import argparse
import gc
import json
from unittest import mock

import torch

from gptqmodel.nn_modules.qlinear import machete as machete_module
from gptqmodel.nn_modules.qlinear import swordfish as swordfish_module


def _bare(cls):
    module = cls.__new__(cls)
    torch.nn.Module.__init__(module)
    return module


def _machete_module(module_module, cls, *, in_features, out_features, bias, perm):
    module = _bare(cls)
    module.group_size = 128
    module.in_features = in_features
    module.out_features = out_features
    module.scales = torch.empty(
        (max(1, in_features // 128), out_features),
        dtype=torch.float16,
        device="cuda",
    ).fill_(0.01)
    module.qzeros = torch.empty(0, dtype=torch.int32, device="cuda")
    module.qweight = torch.empty((1,), dtype=torch.int32, device="cuda")
    module.weight_type = 0
    module.has_zero_points = False
    module.input_perm = perm
    module.bias = bias
    module.adapter = None
    module._module_module = module_module
    return module


def _swordfish_module(cls, *, in_features, out_features, bias, perm):
    module = _bare(cls)
    module.group_size = 128
    module.requested_group_size = 128
    module.in_features = in_features
    module.out_features = out_features
    module.scales = torch.empty(
        (max(1, in_features // 128), out_features),
        dtype=torch.float16,
        device="cuda",
    ).fill_(0.01)
    module.qzeros = torch.empty(0, dtype=torch.int32, device="cuda")
    module.qweight = torch.empty((1,), dtype=torch.int32, device="cuda")
    module.has_zero_points = False
    module.input_perm = perm
    module.bias = bias
    module.adapter = None
    module.bits = 4
    module.weight_type = 0
    module.kernel = type("Kernel", (), {"swordfish_dense_m": None, "swordfish_deterministic": None})()
    return module


def _machete_bias(rows, k, n, dtype):
    module = _machete_module(
        machete_module,
        machete_module.MacheteLinear,
        in_features=k,
        out_features=n,
        bias=torch.zeros(n, dtype=torch.float32, device="cuda"),
        perm=torch.empty(0, dtype=torch.int32, device="cuda"),
    )
    x = torch.randn((rows, k), dtype=dtype, device="cuda")

    def fake_mm(*, a, **kwargs):
        out = torch.empty((a.shape[0], module.out_features), dtype=torch.float32, device="cuda")
        out.fill_(0.5)
        return out

    module._fake = fake_mm
    return module, x, fake_mm


def _swordfish_bias(m, k, n, dtype):
    x = torch.randn((m, k), dtype=dtype, device="cuda")
    bias = torch.full((n,), 0.25, dtype=torch.float32, device="cuda")
    packed = torch.empty((1,), dtype=torch.int32, device="cuda")
    scales = torch.empty((max(1, k // 128), n), dtype=dtype, device="cuda").fill_(0.01)

    def fake_dequant(**kwargs):
        weight = torch.empty((k, n), dtype=dtype, device="cuda")
        weight.fill_(0.01)
        return weight

    def run():
        return swordfish_module._wide_bias_linear(
            x,
            packed,
            scales,
            None,
            bias,
            bits=4,
            group_size=128,
            in_features=k,
            out_features=n,
        )

    return run, fake_dequant


def _activation_case(kind, rows, k, n):
    perm = torch.arange(k - 1, -1, -1, dtype=torch.int32, device="cuda")
    base = torch.randn((rows, 7, k), dtype=torch.float16, device="cuda")
    x = base[:, -1:, :]
    if kind == "machete":
        module = _machete_module(
            machete_module,
            machete_module.MacheteLinear,
            in_features=k,
            out_features=n,
            bias=None,
            perm=perm,
        )

        def fake(*, a, **kwargs):
            return torch.empty((a.shape[0], module.out_features), dtype=a.dtype, device="cuda")

        return module, x, fake, machete_module, "machete_mm"
    module = _swordfish_module(
        swordfish_module.SwordfishLinear,
        in_features=k,
        out_features=n,
        bias=None,
        perm=perm,
    )

    def fake(*, a, **kwargs):
        return torch.empty((a.shape[0], module.out_features), dtype=a.dtype, device="cuda")

    return module, x, fake, swordfish_module, "swordfish_mm"


def _measure(run, *, iters, warmup):
    for _ in range(warmup):
        out = run()
        del out
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    out = run()
    del out
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    gc.collect()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        out = run()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
        del out
    samples.sort()
    median_ms = samples[len(samples) // 2]
    return peak, median_ms


def _machete_bias_run(rows, k, n, dtype):
    module, x, fake = _machete_bias(rows, k, n, dtype)

    def run():
        with mock.patch.object(module._module_module, "machete_mm", side_effect=fake):
            return module(x)

    return run


def _machete_bias_prefill(rows, k, n, dtype):
    module, x, fake = _machete_bias(rows, k, n, dtype)

    def run():
        with mock.patch.object(module._module_module, "machete_mm", side_effect=fake):
            return module(x)

    return run


def _swordfish_bias_run(m, k, n, dtype):
    run, fake = _swordfish_bias(m, k, n, dtype)

    def wrapped():
        with mock.patch.object(swordfish_module, "swordfish_dequant_dense", side_effect=fake):
            return run()

    return wrapped


def _activation_run(kind, rows, k, n):
    module, x, fake, mod, name = _activation_case(kind, rows, k, n)

    def run():
        with mock.patch.object(mod, name, side_effect=fake):
            return module(x)

    return run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    dtype = torch.float16
    results = {}

    scenarios = {
        "machete_bias_decode_m1_k4096_n4096": (lambda: _machete_bias_run(1, 4096, 4096, dtype), (1, 4096, 4096)),
        "machete_bias_prefill_m4096_k4096_n4096": (
            lambda: _machete_bias_prefill(4096, 4096, 4096, dtype),
            (4096, 4096, 4096),
        ),
        "swordfish_bias_m4096_k4096_n4096": (lambda: _swordfish_bias_run(4096, 4096, 4096, dtype), (4096, 4096, 4096)),
        "machete_activation_perm_m2048_k4096": (lambda: _activation_run("machete", 2048, 4096, 64), (2048, 4096)),
        "swordfish_activation_perm_m2048_k4096": (lambda: _activation_run("swordfish", 2048, 4096, 64), (2048, 4096)),
    }

    for name, (builder, shape) in scenarios.items():
        run = builder()
        peak, ms = _measure(run, iters=args.iters, warmup=args.warmup)
        results[name] = {
            "shape": shape,
            "peak_mib": round(peak / 1048576, 2),
            "median_ms": round(ms, 4),
        }
        print(f"{name}: peak={results[name]['peak_mib']} MiB, time={results[name]['median_ms']} ms")
    print(json.dumps(results, sort_keys=True))


if __name__ == "__main__":
    main()
