#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure CPTC/FITQ CPU and Python scratch and latency.

Run the same script on a baseline and candidate checkout and compare the JSON
output. The native FITQ CPU encoder workspace is measured through Linux
``VmHWM``; Torch paths use a live-storage dispatch probe so allocator cache
residency is excluded.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear.cptc import CPTCLinear
from gptqmodel.quantization import fitq_codec as codec
from gptqmodel.quantization.cptc import (
    CPTC_CODEBOOK_E2M5,
    CPTCSpec,
    gaussian_table,
    viterbi_encode,
)
from gptqmodel.utils.fitq_cpu import cpu_ops


class _LiveBytesProbe(TorchDispatchMode):
    """Track peak live storage bytes allocated by Torch ops."""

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
        dead = [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]
        for ptr in dead:
            del self._refs[ptr]

    def _live(self):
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
        self.peak = max(self.peak, self._live())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _median_ms(call, repeats: int) -> float:
    call()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        samples.append((time.perf_counter() - start) * 1e3)
    return round(statistics.median(samples), 3)


def _peak_mib(call, ignore=()) -> float:
    probe = _LiveBytesProbe(ignore=ignore)
    with probe:
        call()
    return round(probe.peak / (1 << 20), 3)


def _hwm_bytes() -> int | None:
    if not sys.platform.startswith("linux"):
        return None
    with open("/proc/self/status", encoding="ascii") as status:
        for line in status:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    return None


def _fitq_cpu_encoder(threads: int, rings: int, keep: int) -> dict:
    ops = cpu_ops()
    if ops is None:
        return {"available": False}
    torch.set_num_threads(threads)
    code = codec.get_code("t4")
    targets = torch.randn(rings, 256, generator=torch.Generator().manual_seed(1))
    before = _hwm_bytes()
    start = time.perf_counter()
    ops.encode(
        targets,
        code.L,
        code.trellis_kS,
        1,
        code.sc,
        code.delta,
        code.f_bits,
        keep,
        min(16, 4096 // keep),
        16,
        -1,
    )
    samples = [(time.perf_counter() - start) * 1e3]
    after = _hwm_bytes()
    for _ in range(6):
        start = time.perf_counter()
        ops.encode(
            targets,
            code.L,
            code.trellis_kS,
            1,
            code.sc,
            code.delta,
            code.f_bits,
            keep,
            min(16, 4096 // keep),
            16,
            -1,
        )
        samples.append((time.perf_counter() - start) * 1e3)
    return {
        "available": True,
        "peak_mib": None if before is None else round((after - before) / (1 << 20), 3),
        "median_ms": round(statistics.median(samples), 3),
    }


def _cptc_yaqa_layer(n: int, k: int) -> CPTCLinear:
    layer = CPTCLinear(
        4,
        k,
        n,
        bias=False,
        yaqa=True,
        codebook_format=CPTC_CODEBOOK_E2M5,
        trellis_depth=8,
        block_size=128,
    )
    generator = torch.Generator().manual_seed(19)
    layer.cptc_packed.copy_(torch.randint(0, 256, layer.cptc_packed.shape, dtype=torch.uint8, generator=generator))
    layer.cptc_table.copy_(gaussian_table(layer.spec, "cpu"))
    layer.cptc_coeffs.copy_(torch.tensor(layer.spec.coefficients(), dtype=torch.int32))
    layer.cptc_scale_bits.copy_(torch.full(layer.cptc_scale_bits.shape, 0.01, dtype=torch.float32).view(torch.int32))
    for name in ("cptc_input_signs", "cptc_output_signs"):
        bits = torch.randint(0, 2, getattr(layer, name).shape, generator=generator, dtype=torch.int8)
        getattr(layer, name).copy_(torch.where(bits == 0, 1, -1))
    layer._validate_loaded_state()
    return layer


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=64)
    parser.add_argument("--shape", type=int, nargs=2, default=(2048, 2048))
    parser.add_argument("--tokens", type=int, nargs="+", default=(1, 512, 2048))
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    results = {
        "fitq_cpu_encoder": _fitq_cpu_encoder(args.threads, rings=128, keep=1024),
    }
    torch.set_num_threads(args.threads)

    code = codec.get_code("t4")
    reference_targets = torch.randn(16, 256, generator=torch.Generator().manual_seed(2))

    def reference():
        return codec.encode_rings_reference(reference_targets, code, keep=256, warmup_steps=4)

    results["fitq_reference_encoder"] = {
        "peak_mib": _peak_mib(reference, (reference_targets,)),
        "median_ms": _median_ms(reference, args.repeats),
    }

    weight = torch.randn(1024, 1024, generator=torch.Generator().manual_seed(3))
    sign_in = codec.random_signs(1024, 4)
    sign_out = codec.random_signs(1024, 5)

    def rotate():
        return codec.to_rotated_basis(weight, sign_in, 1024, sign_out, 128)

    results["fitq_rotation"] = {
        "peak_mib": _peak_mib(rotate, (weight, sign_in, sign_out)),
        "median_ms": _median_ms(rotate, args.repeats * 4),
    }

    spec = CPTCSpec(bits=6, trellis_depth=6, table_q=6, block_size=256)
    blocks = torch.randn(4096, 256, generator=torch.Generator().manual_seed(6))
    decoded = torch.randn(64, generator=torch.Generator().manual_seed(7))

    def argmin():
        return viterbi_encode(blocks, decoded, spec, native=None)

    results["cptc_argmin_encoder"] = {
        "peak_mib": _peak_mib(argmin, (blocks, decoded)),
        "median_ms": _median_ms(argmin, args.repeats),
    }

    n, k = args.shape
    layer = _cptc_yaqa_layer(n, k)
    for tokens in args.tokens:
        x = torch.randn(
            tokens,
            k,
            dtype=torch.bfloat16,
            generator=torch.Generator().manual_seed(10 + tokens),
        )

        def forward(x_in):
            with torch.no_grad():
                return layer(x_in)

        results[f"cptc_yaqa_cpu_m{tokens}"] = {
            "peak_mib": _peak_mib(forward, (x,)),
            "median_ms": _median_ms(forward, args.repeats),
        }
        del x
        gc.collect()
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
