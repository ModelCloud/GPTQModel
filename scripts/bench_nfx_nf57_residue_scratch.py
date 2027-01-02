#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare NF57 residue prefill scratch and latency before and after the fused encode.

Both arms run in one process on the same packed layer and input. The baseline
arm reproduces the pre-change loop: decode one 128-row weight panel, encode its
25 residue planes, and batch up to 512 activation rows. The candidate arm uses
the fused packed-to-residue kernel and caps the activation batch at 256 rows.
Peak GPU memory is ``torch.cuda.max_memory_allocated`` above resident buffers.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


try:
    from scripts.bench_ab import ab, self_check
except ImportError:  # direct invocation without PYTHONPATH=.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.bench_ab import ab, self_check

from gptqmodel_nfx import _nf57_residues
from gptqmodel_nfx._nf57_cuda import _encode, _encode_packed, _merge
from gptqmodel_nfx.cuda import NfxCudaLinear
from gptqmodel_nfx.device import pack_native_weight


MIB = 1024 * 1024
CASES = (
    ("decode", 64, 4096, 4096),
    ("decode", 128, 4096, 4096),
    ("prefill", 256, 4096, 4096),
    ("prefill", 512, 4096, 4096),
    ("prefill", 1024, 4096, 4096),
    ("prefill", 64, 8192, 4096),
)


def legacy_residue_linear(layer, x):
    """The pre-change residue projection, kept for same-process A/B runs."""
    x = x.resolve_neg().contiguous()
    m, k = x.shape
    n = layer.out_features
    batch = min(m, 256 if m == 512 else 512)
    width = 128
    invalid = x.new_zeros(1, dtype=torch.int32)
    a = x.new_empty((25, batch, k), dtype=torch.int8)
    b = x.new_empty((25, width, k), dtype=torch.int8)
    products = x.new_empty((25, batch, width), dtype=torch.int32)
    output = x.new_empty((m, n))
    decode = layer.load_kernel().decode57_bits
    matmul = _nf57_residues._module().residue_mm
    _, encode, merge = _nf57_residues._kernels(x.device)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    for inputs, result in zip(x.split(batch), output.split(batch)):
        _encode(encode, stream, inputs, a, invalid)
        for start in range(0, n, width):
            panel = decode(layer.packed[start:start + width], layer.escapes, layer.exp_base, width, k)
            _encode(encode, stream, panel, b, invalid)
            del panel
            if not matmul(a, b, products):
                return None
            _merge(merge, stream, products, result, start, width)
    if invalid.item():
        return None
    return output if layer.bias is None else output.add_(layer.bias)


def candidate_residue_linear(layer, x):
    """The candidate loop; mirrors ``_nf57_residues.residue_linear``."""
    x = x.resolve_neg().contiguous()
    m, k = x.shape
    n = layer.out_features
    batch = min(m, 256)
    width = 128
    invalid = x.new_zeros(1, dtype=torch.int32)
    a = x.new_empty((25, batch, k), dtype=torch.int8)
    b = x.new_empty((25, width, k), dtype=torch.int8)
    products = x.new_empty((25, batch, width), dtype=torch.int32)
    output = x.new_empty((m, n))
    matmul = _nf57_residues._module().residue_mm
    _, encode, merge = _nf57_residues._kernels(x.device)
    encode_packed = _nf57_residues._packed_encode_kernel(x.device)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    for inputs, result in zip(x.split(batch), output.split(batch)):
        _encode(encode, stream, inputs, a, invalid)
        for start in range(0, n, width):
            _encode_packed(encode_packed, stream, layer.packed[start:start + width], layer.escapes,
                           layer.exp_base, width, k, b, invalid)
            if not matmul(a, b, products):
                return None
            _merge(merge, stream, products, result, start, width)
    if invalid.item():
        return None
    return output if layer.bias is None else output.add_(layer.bias)


def _peak(fn):
    with torch.inference_mode():
        for _ in range(2):
            out = fn()
            del out
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    resident = torch.cuda.memory_allocated()
    with torch.inference_mode():
        out = fn()
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - resident) / MIB
    return peak, out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    device = torch.device("cuda")
    print(f"device: {torch.cuda.get_device_name(device)} sm_{''.join(map(str, torch.cuda.get_device_capability(device)))}")
    weight = torch.randn(4096, 4096, dtype=torch.float64)
    weight[0, :4] = torch.tensor([2.0 ** 3, 2.0 ** -28, -2.0 ** 3, 2.0 ** -28], dtype=torch.float64)
    packed, escapes, base = pack_native_weight(weight, device)
    del weight
    layer = NfxCudaLinear(packed, escapes, base, 4096, 4096, torch.float64, None, fp64_mode="auto")
    torch.cuda.synchronize()

    if args.self_check:
        self_x = torch.randn(256, 4096, dtype=torch.float64, device=device)
        check = self_check(lambda: candidate_residue_linear(layer, self_x), rounds=args.rounds, iters=args.iters,
                           warmup=args.warmup)
        print(f"A/A control: {check.baseline.median * 1000:.1f} vs {check.candidate.median * 1000:.1f} us, "
              f"noise {check.noise_floor * 100:.1f}%")
        self_x = None

    print("| case | M | N x K | peak before MiB | peak after MiB | latency before ms | latency after ms "
          "| speedup | noise | verdict | parity |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |")
    for name, m, n, k in CASES:
        if n == 4096:
            layer_n = layer
        else:
            # A narrow weight reuses one packed row to keep fixture generation cheap.
            row_packed = packed[:16].repeat(n // 16, 1)
            row_escapes = escapes
            layer_n = NfxCudaLinear(row_packed, row_escapes, base, 4096, n, torch.float64, None, fp64_mode="auto")
        activations = torch.randn(m, 4096, dtype=torch.float64, device=device)
        peak_before, old_out = _peak(lambda: legacy_residue_linear(layer_n, activations))
        peak_after, new_out = _peak(lambda: candidate_residue_linear(layer_n, activations))
        parity = "bitwise" if torch.equal(old_out, new_out) else "mismatch"
        result = ab(lambda: legacy_residue_linear(layer_n, activations),
                    lambda: candidate_residue_linear(layer_n, activations),
                    rounds=args.rounds, iters=args.iters, warmup=args.warmup)
        print(f"| {name} | {m} | {n} x {k} | {peak_before:.2f} | {peak_after:.2f} | "
              f"{result.baseline.median:.3f} | {result.candidate.median:.3f} | {result.speedup:.2f}x | "
              f"{result.noise_floor * 100:.1f}% | {result.verdict()} | {parity} |")
        activations = old_out = new_out = None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
