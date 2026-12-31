# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure Humming post-init and forward peak memory plus forward latency.

    PYTHONPATH=. python scripts/bench_humming_memory.py --in-features 4096 --out-features 4096

All measurements use the first visible SM75+ CUDA device and a 2-D fp16
activation. ``post_init`` peak is the delta of ``torch.cuda.max_memory_allocated``
over the checkpoint layer already resident on device. ``retained`` is the sum
of parameter and buffer bytes after conversion. Forward peak is the delta over
the resident activation, and latency is the median wall-clock time including a
device synchronize.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from gptqmodel.nn_modules.qlinear.humming import (
    AwqHummingLinear,
    HummingFP8Linear,
    HummingLinear,
    HummingMXFP4Linear,
)
from gptqmodel.utils.humming import humming_supported_device_indices


def _device(index: int | None = None) -> torch.device:
    indices = humming_supported_device_indices()
    if not indices:
        raise SystemExit("Humming needs an SM75+ CUDA device.")
    if index is not None:
        if index not in indices:
            raise SystemExit(f"CUDA device {index} is not supported by Humming.")
        return torch.device("cuda", index)
    return torch.device("cuda", indices[0])


def _quantize(weight: torch.Tensor, bits: int, group_size: int, sym: bool):
    out_features, in_features = weight.shape
    levels = (1 << bits) - 1
    half_range = 1 << (bits - 1)
    groups = in_features // group_size
    codes = torch.empty_like(weight)
    scales = torch.empty((out_features, groups), dtype=weight.dtype)
    zeros = torch.empty((out_features, groups), dtype=weight.dtype)
    for group in range(groups):
        block = weight[:, group * group_size : (group + 1) * group_size]
        if sym:
            scale = block.abs().amax(dim=1, keepdim=True) / (half_range - 1)
            zero = torch.full_like(scale, float(half_range))
        else:
            low = block.amin(dim=1, keepdim=True)
            high = block.amax(dim=1, keepdim=True)
            scale = (high - low) / levels
            zero = torch.round(-low / scale.clamp_min(torch.finfo(weight.dtype).eps))
            zero = zero.clamp(0, levels)
        scale = scale.clamp_min(torch.finfo(weight.dtype).eps)
        codes[:, group * group_size : (group + 1) * group_size] = torch.round(
            block / scale + zero
        ).clamp_(0, levels)
        scales[:, group] = scale.squeeze(1)
        zeros[:, group] = zero.squeeze(1)
    return codes, scales, zeros


def _pack_gptq(codes: torch.Tensor, bits: int) -> torch.Tensor:
    pack_factor = 32 // bits
    mask = (1 << bits) - 1
    out_features, in_features = codes.shape
    words = torch.zeros((in_features // pack_factor, out_features), dtype=torch.int64)
    for index in range(pack_factor):
        field = codes[:, index::pack_factor].T.to(torch.int64) & mask
        words |= field << (bits * index)
    return words.to(torch.int32)


def _pack_gptq_zeros(zeros: torch.Tensor, bits: int) -> torch.Tensor:
    pack_factor = 32 // bits
    mask = (1 << bits) - 1
    out_features, groups = zeros.shape
    words = torch.zeros((groups, out_features // pack_factor), dtype=torch.int64)
    for index in range(pack_factor):
        field = zeros.T[:, index::pack_factor].to(torch.int64) & mask
        words |= field << (bits * index)
    return words.to(torch.int32)


def _pack_awq(codes: torch.Tensor, bits: int) -> torch.Tensor:
    pack_factor = 32 // bits
    order = [0, 2, 4, 6, 1, 3, 5, 7]
    rows, columns = codes.shape
    grouped = (codes.to(torch.int64) & ((1 << bits) - 1)).reshape(
        rows, columns // pack_factor, pack_factor
    )
    grouped = grouped[:, :, order]
    words = torch.zeros((rows, columns // pack_factor), dtype=torch.int64)
    for index in range(pack_factor):
        words |= grouped[:, :, index] << (bits * index)
    return words.to(torch.int32)


def _make_gptq(device: torch.device, in_f: int, out_f: int, sym: bool):
    dtype = torch.float16
    bits, group = 4, 128
    torch.manual_seed(101)
    weight = torch.randn((out_f, in_f), dtype=dtype) * 0.5
    codes, scales, zeros = _quantize(weight, bits=bits, group_size=group, sym=sym)
    module = HummingLinear(
        bits=bits,
        group_size=group,
        desc_act=False,
        sym=sym,
        in_features=in_f,
        out_features=out_f,
        bias=True,
        pack_dtype=torch.int32,
        dtype=dtype,
    )
    module.qweight = torch.nn.Parameter(_pack_gptq(codes, bits), requires_grad=False)
    module.scales = torch.nn.Parameter(scales.T.contiguous(), requires_grad=False)
    module.qzeros = torch.nn.Parameter(_pack_gptq_zeros(zeros, bits), requires_grad=False)
    module.g_idx = torch.nn.Parameter(
        torch.arange(in_f, dtype=torch.int32) // group, requires_grad=False
    )
    module.qzero_format(format=2)
    module.bias = torch.randn(out_f, dtype=dtype)
    return module.to(device)


def _make_awq(device: torch.device, in_f: int, out_f: int):
    dtype = torch.float16
    bits, group = 4, 128
    torch.manual_seed(202)
    weight = torch.randn((out_f, in_f), dtype=dtype) * 0.5
    codes, scales, zeros = _quantize(weight, bits=bits, group_size=group, sym=False)
    module = AwqHummingLinear(
        bits=bits,
        group_size=group,
        desc_act=False,
        sym=False,
        in_features=in_f,
        out_features=out_f,
        bias=True,
        pack_dtype=torch.int32,
        dtype=dtype,
    )
    module.qweight = torch.nn.Parameter(_pack_awq(codes.T.contiguous(), bits), requires_grad=False)
    module.scales = torch.nn.Parameter(scales.T.contiguous(), requires_grad=False)
    module.qzeros = torch.nn.Parameter(_pack_awq(zeros.T.contiguous(), bits), requires_grad=False)
    module.bias = torch.randn(out_f, dtype=dtype)
    return module.to(device)


def _make_fp8(device: torch.device, in_f: int, out_f: int):
    dtype = torch.float16
    torch.manual_seed(303)
    source = torch.randn(out_f, in_f) * 0.05
    module = HummingFP8Linear(
        bits=8,
        in_features=in_f,
        out_features=out_f,
        bias=False,
        register_buffers=True,
        weight_scale_method="row",
        weight_scale_semantics="inverse",
        dtype=dtype,
    ).to(device)
    multiplier = (448.0 / source.abs().amax(dim=1).clamp_min(1e-8)).float()
    codes = (source / multiplier.view(-1, 1)).to(torch.float8_e4m3fn)
    module.weight.copy_(codes.to(device))
    module.weight_scale_inv.copy_(multiplier.reciprocal().to(device))
    return module


def _make_mxfp4(device: torch.device, in_f: int, out_f: int):
    from gptqmodel.quantization.macaq import (
        mxfp4_rtn_signed_index,
        pack_mxfp4_from_signed_index,
    )

    torch.manual_seed(404)
    weight = torch.randn(out_f, in_f, device=device) * 0.05
    index, log2_scale, *_ = mxfp4_rtn_signed_index(weight)
    packed, scales = pack_mxfp4_from_signed_index(index, log2_scale)
    module = HummingMXFP4Linear(
        bits=4,
        in_features=in_f,
        out_features=out_f,
        bias=False,
        register_buffers=True,
        dtype=torch.float16,
    ).to(device)
    module.W_packed.copy_(packed)
    module.W_scales.copy_(scales.view(torch.uint8))
    return module


def _payload_bytes(module: torch.nn.Module) -> int:
    tensors = list(module.parameters()) + list(module.buffers())
    return sum(t.numel() * t.element_size() for t in tensors if isinstance(t, torch.Tensor))


def _measure(
    device: torch.device,
    name: str,
    builder,
    in_f: int,
    out_f: int,
    ms,
    iterations: int,
    batches: int,
):
    module = builder(device, in_f, out_f)
    payload = _payload_bytes(module)
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    module.post_init()
    torch.cuda.synchronize()
    init_ms = (time.perf_counter() - start) * 1e3
    peak = torch.cuda.max_memory_allocated() - base
    retained = _payload_bytes(module)
    print(
        f"[{name}] payload={payload / 2**20:.3f} MiB post_init_peak={peak / 2**20:.3f} MiB "
        f"retained={retained / 2**20:.3f} MiB post_init_ms={init_ms:.1f}"
    )
    for m in ms:
        x = torch.randn(m, in_f, dtype=torch.float16, device=device)
        module(x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        module(x)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - base
        samples = []
        for _ in range(batches):
            start = time.perf_counter()
            for _ in range(iterations):
                module(x)
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - start) * 1e3 / iterations)
        print(
            f"  M={m} forward_peak={peak / 2**20:.3f} MiB "
            f"median={statistics.median(samples):.3f} ms"
        )
    return module


def _measure_wider_activation(
    device: torch.device, module, in_f: int, out_f: int, rows: int
):
    backing = torch.randn(rows, in_f * 2, dtype=torch.float32, device=device)
    x = backing[:, ::2]
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    module(x)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    print(
        f"[wider_fp32_strided] rows={rows} out={out_f} "
        f"forward_peak={peak / 2**20:.3f} MiB"
    )


def _measure_nonviewable_wider_activation(
    device: torch.device, module, in_f: int, out_f: int, rows: int
):
    batch = 2
    if rows % batch:
        raise SystemExit("--wider-rows must be even for the non-viewable fixture")
    sequence = rows // batch
    backing = torch.randn(sequence, batch, in_f, dtype=torch.float32, device=device)
    x = backing.transpose(0, 1)
    assert not x.is_contiguous()
    assert x.reshape(-1, in_f).data_ptr() != x.data_ptr()
    torch.cuda.synchronize(device)
    base = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    module(x)
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - base
    print(
        f"[wider_fp32_nonviewable] rows={rows} out={out_f} "
        f"forward_peak={peak / 2**20:.3f} MiB"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-features", type=int, default=4096)
    parser.add_argument("--out-features", type=int, default=4096)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 16, 512, 2048])
    parser.add_argument("--device", type=int, default=None)
    parser.add_argument("--wider-rows", type=int, default=512)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--batches", type=int, default=5)
    args = parser.parse_args()

    device = _device(args.device)
    torch.cuda.set_device(device)
    print(f"device={torch.cuda.get_device_name(device)} index={device.index}")
    in_f, out_f, ms = args.in_features, args.out_features, args.rows
    for name, builder in (
        ("gptq_sym", lambda d, i, o: _make_gptq(d, i, o, True)),
        ("gptq_asym", lambda d, i, o: _make_gptq(d, i, o, False)),
        ("awq", _make_awq),
        ("fp8_row", _make_fp8),
        ("mxfp4", _make_mxfp4),
    ):
        _measure(
            device,
            name,
            builder,
            in_f,
            out_f,
            ms,
            args.iterations,
            args.batches,
        )
    wider_module = _make_gptq(device, in_f, out_f, True)
    wider_module.post_init()
    _measure_wider_activation(device, wider_module, in_f, out_f, args.wider_rows)
    _measure_nonviewable_wider_activation(
        device, wider_module, in_f, out_f, args.wider_rows
    )


if __name__ == "__main__":
    main()
