# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bounded scratch and numerical parity for RPTQ codec, decode and solver."""

from __future__ import annotations

import gc
import weakref
from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear.rptq import RPTQLinear
from gptqmodel.quantization import FORMAT
from gptqmodel.quantization.rptq import decode_result_weight, solve_rptq_weight
from gptqmodel.quantization.rptq_codec import (
    balanced_bounds,
    decode_weight,
    pack_codes,
    unpack_codes,
)


MIB = 1024 * 1024
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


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


def _measure_peak(device: str, run, ignore=()) -> int:
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        result = run()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - baseline
        del result
        return peak
    probe = _LiveBytesProbe(ignore)
    with probe:
        result = run()
    del result
    gc.collect()
    return probe.peak


def _oracle_pack_row(row, bits):
    out = bytearray((len(row) * bits + 7) // 8)
    offset = 1 << (bits - 1)
    for index, signed in enumerate(row):
        unsigned = signed + offset
        for bit in range(bits):
            position = index * bits + bit
            if (unsigned >> bit) & 1:
                out[position // 8] |= 1 << (position % 8)
    return list(out)


def _oracle_unpack_row(packed, columns, bits):
    signed = []
    offset = 1 << (bits - 1)
    for index in range(columns):
        value = 0
        for bit in range(bits):
            position = index * bits + bit
            value |= ((packed[position // 8] >> (position % 8)) & 1) << bit
        signed.append(value - offset)
    return signed


def _reference_decode(
    codes,
    scales,
    zeros,
    perm,
    bounds,
    clusters,
    dtype,
    work_dtype,
):
    sizes = (bounds[1:] - bounds[:-1]).to(torch.int64)
    cluster_of_column = torch.repeat_interleave(
        torch.arange(clusters, dtype=torch.int64, device=bounds.device), sizes
    )
    scale_cols = scales.to(work_dtype)[:, cluster_of_column]
    zero_cols = zeros.to(work_dtype)[:, cluster_of_column]
    decoded_perm = scale_cols * (codes.to(work_dtype) - zero_cols)
    original = torch.empty_like(decoded_perm)
    original[:, perm.to(torch.int64)] = decoded_perm
    return original.to(dtype)


def _reference_activation(values, perm, bounds, bits, dynamic, act_scales, act_zeros):
    out = values.float()[:, perm.long()]
    if bits == 16:
        return out
    bounds_list = bounds.tolist()
    lo = -(1 << (bits - 1))
    hi = (1 << (bits - 1)) - 1
    if dynamic:
        qmax = float(1 << bits)
        midpoint = float(1 << (bits - 1))
        for cluster in range(len(bounds_list) - 1):
            start, stop = bounds_list[cluster], bounds_list[cluster + 1]
            segment = out[:, start:stop]
            low = segment.amin(dim=1, keepdim=True)
            high = segment.amax(dim=1, keepdim=True)
            constant = high == low
            span_scale = (high - low) / qmax
            offset_scale = (low + high).abs() * 0.5 / (10000.0 * 0.999)
            safe_scale = low.abs().clamp(min=1e-4) / midpoint
            scale = torch.where(
                constant, safe_scale, torch.maximum(span_scale, offset_scale)
            ).clamp(min=1e-4, max=1e4)
            zero = -torch.round((low + high) / (2.0 * scale))
            codes = (torch.round(segment / scale) + zero).clamp(min=lo, max=hi)
            out[:, start:stop] = scale * (codes - zero)
        return out
    for cluster in range(len(bounds_list) - 1):
        start, stop = bounds_list[cluster], bounds_list[cluster + 1]
        scale = float(act_scales[cluster])
        zero = int(act_zeros[cluster])
        codes = (torch.round(out[:, start:stop] / scale) + zero).clamp(
            min=lo, max=hi
        )
        out[:, start:stop] = scale * (codes - zero)
    return out


def _make_module(rows, cols, clusters, bits, device, *, activation_bits=16, activation_dynamic=False):
    generator = torch.Generator().manual_seed(901 + rows + cols)
    lo = -(1 << (bits - 1))
    hi = (1 << (bits - 1)) - 1
    signed = torch.randint(
        lo, hi + 1, (rows, cols), generator=generator, dtype=torch.int32
    )
    packed = pack_codes(signed, bits)
    scales = (
        torch.rand((rows, clusters), generator=generator) * 0.2 + 0.01
    ).to(torch.float16)
    zeros = torch.randint(
        -16, 16, (rows, clusters), generator=generator, dtype=torch.int16
    )
    perm = torch.randperm(cols, generator=generator).to(torch.int32)
    bounds = balanced_bounds(cols, clusters).to(torch.int32)
    act_scales = torch.rand(clusters, generator=generator).to(torch.float16) + 0.1
    act_zeros = torch.randint(
        -8, 8, (clusters,), generator=generator, dtype=torch.int16
    )
    linear = torch.nn.Linear(cols, rows, bias=True, device=device)
    with torch.no_grad():
        linear.bias.copy_(
            torch.linspace(-0.5, 0.5, rows, device=device, dtype=torch.float32)
        )
    module = RPTQLinear(
        bits=bits,
        in_features=cols,
        out_features=rows,
        bias=True,
        activation_bits=activation_bits,
        activation_dynamic=activation_dynamic,
        clusters=clusters,
        format=FORMAT.RPTQ,
    )
    result = SimpleNamespace(
        codes=packed.to(device),
        scales=scales.to(device),
        zeros=zeros.to(device),
        perm=perm.to(device),
        bounds=bounds.to(device),
        act_scales=act_scales.to(device),
        act_zeros=act_zeros.to(device),
        in_features=cols,
        out_features=rows,
        bits=bits,
        activation_bits=activation_bits,
        activation_dynamic=activation_dynamic,
        clusters=clusters,
    )
    module.pack(linear, rptq_result=result)
    module.post_init()
    module = module.to(device)
    return module, signed, scales, zeros, perm, bounds, act_scales, act_zeros, linear


def _persistent_tensors(module):
    return tuple(
        tensor
        for tensor in (
            module.rptq_codes,
            module.rptq_scales,
            module.rptq_zeros,
            module.rptq_perm,
            module.rptq_bounds,
            module.rptq_act_scales,
            module.rptq_act_zeros,
            module.bias,
        )
        if tensor is not None
    )


@pytest.mark.parametrize(
    "bits,rows,columns",
    [(2, 7, 17), (3, 7, 17), (4, 7, 17), (8, 7, 17)],
)
@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
def test_codec_roundtrip_matches_independent_oracle_for_odd_widths(
    bits, rows, columns, device
):
    generator = torch.Generator().manual_seed(40 + bits)
    lo = -(1 << (bits - 1))
    hi = (1 << (bits - 1)) - 1
    codes = torch.randint(
        lo, hi + 1, (rows, columns), generator=generator, dtype=torch.int32
    ).to(device)
    packed = pack_codes(codes, bits)
    assert packed.device == codes.device
    expected_packed = [
        _oracle_pack_row(codes[row].tolist(), bits) for row in range(rows)
    ]
    assert packed.cpu().tolist() == expected_packed
    unpacked = unpack_codes(packed, rows, columns, bits)
    assert torch.equal(unpacked, codes)
    for row in range(rows):
        assert unpacked[row].tolist() == _oracle_unpack_row(
            expected_packed[row], columns, bits
        )


@pytest.mark.parametrize(
    "bits,rows,columns",
    [(4, 600, 2048), (8, 600, 2048)],
)
@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
def test_codec_chunk_boundary_matches_independent_oracle(bits, rows, columns, device):
    generator = torch.Generator().manual_seed(71 + bits)
    lo = -(1 << (bits - 1))
    hi = (1 << (bits - 1)) - 1
    codes = torch.randint(
        lo, hi + 1, (rows, columns), generator=generator, dtype=torch.int32
    ).to(device)
    packed = pack_codes(codes, bits)
    unpacked = unpack_codes(packed, rows, columns, bits)
    assert torch.equal(unpacked, codes)
    # Row 511/512 straddle the 262,144-element codec chunk boundary.
    packed_cpu = packed.cpu()
    for row in (0, 511, 512, rows - 1):
        expected = _oracle_pack_row(codes[row].tolist(), bits)
        assert packed_cpu[row].tolist() == expected
        assert unpacked[row].tolist() == _oracle_unpack_row(
            expected, columns, bits
        )


@pytest.mark.parametrize(
    "activation_bits,activation_dynamic",
    [(16, False), (4, True), (4, False)],
)
@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
def test_linear_decode_and_forward_match_independent_oracle(
    device, activation_bits, activation_dynamic
):
    rows, columns, clusters, bits = 64, 512, 8, 4
    (
        module,
        signed,
        scales,
        zeros,
        perm,
        bounds,
        act_scales,
        act_zeros,
        linear,
    ) = _make_module(
        rows,
        columns,
        clusters,
        bits,
        device,
        activation_bits=activation_bits,
        activation_dynamic=activation_dynamic,
    )
    signed = signed.to(device)
    scales = scales.to(device)
    zeros = zeros.to(device)
    perm = perm.to(device)
    bounds = bounds.to(device)
    act_scales = act_scales.to(device)
    act_zeros = act_zeros.to(device)
    expected_weight = _reference_decode(
        signed, scales, zeros, perm, bounds, clusters, torch.float32, torch.float32
    )
    expected_weight64 = _reference_decode(
        signed, scales, zeros, perm, bounds, clusters, torch.float32, torch.float64
    )
    decoded = module.dequantize_weight(torch.float32)
    assert torch.equal(decoded, expected_weight64)
    codec_decoded = decode_weight(
        module.rptq_codes,
        module.rptq_scales,
        module.rptq_zeros,
        module.rptq_perm,
        module.rptq_bounds,
        in_features=columns,
        out_features=rows,
        clusters=clusters,
        bits=bits,
        dtype=torch.float32,
    )
    assert torch.equal(codec_decoded, expected_weight64)

    generator = torch.Generator().manual_seed(919)
    x = torch.randn((5, columns), generator=generator).to(device)
    fake_x = _reference_activation(
        x, perm, bounds, activation_bits, activation_dynamic, act_scales, act_zeros
    )
    expected = torch.nn.functional.linear(
        fake_x, expected_weight[:, perm.long()], module.bias
    )
    actual = module(x)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    assert actual.dtype == x.dtype


@pytest.mark.parametrize(
    "solver", ["rtn", "gptq"]
)
@pytest.mark.parametrize(("rows", "columns"), [(16, 64), (768, 1024)])
@pytest.mark.parametrize("device", DEVICES)
def test_solver_matches_independent_decode_and_wide_stats(
    solver, rows, columns, device
):
    generator = torch.Generator().manual_seed(193 + rows + columns)
    weight = torch.randn((rows, columns), generator=generator).to(device)
    hessian = torch.randn((columns, columns), generator=generator)
    hessian = (hessian @ hessian.t() + torch.eye(columns)).to(device)
    channel_min = torch.rand(columns, generator=generator)
    channel_max = channel_min + torch.rand(columns, generator=generator)
    channel_min = channel_min.to(device)
    channel_max = channel_max.to(device)
    result = solve_rptq_weight(
        weight,
        hessian,
        channel_min,
        channel_max,
        bits=4,
        activation_bits=16,
        activation_dynamic=False,
        clusters=8,
        solver=solver,
        hessian_mode="full",
        blocksize=64,
        cluster_iters=3,
        name="memory-test",
    )
    decoded = decode_result_weight(result, torch.float32)
    assert torch.equal(decoded.to(device), result.quantized_weight)
    error = result.quantized_weight.to(torch.float64) - weight.to(torch.float64)
    expected_mse = float(error.square().mean().item())
    expected_projection = float(
        torch.einsum(
            "oi,ij,oj->",
            error,
            hessian.to(torch.float64),
            error,
        ).item()
    )
    assert result.stats["weight_mse"] == pytest.approx(
        expected_mse, rel=1e-9, abs=1e-12
    )
    assert result.stats["projection"] == pytest.approx(
        expected_projection, rel=1e-9, abs=1e-9
    )


@pytest.mark.parametrize("device", DEVICES)
def test_pack_codes_bounded_scratch(device):
    rows, columns, bits = 512, 2048, 4
    generator = torch.Generator().manual_seed(31)
    codes = torch.randint(
        -8, 8, (rows, columns), generator=generator, dtype=torch.int32
    ).to(device)
    peak = _measure_peak(
        device, lambda: pack_codes(codes, bits), ignore=(codes,)
    )
    assert peak < 15 * MIB, f"{device} pack peak {peak / MIB:.2f} MiB"


@pytest.mark.parametrize("device", DEVICES)
def test_unpack_codes_bounded_scratch(device):
    rows, columns, bits = 512, 2048, 4
    generator = torch.Generator().manual_seed(37)
    codes = torch.randint(
        -8, 8, (rows, columns), generator=generator, dtype=torch.int32
    ).to(device)
    packed = pack_codes(codes, bits)
    peak = _measure_peak(
        device,
        lambda: unpack_codes(packed, rows, columns, bits),
        ignore=(packed,),
    )
    assert peak < 15 * MIB, f"{device} unpack peak {peak / MIB:.2f} MiB"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("activation_bits", "activation_dynamic"), [(16, False), (4, True)]
)
def test_linear_forward_bounded_scratch(device, activation_bits, activation_dynamic):
    rows, columns, clusters, bits = 2048, 2048, 32, 4
    (
        module,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
    ) = _make_module(
        rows,
        columns,
        clusters,
        bits,
        device,
        activation_bits=activation_bits,
        activation_dynamic=activation_dynamic,
    )
    generator = torch.Generator().manual_seed(113)
    x = torch.randn((16, columns), generator=generator).to(device)
    ignore = (x, *_persistent_tensors(module))
    peak = _measure_peak(device, lambda: module(x), ignore=ignore)
    assert peak < 20 * MIB, f"{device} forward peak {peak / MIB:.2f} MiB"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(("solver", "limit_mib"), [("rtn", 40), ("gptq", 50)])
def test_solver_bounded_scratch(device, solver, limit_mib):
    size = 1024
    generator = torch.Generator().manual_seed(137)
    weight = torch.randn((size, size), generator=generator).to(device)
    hessian = torch.eye(size, dtype=torch.float32, device=device)
    channel_min = torch.zeros(size, dtype=torch.float32, device=device)
    channel_max = torch.ones(size, dtype=torch.float32, device=device)

    def run():
        return solve_rptq_weight(
            weight,
            hessian if solver == "gptq" else None,
            channel_min,
            channel_max,
            bits=4,
            activation_bits=16,
            activation_dynamic=False,
            clusters=32,
            solver=solver,
            hessian_mode="full",
            blocksize=128,
            cluster_iters=3,
            name="memory-peak",
        )

    peak = _measure_peak(
        device, run, ignore=(weight, hessian, channel_min, channel_max)
    )
    assert peak < limit_mib * MIB, (
        f"{device} {solver} solver peak {peak / MIB:.2f} MiB"
    )
