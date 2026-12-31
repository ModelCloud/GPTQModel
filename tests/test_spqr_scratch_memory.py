# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""SpQR bounded scratch, independent decode parity, and bit-packing oracles."""

from __future__ import annotations

import pytest
import torch

from gptqmodel.nn_modules.qlinear.spqr import SpQRLinear
from gptqmodel.quantization.spqr import fit_spqr_weight
from gptqmodel.quantization.spqr_codec import (
    decode_spqr_rows,
    decode_spqr_weight,
    pack_codes,
    unpack_codes,
)


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
_MIB = 1024 * 1024


def _oracle_bytes(rows, bits):
    nbytes = (len(rows[0]) * bits + 7) // 8
    out = []
    for row in rows:
        data = bytearray(nbytes)
        for col, value in enumerate(row):
            for bit in range(bits):
                if (value >> bit) & 1:
                    position = col * bits + bit
                    data[position // 8] |= 1 << (position % 8)
        out.append(list(data))
    return out


def _reference_unpack(packed, rows, columns, bits=3):
    positions = torch.arange(columns, device=packed.device, dtype=torch.int64) * bits
    result = torch.zeros((rows, columns), dtype=torch.int64, device=packed.device)
    for bit in range(bits):
        offset = positions + bit
        plane = (packed[:, offset // 8] >> (offset % 8)) & 1
        result |= plane.to(torch.int64) << bit
    return result


def _reference_decode(
    qweight,
    group_codes,
    ss,
    zs,
    sz,
    zz,
    rows,
    cols,
    vals,
    *,
    out_features,
    in_features,
    group_size=16,
    row_group_size=16,
    row_start=0,
    row_stop=None,
    dtype=torch.float64,
):
    if row_stop is None:
        row_stop = out_features
    tile_rows = row_stop - row_start
    device = qweight.device
    work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    groups = (in_features + group_size - 1) // group_size
    q_codes = _reference_unpack(qweight[row_start:row_stop], tile_rows, in_features, bits=3)
    group_values = _reference_unpack(group_codes[row_start:row_stop], tile_rows, groups * 2, bits=3)
    pair = group_values.reshape(tile_rows, groups, 2)
    s_codes = pair[..., 0]
    z_codes = pair[..., 1]
    global_rows = torch.arange(row_start, row_stop, device=device, dtype=torch.int64)
    row_blocks = global_rows // row_group_size
    scale = ss[row_blocks].to(work_dtype) * (s_codes.to(work_dtype) - zs[row_blocks].to(work_dtype))
    zero = sz[row_blocks].to(work_dtype) * (z_codes.to(work_dtype) - zz[row_blocks].to(work_dtype))
    expanded_scale = scale.repeat_interleave(group_size, dim=1)[:, :in_features]
    expanded_zero = zero.repeat_interleave(group_size, dim=1)[:, :in_features]
    decoded = expanded_scale * (q_codes.to(work_dtype) - expanded_zero)
    lo = int(rows[row_start].item())
    hi = int(rows[row_stop].item())
    if hi > lo:
        counts = rows[row_start + 1 : row_stop + 1] - rows[row_start:row_stop]
        local_rows = torch.repeat_interleave(
            torch.arange(tile_rows, device=device, dtype=torch.int64),
            counts.to(torch.int64),
        )
        decoded[local_rows, cols[lo:hi].to(torch.int64)] = vals[lo:hi].to(work_dtype)
    return decoded.to(dtype)


def test_pack_and_unpack_match_oracle_across_widths_and_chunks():
    for bits in (1, 2, 3, 5, 8):
        codes = torch.randint(0, 1 << bits, (4, 19), generator=torch.Generator().manual_seed(bits))
        packed = pack_codes(codes, bits=bits)
        assert packed.tolist() == _oracle_bytes(codes.tolist(), bits)
        assert torch.equal(unpack_codes(packed, 4, 19, bits=bits), codes)

    # Cross a packing chunk boundary and an unpack chunk boundary, with a
    # partial padding byte at the end of each row.
    generator = torch.Generator().manual_seed(41)
    codes = torch.randint(0, 8, (400, 2049), generator=generator, dtype=torch.int64)
    packed = pack_codes(codes, bits=3)
    assert packed.shape == (400, (2049 * 3 + 7) // 8)
    assert not bool((packed[:, -1] & 0xF0).any())
    assert torch.equal(unpack_codes(packed, 400, 2049, bits=3), codes)
    assert torch.equal(
        unpack_codes(packed, 400, 2049, bits=3, dtype=torch.uint8),
        codes.to(torch.uint8),
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(17, 33), (37, 64)])
@pytest.mark.parametrize("threshold", [0.2, float("inf")])
def test_decode_matches_independent_reference_bitwise(device, shape, threshold):
    out_features, in_features = shape
    generator = torch.Generator(device=device).manual_seed(17)
    weight = torch.randn(shape, generator=generator, device=device, dtype=torch.float16) * 0.2
    weight[0, 2] = 6.0
    if in_features > 33:
        weight[-1, -2] = -5.0
    result = fit_spqr_weight(
        weight,
        hessian=None,
        outlier_relative_threshold=threshold,
        simplified_outliers=True,
    )
    payload = (
        result.qweight,
        result.group_codes,
        result.ss,
        result.zs,
        result.sz,
        result.zz,
        result.rows,
        result.cols,
        result.vals,
    )
    mid = max(1, out_features // 2)
    for dtype in (torch.float32, torch.float64):
        for row_start, row_stop in ((0, out_features), (mid - 1, out_features)):
            expected = _reference_decode(
                *payload,
                out_features=out_features,
                in_features=in_features,
                row_start=row_start,
                row_stop=row_stop,
                dtype=dtype,
            )
            actual = decode_spqr_rows(
                *payload,
                out_features=out_features,
                in_features=in_features,
                row_start=row_start,
                row_stop=row_stop,
                dtype=dtype,
                validate=False,
            )
            assert torch.equal(actual, expected)
    assert torch.equal(
        decode_spqr_weight(
            *payload,
            out_features=out_features,
            in_features=in_features,
            dtype=torch.float32,
            validate=False,
        ),
        _reference_decode(
            *payload,
            out_features=out_features,
            in_features=in_features,
            dtype=torch.float32,
        ),
    )


def _peak_delta_mib(fn):
    fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    result = fn()
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - baseline) / _MIB
    del result
    torch.cuda.empty_cache()
    return peak


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA scratch measurement")
def test_fit_spqr_weight_transient_scratch_is_bounded():
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(7)
    weight = torch.randn((1024, 1024), generator=generator, device=device, dtype=torch.float16) * 0.2

    def run():
        return fit_spqr_weight(
            weight,
            hessian=None,
            outlier_relative_threshold=0.2,
            simplified_outliers=True,
        )

    peak = _peak_delta_mib(run)
    assert peak <= 20.0, f"SpQR solver transient scratch {peak:.1f} MiB exceeds 20 MiB"


@pytest.fixture(scope="module")
def _cuda_spqr_1024():
    if not torch.cuda.is_available():
        pytest.skip("CUDA scratch measurement")
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(11)
    weight = torch.randn((1024, 1024), generator=generator, device=device, dtype=torch.float16) * 0.2
    result = fit_spqr_weight(
        weight,
        hessian=None,
        outlier_relative_threshold=0.2,
        simplified_outliers=True,
    )
    linear = torch.nn.Linear(1024, 1024, bias=False, device=device, dtype=torch.float16)
    module = SpQRLinear(
        bits=3,
        in_features=1024,
        out_features=1024,
        bias=False,
        dtype=torch.float16,
    ).to(device)
    module.pack(linear=linear, spqr_result=result)
    return module, result


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA scratch measurement")
def test_decode_rows_transient_scratch_is_bounded(_cuda_spqr_1024):
    _, result = _cuda_spqr_1024
    payload = (
        result.qweight,
        result.group_codes,
        result.ss,
        result.zs,
        result.sz,
        result.zz,
        result.rows,
        result.cols,
        result.vals,
    )

    def run():
        return decode_spqr_rows(
            *payload,
            out_features=1024,
            in_features=1024,
            row_start=0,
            row_stop=1024,
            dtype=torch.float32,
            validate=False,
        )

    peak = _peak_delta_mib(run)
    assert peak <= 16.0, f"SpQR decode scratch {peak:.1f} MiB exceeds 16 MiB"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA scratch measurement")
def test_forward_scratch_is_bounded_for_decode_and_prefill(_cuda_spqr_1024):
    module, _ = _cuda_spqr_1024
    for rows, limit in ((1, 16.0), (16, 16.0), (2048, 42.0)):
        x = torch.randn(rows, 1024, device="cuda", dtype=torch.float16)
        with torch.inference_mode():
            peak = _peak_delta_mib(lambda: module(x))
        assert peak <= limit, f"SpQR forward M={rows} transient scratch {peak:.1f} MiB exceeds {limit:.1f} MiB"
