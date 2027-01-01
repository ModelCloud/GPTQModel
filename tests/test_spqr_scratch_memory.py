# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""SpQR bounded scratch, independent decode parity, and bit-packing oracles."""

from __future__ import annotations

import pytest
import torch

from gptqmodel import CalibrationConfig
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.spqr_processor import SpQRProcessor
from gptqmodel.nn_modules.qlinear.spqr import SpQRLinear
from gptqmodel.quantization.config import SpQRConfig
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
    for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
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


def _measured_peak_mib(fn):
    fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    result = fn()
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - baseline) / _MIB
    return result, peak


def _drain_device_warmups():
    from gptqmodel import get_device_thread_pool

    get_device_thread_pool().wait()
    torch.cuda.synchronize()


def _cuda_workspace_mib():
    """Measure the cuBLAS workspace that every FP32 GEMM allocates once."""

    a = torch.randn(1, 16, device="cuda")
    b = torch.randn(16, 16, device="cuda")
    return _peak_delta_mib(lambda: torch.mm(a, b))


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
    workspace = _cuda_workspace_mib()
    for rows, limit in ((1, 8.0), (16, 8.0), (2048, 26.0)):
        x = torch.randn(rows, 1024, device="cuda", dtype=torch.float16)
        with torch.inference_mode():
            peak = _peak_delta_mib(lambda: module(x)) - workspace
        assert peak <= limit, f"SpQR forward M={rows} transient scratch {peak:.1f} MiB exceeds {limit:.1f} MiB"


@pytest.fixture(scope="module")
def _cuda_spqr_wide():
    if not torch.cuda.is_available():
        pytest.skip("CUDA scratch measurement")
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(13)
    weight = torch.randn((4096, 1024), generator=generator, device=device, dtype=torch.float16) * 0.2
    result = fit_spqr_weight(
        weight,
        hessian=None,
        outlier_relative_threshold=0.2,
        simplified_outliers=True,
    )
    linear = torch.nn.Linear(1024, 4096, bias=False, device=device, dtype=torch.float16)
    module = SpQRLinear(
        bits=3,
        in_features=1024,
        out_features=4096,
        bias=False,
        dtype=torch.float16,
    ).to(device)
    module.pack(linear=linear, spqr_result=result)
    return module


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA scratch measurement")
def test_forward_wide_output_scratch_is_bounded(_cuda_spqr_wide):
    module = _cuda_spqr_wide
    workspace = _cuda_workspace_mib()
    for rows, limit in ((1, 8.0), (16, 8.0), (2048, 44.0)):
        x = torch.randn(rows, 1024, device="cuda", dtype=torch.float16)
        with torch.inference_mode():
            peak = _peak_delta_mib(lambda: module(x)) - workspace
        assert peak <= limit, (
            f"SpQR wide forward M={rows} transient scratch {peak:.1f} MiB "
            f"exceeds {limit:.1f} MiB"
        )


def _forward_oracle_case(out_features, in_features, device, dtype):
    generator = torch.Generator(device=device).manual_seed(29)
    weight = torch.randn(
        (out_features, in_features), generator=generator, device=device, dtype=torch.float32
    ) * 0.2
    if out_features > 1:
        weight[1].zero_()
    weight[0, min(2, in_features - 1)] = 6.0
    result = fit_spqr_weight(
        weight,
        hessian=None,
        outlier_relative_threshold=0.2,
        simplified_outliers=True,
    )
    linear = torch.nn.Linear(in_features, out_features, bias=True, device=device)
    with torch.no_grad():
        linear.weight.copy_(weight)
        linear.bias.copy_(
            torch.randn(out_features, generator=generator, device=device) * 0.1
        )
    module = SpQRLinear(
        bits=3,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        row_group_size=result.row_group_size,
        layout_version=result.layout_version,
        dtype=dtype,
    ).to(device)
    module.pack(linear=linear, spqr_result=result)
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
    oracle_weight = _reference_decode(
        *payload,
        out_features=out_features,
        in_features=in_features,
        dtype=torch.float64,
    )
    return module, oracle_weight, linear.bias.detach().double()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "out_features,in_features,rows",
    [(17, 33, 1), (17, 33, 16), (37, 64, 37), (128, 96, 7)],
)
def test_forward_matches_independent_fp64_oracle(
    device, dtype, out_features, in_features, rows, monkeypatch
):
    monkeypatch.setattr(SpQRLinear, "FORWARD_FP32_OUTPUT_VALUES", 0)
    module, oracle_weight, oracle_bias = _forward_oracle_case(
        out_features, in_features, device, dtype
    )
    generator = torch.Generator(device=device).manual_seed(41)
    x = torch.randn((rows, in_features), generator=generator, device=device, dtype=dtype)
    with torch.inference_mode():
        out = module(x)
    expected = torch.nn.functional.linear(
        x.double(), oracle_weight, oracle_bias
    )
    assert out.dtype == dtype
    assert out.shape == (rows, out_features)
    tolerance = 2e-2 if dtype is not torch.float32 else 1e-4
    torch.testing.assert_close(
        out.double(), expected, rtol=tolerance, atol=tolerance
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA prefill oracle")
def test_forward_prefill_matches_independent_fp64_oracle(monkeypatch):
    monkeypatch.setattr(SpQRLinear, "FORWARD_FP32_OUTPUT_VALUES", 0)
    module, oracle_weight, oracle_bias = _forward_oracle_case(
        128, 96, "cuda", torch.float16
    )
    generator = torch.Generator(device="cuda").manual_seed(43)
    x = torch.randn((2048, 96), generator=generator, device="cuda", dtype=torch.float16)
    with torch.inference_mode():
        out = module(x)
    expected = torch.nn.functional.linear(x.double(), oracle_weight, oracle_bias)
    torch.testing.assert_close(out.double(), expected, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_forward_row_chunks_match_single_chunk(device, dtype, monkeypatch):
    monkeypatch.setattr(SpQRLinear, "FORWARD_FP32_OUTPUT_VALUES", 0)
    module, _, _ = _forward_oracle_case(64, 48, device, dtype)
    generator = torch.Generator(device=device).manual_seed(47)
    x = torch.randn((37, 48), generator=generator, device=device, dtype=dtype)
    with torch.inference_mode():
        expected = module(x)
        calls = 0
        linear = torch.nn.functional.linear

        def counting_linear(*args, **kwargs):
            nonlocal calls
            calls += 1
            return linear(*args, **kwargs)

        monkeypatch.setattr(torch.nn.functional, "linear", counting_linear)
        monkeypatch.setattr(SpQRLinear, "FORWARD_ROW_VALUES", 3 * 48)
        chunked = module(x)
    assert calls == 13
    tolerance = 2e-2 if dtype is torch.float16 else 1e-4
    torch.testing.assert_close(
        chunked, expected, rtol=tolerance, atol=tolerance
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_forward_dtype_output_path_matches_fp32_output_path(device, dtype, monkeypatch):
    module, _, _ = _forward_oracle_case(64, 48, device, dtype)
    generator = torch.Generator(device=device).manual_seed(53)
    x = torch.randn((7, 48), generator=generator, device=device, dtype=dtype)
    with torch.inference_mode():
        legacy = module(x)
        monkeypatch.setattr(SpQRLinear, "FORWARD_FP32_OUTPUT_VALUES", 0)
        direct = module(x)
    assert torch.equal(direct, legacy)


def _spqr_payload(result):
    return (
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


def _processor_task(linear, *, calculate_w_wq_diff=False):
    named = NamedModule(linear, "proj", "model.layers.0.proj", layer_index=0)
    processor = SpQRProcessor(
        tokenizer=None,
        qcfg=SpQRConfig(simplified_outliers=True),
        calibration=CalibrationConfig(),
        calculate_w_wq_diff=calculate_w_wq_diff,
    )
    processor.total_calibration_tokens = 4
    processor.preprocess(named)
    task = processor.tasks["proj"]
    task.nsamples = 0
    return named, processor, task


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA scratch measurement")
@pytest.mark.parametrize(
    "dtype,limit",
    [
        (torch.float16, 14.0),
        (torch.bfloat16, 14.0),
        (torch.float32, 18.0),
    ],
)
def test_processor_task_uses_source_dtype_and_bounded_scratch(dtype, limit):
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(19)
    linear = torch.nn.Linear(1024, 1024, bias=False, device=device, dtype=dtype)
    with torch.no_grad():
        linear.weight.copy_(
            torch.randn((1024, 1024), generator=generator, device=device, dtype=dtype)
            * 0.2
        )
    source = linear.weight.detach().clone()
    named, processor, task = _processor_task(linear)
    _drain_device_warmups()
    measured, peak = _measured_peak_mib(task.quantize)
    result = measured[0]
    assert peak <= limit, (
        f"SpQR task quantization scratch {peak:.1f} MiB exceeds {limit:.1f} MiB"
    )
    assert result.quantized_weight.dtype == dtype

    expected = fit_spqr_weight(
        source,
        hessian=None,
        outlier_relative_threshold=0.2,
        simplified_outliers=True,
    )
    assert torch.equal(result.quantized_weight, expected.quantized_weight)
    for actual, reference in zip(_spqr_payload(result), _spqr_payload(expected)):
        assert torch.equal(actual, reference)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA scratch measurement")
def test_processor_weight_diff_scratch_is_bounded_and_matches_fp32():
    device = torch.device("cuda")
    size = 2048
    generator = torch.Generator(device=device).manual_seed(23)
    warm = torch.nn.Linear(size, size, bias=True, device=device, dtype=torch.float16)
    with torch.no_grad():
        warm.weight.copy_(
            torch.randn((size, size), generator=generator, device=device, dtype=torch.float16)
            * 0.2
        )
        warm.bias.copy_(
            torch.randn((size,), generator=generator, device=device, dtype=torch.float16)
            * 0.1
        )
    named_warm, processor_warm, _ = _processor_task(warm, calculate_w_wq_diff=True)
    processor_warm.process(named_warm)
    _drain_device_warmups()
    del named_warm, processor_warm, warm
    torch.cuda.empty_cache()

    linear = torch.nn.Linear(size, size, bias=True, device=device, dtype=torch.float16)
    with torch.no_grad():
        linear.weight.copy_(
            torch.randn((size, size), generator=generator, device=device, dtype=torch.float16)
            * 0.2
        )
        linear.bias.copy_(
            torch.randn((size,), generator=generator, device=device, dtype=torch.float16)
            * 0.1
        )
    source = linear.weight.detach().clone()
    named, processor, _ = _processor_task(linear, calculate_w_wq_diff=True)
    _drain_device_warmups()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    processor.process(named)
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - baseline) / _MIB
    assert peak <= 50.0, f"SpQR processor diff scratch {peak:.1f} MiB exceeds 50.0 MiB"

    replay = named.state["wq"]
    actual = named.state["w_wq_diff"]
    expected = source.detach().cpu().to(torch.float32) - replay.to(torch.float32)
    assert torch.equal(actual.cpu(), expected)
    assert torch.equal(named.weight.data.cpu(), replay)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA scratch measurement")
def test_forward_output_tile_scratch_is_bounded():
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(29)
    weight = (
        torch.randn((2048, 512), generator=generator, device=device, dtype=torch.float16)
        * 0.2
    )
    result = fit_spqr_weight(
        weight,
        hessian=None,
        outlier_relative_threshold=0.2,
        simplified_outliers=True,
    )
    linear = torch.nn.Linear(512, 2048, bias=True, device=device, dtype=torch.float16)
    module = SpQRLinear(
        bits=3,
        in_features=512,
        out_features=2048,
        bias=True,
        row_group_size=result.row_group_size,
        layout_version=result.layout_version,
        dtype=torch.float16,
    ).to(device)
    module.pack(linear=linear, spqr_result=result)
    x = torch.randn((8192, 512), device=device, dtype=torch.float16)
    workspace = _cuda_workspace_mib()
    _drain_device_warmups()
    with torch.inference_mode():
        peak = _peak_delta_mib(lambda: module(x)) - workspace
    assert peak <= 100.0, (
        f"SpQR forward output-tile scratch {peak:.1f} MiB exceeds 100.0 MiB"
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_forward_output_tile_chunks_match_fp64_oracle(device, dtype, monkeypatch):
    monkeypatch.setattr(SpQRLinear, "FORWARD_FP32_OUTPUT_VALUES", 0)
    monkeypatch.setattr(SpQRLinear, "FORWARD_OUTPUT_TILE_VALUES", 51, raising=False)
    module, oracle_weight, oracle_bias = _forward_oracle_case(17, 33, device, dtype)
    generator = torch.Generator(device=device).manual_seed(59)
    x = torch.randn((7, 33), generator=generator, device=device, dtype=dtype)
    with torch.inference_mode():
        out = module(x)
    expected = torch.nn.functional.linear(
        x.double(), oracle_weight, oracle_bias
    )
    tolerance = 2e-2 if dtype is not torch.float32 else 1e-4
    torch.testing.assert_close(out.double(), expected, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_forward_row_and_tile_chunks_match_fp64_oracle(device, dtype, monkeypatch):
    monkeypatch.setattr(SpQRLinear, "FORWARD_FP32_OUTPUT_VALUES", 0)
    monkeypatch.setattr(SpQRLinear, "FORWARD_ROW_VALUES", 4 * 48, raising=False)
    monkeypatch.setattr(SpQRLinear, "FORWARD_OUTPUT_TILE_VALUES", 2 * 64, raising=False)
    module, oracle_weight, oracle_bias = _forward_oracle_case(64, 48, device, dtype)
    generator = torch.Generator(device=device).manual_seed(61)
    x = torch.randn((7, 48), generator=generator, device=device, dtype=dtype)
    with torch.inference_mode():
        calls = 0
        linear = torch.nn.functional.linear

        def counting_linear(*args, **kwargs):
            nonlocal calls
            calls += 1
            return linear(*args, **kwargs)

        monkeypatch.setattr(torch.nn.functional, "linear", counting_linear)
        out = module(x)
    assert calls == 4
    expected = torch.nn.functional.linear(
        x.double(), oracle_weight, oracle_bias
    )
    tolerance = 2e-2 if dtype is torch.float16 else 1e-4
    torch.testing.assert_close(out.double(), expected, rtol=tolerance, atol=tolerance)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA peak allocation measurement")
def test_padded_spqr_export_casts_without_compact_fp32_copy():
    # One padded column, 128 groups of 16, and no sparse overrides.
    rows, columns = 2048, 2047
    codes = torch.zeros((rows, 768), dtype=torch.uint8, device="cuda")
    pairs = torch.zeros((rows, 96), dtype=torch.uint8, device="cuda")
    metadata = torch.ones((128, 128), dtype=torch.float32, device="cuda")
    offsets = torch.zeros(rows + 1, dtype=torch.int32, device="cuda")
    indices = torch.empty(0, dtype=torch.int32, device="cuda")
    values = torch.empty(0, dtype=torch.float32, device="cuda")

    def run():
        return decode_spqr_weight(
            codes, pairs, metadata, metadata, metadata, metadata, offsets, indices, values,
            out_features=rows, in_features=columns, dtype=torch.float16, validate=False,
        )

    result, peak = _measured_peak_mib(run)
    assert result.shape == (rows, columns)
    assert result.is_contiguous() and result.dtype == torch.float16
    assert peak < 36, f"Padded SpQR export used {peak:.1f} MiB"
