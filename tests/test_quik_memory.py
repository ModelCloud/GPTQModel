# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bounded QUIK codec, forward and quantization scratch regressions."""

from __future__ import annotations

import math
import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel import OffloadConfig
from gptqmodel.nn_modules.qlinear.quik import QUIKLinear
from gptqmodel.quantization import quik_codec
from gptqmodel.quantization.config import QuikConfig
from gptqmodel.quantization.quik import QUIK, QUIKQuantResult
from gptqmodel.quantization.quik_codec import (
    compute_row_scales,
    decode_quik_rows,
    decode_quik_weight,
    pack_codes,
    quantize_codes,
    unpack_codes,
)


MIB = 1 << 20
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes of tensors produced during one call."""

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

    def live_bytes(self):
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
        self.peak = max(self.peak, self.live_bytes())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _measure_peak(device: str, run, ignore=()) -> float:
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        result = run()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - baseline
        del result
        return peak / MIB
    probe = _LiveBytesProbe(ignore)
    with probe:
        result = run()
    del result
    return probe.peak / MIB


def _make_payload(size, kept, bits, dtype, device, seed=7):
    generator = torch.Generator().manual_seed(seed)
    low_columns = size - kept
    codes = torch.randint(
        -(1 << (bits - 1)),
        1 << (bits - 1),
        (size, low_columns),
        generator=generator,
        dtype=torch.int8,
    ).to(device)
    scales = (torch.rand(size, generator=generator) * 0.05 + 0.01).to(device=device, dtype=dtype)
    kept_weight = (torch.randn(size, kept, generator=generator) * 0.2).to(device=device, dtype=dtype)
    perm = torch.randperm(size, generator=generator).to(device=device, dtype=torch.int32)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm.long()] = torch.arange(size, dtype=torch.int32, device=device)
    rows_sum = codes.sum(dim=1, dtype=torch.int64).float() * scales.float()
    bias = (torch.randn(size, generator=generator) * 0.1).to(device=device, dtype=dtype)
    return codes, scales, kept_weight, perm, inv_perm, rows_sum, bias


def _make_module(size, kept, bits, activation_bits, dtype, device, seed=7):
    codes, scales, kept_weight, perm, inv_perm, rows_sum, bias = _make_payload(size, kept, bits, dtype, device, seed)
    result = QUIKQuantResult(
        codes=codes,
        scales=scales,
        kept_weight=kept_weight,
        perm=perm,
        inv_perm=inv_perm,
        rows_sum=rows_sum,
        quantized_weight=None,
        in_features=size,
        out_features=size,
        bits=bits,
        kept_columns=kept,
        activation_bits=activation_bits,
    )
    linear = torch.nn.Linear(size, size, bias=True, device=device, dtype=dtype)
    with torch.no_grad():
        linear.bias.copy_(bias)
    module = QUIKLinear(
        bits=bits,
        in_features=size,
        out_features=size,
        bias=True,
        kept_columns=kept,
        activation_bits=activation_bits,
        dtype=dtype,
        register_buffers=False,
    )
    module.pack(linear=linear, quik_result=result)
    return module.to(device).eval(), (codes, scales, kept_weight, perm)


def _expected_decoded(codes, scales, kept_weight, perm, in_features, out_features, dtype):
    kept_columns = int(kept_weight.shape[1])
    low = codes.to(torch.float64) * scales.to(torch.float64).unsqueeze(1)
    permuted = torch.cat((low, kept_weight.to(torch.float64)), dim=1)
    out = torch.zeros((out_features, in_features), dtype=torch.float64, device=codes.device)
    index = perm.to(torch.int64).unsqueeze(0).expand(out_features, -1)
    out.scatter_(1, index, permuted)
    assert kept_columns == int(kept_weight.shape[1])
    return out.to(dtype)


def _a4_oracle(x, codes, scales, kept_weight, perm, bias):
    low = codes.shape[1]
    perm_long = perm.to(torch.long)
    x_low = x.to(torch.float64)[:, perm_long[:low]]
    x_kept = x.to(torch.float64)[:, perm_long[low:]]
    minimum = x_low.amin(dim=1, keepdim=True)
    span = (x_low.amax(dim=1, keepdim=True) - minimum).clamp_min(15e-6)
    unsigned = (15 * (x_low - minimum) / span).round().clamp(0, 15)
    decoded_x = minimum + unsigned * (span / 15)
    weight = codes.to(torch.float64) * scales.to(torch.float64).unsqueeze(1)
    y = decoded_x @ weight.t() + x_kept @ kept_weight.to(torch.float64).t()
    if bias is not None:
        y = y + bias.to(torch.float64)
    return y


def _a16_oracle(x, codes, scales, kept_weight, perm, bias):
    weight = _expected_decoded(codes, scales, kept_weight, perm, x.shape[-1], codes.shape[0], torch.float64)
    return torch.nn.functional.linear(
        x.to(torch.float64), weight, bias.to(torch.float64) if bias is not None else None
    )


@pytest.mark.parametrize("device", DEVICES)
def test_decode_scratch_bounded_and_bitwise_parity(device):
    size = 512 if device == "cpu" else 2048
    bits, kept, dtype = 4, max(1, size // 16), torch.float16
    codes, scales, kept_weight, _, perm, inv_perm, _ = _make_payload(size, kept, bits, dtype, device, seed=11)
    qweight = pack_codes(codes, bits)
    inputs = (qweight, scales, kept_weight, perm)
    expected = _expected_decoded(codes, scales, kept_weight, perm, size, size, torch.float64)
    actual64 = decode_quik_weight(
        qweight,
        scales,
        kept_weight,
        perm,
        inv_perm,
        in_features=size,
        out_features=size,
        bits=bits,
        dtype=torch.float64,
    )
    assert torch.equal(actual64, expected)
    actual32 = decode_quik_rows(
        qweight,
        scales,
        kept_weight,
        perm,
        inv_perm,
        start=size // 4,
        stop=size // 4 + size // 2,
        in_features=size,
        out_features=size,
        bits=bits,
        dtype=torch.float32,
    )
    assert torch.equal(actual32, expected[size // 4 : size // 4 + size // 2].to(torch.float32))
    peak = _measure_peak(
        device,
        lambda: decode_quik_weight(
            qweight,
            scales,
            kept_weight,
            perm,
            inv_perm,
            in_features=size,
            out_features=size,
            bits=bits,
            dtype=torch.float32,
        ),
        inputs,
    )
    limit = 5.0 if device == "cpu" else 80.0
    assert peak < limit, f"{device} decode peak {peak:.2f} MiB"


@pytest.mark.parametrize("device", DEVICES)
def test_chunked_codec_scratch_and_parity(device, monkeypatch):
    monkeypatch.setattr(quik_codec, "_CHUNK_VALUES", 1 << 16, raising=False)
    size = 512 if device == "cpu" else 1024
    bits = 4
    generator = torch.Generator().manual_seed(23)
    codes = torch.randint(-8, 8, (size, size), generator=generator, dtype=torch.int8).to(device)
    packed = pack_codes(codes, bits)
    assert torch.equal(unpack_codes(packed, size, size, bits), codes)
    pack_peak = _measure_peak(device, lambda: pack_codes(codes, bits), (codes,))
    pack_limit = 3.0 if device == "cpu" else 8.0
    assert pack_peak < pack_limit, f"{device} pack peak {pack_peak:.2f} MiB"

    weights = (torch.randn(size, size, generator=generator) * 0.2).to(device=device, dtype=torch.float32)
    scales = compute_row_scales(weights, bits, torch.float16)
    expected_scales = (weights.to(torch.float64).abs().amax(dim=1) / float((1 << (bits - 1)) - 1)).to(torch.float16)
    assert torch.equal(scales, expected_scales)
    scales_peak = _measure_peak(device, lambda: compute_row_scales(weights, bits, torch.float16), (weights,))
    scales_limit = 2.5 if device == "cpu" else 6.0
    assert scales_peak < scales_limit, f"{device} scales peak {scales_peak:.2f} MiB"

    actual_codes = quantize_codes(weights, scales, bits)
    expected_codes = (
        torch.round(weights.to(torch.float64) / scales.to(torch.float64).unsqueeze(1)).clamp(-8, 7).to(torch.int8)
    )
    assert torch.equal(actual_codes, expected_codes)
    codes_peak = _measure_peak(device, lambda: quantize_codes(weights, scales, bits), (weights, scales))
    codes_limit = 3.5 if device == "cpu" else 8.0
    assert codes_peak < codes_limit, f"{device} codes peak {codes_peak:.2f} MiB"


@pytest.mark.parametrize("activation_bits", [4, 16])
@pytest.mark.parametrize("device", DEVICES)
def test_forward_scratch_bounded_and_oracle(device, activation_bits, monkeypatch):
    size = 512 if device == "cpu" else 2048
    bits, kept, dtype = 4, max(1, size // 16), torch.float16
    module, payload = _make_module(size, kept, bits, activation_bits, dtype, device, seed=7)
    codes, scales, kept_weight, perm = payload
    generator = torch.Generator().manual_seed(31 + activation_bits)
    x = torch.randn(size, size, generator=generator).to(device=device, dtype=dtype)
    with torch.inference_mode():
        output = module(x)
        peak = _measure_peak(
            device,
            lambda: module(x),
            (
                x,
                module.quik_qweight,
                module.quik_scales,
                module.quik_kept_weight,
                module.quik_perm,
                module.quik_inv_perm,
                module.quik_rows_sum,
                module.bias,
            ),
        )
    limit = (4.8 if activation_bits == 16 else 5.4) if device == "cpu" else (75.0 if activation_bits == 16 else 105.0)
    assert peak < limit, f"{device} a{activation_bits} forward peak {peak:.2f} MiB"

    if activation_bits == 16:
        expected = _a16_oracle(x, codes, scales, kept_weight, perm, module.bias).to(dtype)
    else:
        expected = _a4_oracle(x, codes, scales, kept_weight, perm, module.bias).to(dtype)
    tolerance = 2e-2 if activation_bits == 16 else 4e-2
    torch.testing.assert_close(output, expected, rtol=tolerance, atol=tolerance)

    # Force multiple row chunks and confirm the same oracle tolerance.
    low = size - kept
    if activation_bits == 16:
        monkeypatch.setattr(module, "A16_ROW_CHUNK_VALUES", 2 * size * size, raising=False)
    else:
        monkeypatch.setattr(module, "A4_ROW_CHUNK_VALUES", 2 * size * low, raising=False)
    with torch.inference_mode():
        chunked = module(x)
    torch.testing.assert_close(chunked, expected, rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(chunked, output, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("device", DEVICES)
def test_rtn_quantize_scratch_bounded_and_parity(device, monkeypatch):
    size = 512 if device == "cpu" else (2048 if device == "cuda" else 512)
    bits, kept, dtype = 4, max(1, size // 16), torch.float16
    layer = torch.nn.Linear(size, size, bias=False, device=device, dtype=dtype)
    generator = torch.Generator().manual_seed(41)
    with torch.no_grad():
        layer.weight.copy_((torch.randn(size, size, generator=generator) * 0.2).to(device=device, dtype=dtype))
    qcfg = QuikConfig(bits=bits, kept_columns=kept, activation_bits=16, offload=OffloadConfig(enabled=False))

    def run():
        task = QUIK(layer, qcfg)
        return task.quantize()

    warm, _, _ = run()
    del warm
    peak = _measure_peak(device, run, (layer.weight,))
    limit = 9.0 if device == "cpu" else (145.0 if size == 2048 else 20.0)
    assert peak < limit, f"{device} QUIK RTN quantize peak {peak:.2f} MiB"

    result, _, loss = run()
    expected_weight = _expected_decoded(
        result.codes,
        result.scales,
        result.kept_weight,
        result.perm,
        result.in_features,
        result.out_features,
        dtype,
    )
    assert torch.equal(result.quantized_weight, expected_weight)
    expected_loss = (result.quantized_weight.to(torch.float64) - layer.weight.to(torch.float64)).pow(2).mean().item()
    assert math.isclose(loss, expected_loss, rel_tol=1e-12, abs_tol=1e-15)

    # A tiny chunk budget must reproduce the same payload bitwise.
    monkeypatch.setattr(quik_codec, "_CHUNK_VALUES", 1 << 15, raising=False)
    monkeypatch.setattr("gptqmodel.quantization.quik._QUANT_CHUNK_VALUES", 1 << 15, raising=False)
    chunked, _, chunked_loss = run()
    for field in ("codes", "scales", "kept_weight", "perm", "inv_perm", "rows_sum", "quantized_weight"):
        assert torch.equal(getattr(chunked, field), getattr(result, field))
    assert math.isclose(chunked_loss, loss, rel_tol=1e-12, abs_tol=1e-15)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA for calibrated quantize size")
def test_calibrated_quantize_scratch_bounded_and_parity(monkeypatch):
    device = "cuda"
    size, kept, bits, dtype = 2048, 128, 4, torch.float16
    layer = torch.nn.Linear(size, size, bias=True, device=device, dtype=dtype)
    generator = torch.Generator().manual_seed(53)
    with torch.no_grad():
        layer.weight.copy_((torch.randn(size, size, generator=generator) * 0.2).to(device=device, dtype=dtype))
        layer.bias.copy_((torch.randn(size, generator=generator) * 0.1).to(device=device, dtype=dtype))
    qcfg = QuikConfig(bits=bits, kept_columns=kept, activation_bits=16, offload=OffloadConfig(enabled=False))
    calibration = torch.randn(8, size, generator=generator).to(device=device, dtype=dtype)

    def run():
        task = QUIK(layer, qcfg)
        task.add_batch(calibration, None)
        return task.quantize()

    warm, _, _ = run()
    del warm
    peak = _measure_peak(device, run, (layer.weight, calibration))
    assert peak < 195.0, f"CUDA QUIK quantize peak {peak:.2f} MiB"

    result, _, loss = run()
    monkeypatch.setattr(quik_codec, "_CHUNK_VALUES", 1 << 15, raising=False)
    monkeypatch.setattr("gptqmodel.quantization.quik._QUANT_CHUNK_VALUES", 1 << 15, raising=False)
    chunked, _, chunked_loss = run()
    for field in ("codes", "scales", "kept_weight", "perm", "inv_perm", "rows_sum", "quantized_weight"):
        assert torch.equal(getattr(chunked, field), getattr(result, field))
    assert math.isclose(chunked_loss, loss, rel_tol=1e-12, abs_tol=1e-15)
