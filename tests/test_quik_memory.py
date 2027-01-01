# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bounded QUIK codec, forward and quantization scratch regressions."""

from __future__ import annotations

import math
import threading
import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel import OffloadConfig
from gptqmodel.adapter.adapter import Lora
from gptqmodel.looper.eora_processor import EoraProcessor
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.quik_processor import QuikProcessor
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


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("device", DEVICES)
def test_unpack_codes_full_layer_scratch_bounded_and_parity(device, bits, monkeypatch):
    monkeypatch.setattr(quik_codec, "_CHUNK_VALUES", 1 << 15, raising=False)
    size = 512 if device == "cpu" else 1024
    columns = size - 1
    half = 1 << (bits - 1)
    generator = torch.Generator().manual_seed(61 + bits)
    codes = torch.randint(
        -half, half, (size, columns), generator=generator, dtype=torch.int8
    ).to(device)
    boundary = torch.tensor(
        [-half, half - 1, 0, -1, 1, -2, 2, 0], dtype=torch.int8, device=device
    )
    codes[:4, : boundary.numel()] = boundary
    packed = pack_codes(codes, bits)

    actual = unpack_codes(packed, size, columns, bits)
    assert torch.equal(actual, codes)
    peak = _measure_peak(
        device,
        lambda: unpack_codes(packed, size, columns, bits),
        (packed,),
    )
    limit = 1.0 if device == "cpu" else 3.0
    assert peak < limit, f"{device} unpack peak {peak:.2f} MiB"

    # Nonzero unused padding bits are still rejected by the full-layer path.
    tail_bit = (columns * bits) % 32
    if tail_bit:
        bad = packed.clone()
        bad[0, -1] = bad[0, -1].to(torch.int64) | (1 << tail_bit)
        bad = bad.to(torch.int32)
        with pytest.raises(ValueError, match="padding"):
            unpack_codes(bad, size, columns, bits)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("device", DEVICES)
def test_quantize_codes_scratch_bounded_and_boundary_parity(device, bits):
    size = 1024 if device == "cpu" else 2048
    half = 1 << (bits - 1)
    generator = torch.Generator().manual_seed(67 + bits)
    weights = (torch.randn(size, size, generator=generator) * 0.2).to(
        device=device, dtype=torch.float32
    )
    scales = (torch.rand(size, generator=generator) * 0.05 + 0.02).to(
        device=device, dtype=torch.float32
    )
    # Exact half steps, signed zero, clamp endpoints and an overflowing value.
    scales[:4] = 1.0
    boundary = torch.tensor(
        [0.5, 1.5, -0.5, -1.5, float(half - 1), float(-half), float(half), -0.0],
        dtype=torch.float32,
        device=device,
    )
    weights[:4, : boundary.numel()] = boundary

    expected = (
        torch.round(weights.to(torch.float64) / scales.to(torch.float64).unsqueeze(1))
        .clamp(-half, half - 1)
        .to(torch.int8)
    )
    weights_before = weights.clone()
    actual = quantize_codes(weights, scales, bits)
    assert torch.equal(actual, expected)
    # The in-place rounding scratch must not alias a float64 input plane.
    assert torch.equal(weights, weights_before)
    peak = _measure_peak(
        device,
        lambda: quantize_codes(weights, scales, bits),
        (weights, scales),
    )
    limit = 16.0 if device == "cpu" else 60.0
    assert peak < limit, f"{device} quantize_codes peak {peak:.2f} MiB"

    float64_weights = weights[:4].to(torch.float64).clone()
    float64_before = float64_weights.clone()
    _ = quantize_codes(float64_weights, scales[:4].to(torch.float64), bits)
    assert torch.equal(float64_weights, float64_before)


@pytest.mark.parametrize("device", DEVICES)
def test_dequantize_weight_direct_dtype_scratch_and_parity(device):
    size = 512 if device == "cpu" else 2048
    kept = max(1, size // 16)
    module, payload = _make_module(size, kept, 4, 16, torch.float16, device, seed=71)
    codes, scales, kept_weight, perm = payload
    expected = _expected_decoded(codes, scales, kept_weight, perm, size, size, torch.float32)
    buffers = (
        module.quik_qweight,
        module.quik_scales,
        module.quik_kept_weight,
        module.quik_perm,
        module.quik_inv_perm,
        module.quik_rows_sum,
    )
    actual = module.dequantize_weight(torch.float32)
    assert torch.equal(actual, expected)
    peak = _measure_peak(
        device,
        lambda: module.dequantize_weight(torch.float32),
        buffers,
    )
    limit = 4.0 if device == "cpu" else 65.0
    assert peak < limit, f"{device} dequantize_weight peak {peak:.2f} MiB"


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
    limit = 9.0 if device == "cpu" else (95.0 if size == 2048 else 20.0)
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


@pytest.mark.parametrize("device", DEVICES)
def test_quantized_weight_reuses_source_plane_and_preserves_loss(device):
    size, kept = 64, 8
    generator = torch.Generator().manual_seed(47)
    codes = torch.randint(-8, 8, (size, size - kept), generator=generator, dtype=torch.int8).to(device)
    scales = (torch.rand(size, generator=generator) * 0.05 + 0.01).to(device=device, dtype=torch.float16)
    kept_weight = (torch.randn(size, kept, generator=generator) * 0.2).to(
        device=device, dtype=torch.float16
    )
    perm = torch.randperm(size, generator=generator).to(device=device, dtype=torch.int32)
    weight = (torch.randn(size, size, generator=generator) * 0.2).to(
        device=device, dtype=torch.float16
    )
    original = weight.clone()

    quantized, loss = QUIK._quantized_weight_and_loss(
        codes, scales, kept_weight, perm, weight, torch.float16
    )
    assert quantized is weight
    assert quantized.untyped_storage().data_ptr() == weight.untyped_storage().data_ptr()
    expected = _expected_decoded(codes, scales, kept_weight, perm, size, size, torch.float16)
    assert torch.equal(quantized, expected)
    expected_loss = (expected.to(torch.float64) - original.to(torch.float64)).pow(2).mean().item()
    assert math.isclose(loss, expected_loss, rel_tol=1e-12, abs_tol=1e-15)

    # Overflowing decoded values are rejected before the source plane is
    # overwritten, preserving the previous failure behavior.
    overflow_weight = original.clone()
    overflow_scales = torch.full((size,), 2e4, dtype=torch.float16, device=device)
    with pytest.raises(ValueError, match="overflow"):
        QUIK._quantized_weight_and_loss(
            codes, overflow_scales, kept_weight, perm, overflow_weight, torch.float16
        )
    assert torch.equal(overflow_weight, original)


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
    assert peak < 125.0, f"CUDA QUIK quantize peak {peak:.2f} MiB"

    result, _, loss = run()
    monkeypatch.setattr(quik_codec, "_CHUNK_VALUES", 1 << 15, raising=False)
    monkeypatch.setattr("gptqmodel.quantization.quik._QUANT_CHUNK_VALUES", 1 << 15, raising=False)
    chunked, _, chunked_loss = run()
    for field in ("codes", "scales", "kept_weight", "perm", "inv_perm", "rows_sum", "quantized_weight"):
        assert torch.equal(getattr(chunked, field), getattr(result, field))
    assert math.isclose(chunked_loss, loss, rel_tol=1e-12, abs_tol=1e-15)


class _FakeQuikTask:
    def __init__(self, result, nsamples=4):
        self.result = result
        self.nsamples = nsamples
        self.freed = False

    def quantize(self):
        return self.result, 0.0125, 0.03125

    def free(self):
        self.freed = True


def _make_quik_processor(calculate_w_wq_diff):
    processor = QuikProcessor.__new__(QuikProcessor)
    processor.calculate_w_wq_diff = calculate_w_wq_diff
    processor.lock = threading.RLock()
    processor.tasks = {}
    processor.draw_progress = lambda *args, **kwargs: None
    processor.record_stat_row = lambda *args, **kwargs: None
    return processor


def _processor_result(size, kept, device, dtype, seed, quantized_weight):
    generator = torch.Generator().manual_seed(seed)
    low_columns = size - kept
    codes = torch.randint(
        -8, 8, (size, low_columns), generator=generator, dtype=torch.int8
    ).to(device)
    scales = (torch.rand(size, generator=generator) * 0.05 + 0.01).to(device=device, dtype=dtype)
    kept_weight = (torch.randn(size, kept, generator=generator) * 0.2).to(device=device, dtype=dtype)
    perm = torch.randperm(size, generator=generator).to(device=device, dtype=torch.int32)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm.long()] = torch.arange(size, dtype=torch.int32, device=device)
    rows_sum = codes.sum(dim=1, dtype=torch.int64).float() * scales.float()
    return QUIKQuantResult(
        codes=codes,
        scales=scales,
        kept_weight=kept_weight,
        perm=perm,
        inv_perm=inv_perm,
        rows_sum=rows_sum,
        quantized_weight=quantized_weight,
        in_features=size,
        out_features=size,
        bits=4,
        kept_columns=kept,
        activation_bits=16,
        stats={"damp": 0.01},
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_processor_diff_and_replay_scratch_bounded(device, dtype):
    size = 512 if device == "cpu" else 1024
    kept = max(1, size // 16)
    generator = torch.Generator().manual_seed(61)
    linear = torch.nn.Linear(size, size, bias=False, device=device, dtype=dtype)
    with torch.no_grad():
        linear.weight.copy_(
            (torch.randn(size, size, generator=generator) * 0.2).to(device=device, dtype=dtype)
        )
    source = linear.weight.detach().clone()
    replay = (torch.randn(size, size, generator=generator) * 0.2).to(device=device, dtype=dtype)
    payload = _processor_result(size, kept, device, dtype, 67, replay)
    named = NamedModule(linear, "proj", "model.layers.0.proj", layer_index=0)
    processor = _make_quik_processor(True)
    ignored = (
        source,
        replay,
        payload.codes,
        payload.scales,
        payload.kept_weight,
        payload.perm,
        payload.inv_perm,
        payload.rows_sum,
    )

    def run():
        named.state.clear()
        linear.weight.data = source
        result = QUIKQuantResult(
            codes=payload.codes,
            scales=payload.scales,
            kept_weight=payload.kept_weight,
            perm=payload.perm,
            inv_perm=payload.inv_perm,
            rows_sum=payload.rows_sum,
            quantized_weight=replay,
            in_features=size,
            out_features=size,
            bits=4,
            kept_columns=kept,
            activation_bits=16,
            stats={"damp": 0.01},
        )
        processor.tasks["proj"] = _FakeQuikTask(result)
        processor.process(named)
        return result

    peak = _measure_peak(device, run, ignored)
    limit = 2.0 if device == "cpu" else 7.0
    assert peak < limit, f"{device} QUIK processor peak {peak:.2f} MiB"

    result = run()
    assert result.quantized_weight is None
    assert result.codes.device.type == "cpu"
    assert processor.tasks["proj"].freed
    expected_diff = source.to(torch.float32) - replay.to(torch.float32)
    assert torch.equal(named.state["w_wq_diff"], expected_diff)
    assert torch.equal(linear.weight.data, replay)
    # EoRA reuses the live replay weight rather than a second host copy.
    assert named.state["wq"].device == linear.weight.data.device
    assert named.state["wq"].untyped_storage().data_ptr() == linear.weight.data.untyped_storage().data_ptr()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_processor_w_wq_diff_bitwise_and_boundaries(device, dtype):
    generator = torch.Generator().manual_seed(71)
    cases = [
        ((0, 17), (0, 17)),
        ((19, 0), (19, 0)),
        ((257, 129), (257, 129)),
    ]
    for shape_a, shape_b in cases:
        source = (torch.randn(*shape_a, generator=generator) * 0.5).to(device=device, dtype=dtype)
        target = (torch.randn(*shape_b, generator=generator) * 0.5).to(device=device, dtype=dtype)
        expected = source.to(torch.float32) - target.to(torch.float32)
        actual = QuikProcessor._w_minus_wq_fp32(source, target)
        assert actual.dtype == torch.float32
        assert actual.shape == source.shape
        assert torch.equal(actual, expected)

    # Non-contiguous replay (the Conv1D transpose view) must match bitwise.
    source = (torch.randn(64, 48, generator=generator) * 0.5).to(device=device, dtype=dtype)
    target = (torch.randn(48, 64, generator=generator) * -0.5).to(device=device, dtype=torch.float32).t()
    expected = source.to(torch.float32) - target.to(torch.float32)
    actual = QuikProcessor._w_minus_wq_fp32(source, target)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("device", DEVICES)
def test_processor_without_eora_keeps_replay_only(device):
    size, kept, dtype = 256, 16, torch.float16
    generator = torch.Generator().manual_seed(73)
    linear = torch.nn.Linear(size, size, bias=False, device=device, dtype=dtype)
    source = (torch.randn(size, size, generator=generator) * -0.2).to(device=device, dtype=torch.float32).to(dtype)
    replay = (torch.randn(size, size, generator=generator) * -0.2).to(device=device, dtype=torch.float32).to(dtype)
    with torch.no_grad():
        linear.weight.copy_(source)
    payload = _processor_result(size, kept, device, dtype, 79, replay)
    named = NamedModule(linear, "proj", "model.layers.0.proj", layer_index=0)
    processor = _make_quik_processor(False)
    processor.tasks["proj"] = _FakeQuikTask(payload)
    processor.process(named)

    assert "w_wq_diff" not in named.state
    assert "wq" not in named.state
    assert named.state["quik_result"].quantized_weight is None
    assert torch.equal(named.state["quik_result"].codes, payload.codes)
    assert torch.equal(linear.weight.data, replay)


@pytest.mark.parametrize("device", DEVICES)
def test_processor_wq_handoff_through_eora(device):
    size, kept, dtype = 64, 8, torch.float16
    generator = torch.Generator().manual_seed(83)
    linear = torch.nn.Linear(size, size, bias=False, device=device, dtype=dtype)
    with torch.no_grad():
        linear.weight.copy_(
            (torch.randn(size, size, generator=generator) * 0.2).to(device=device, dtype=dtype)
        )
    replay = (torch.randn(size, size, generator=generator) * 0.2).to(device=device, dtype=dtype)
    payload = _processor_result(size, kept, device, dtype, 89, replay)
    named = NamedModule(linear, "proj", "model.layers.0.proj", layer_index=0)
    processor = _make_quik_processor(True)
    processor.tasks["proj"] = _FakeQuikTask(payload)
    processor.process(named)

    eora = EoraProcessor.__new__(EoraProcessor)
    eora.draw_progress = lambda *args, **kwargs: None
    eora.record_stat_row = lambda *args, **kwargs: None
    eora._finalize_eigen_scaling_matrix = lambda name: torch.eye(
        size, dtype=torch.float64, device=device
    )
    lora_a = torch.ones((1, size), dtype=torch.float32, device=device)
    lora_b = torch.ones((size, 1), dtype=torch.float32, device=device)
    eora.eora_compute_lora = lambda **kwargs: (lora_a.clone(), lora_b.clone())
    named.adapter_cfg = Lora(rank=1)
    eora.process(named)

    expected_weight = (replay.to(torch.float32) + 1.0).to(dtype)
    assert torch.equal(linear.weight.data, expected_weight)
    assert named.state["wq"].device.type == "cpu"
    assert torch.equal(named.state["wq"], replay.cpu())
    assert isinstance(named.state["adapter"], Lora)
