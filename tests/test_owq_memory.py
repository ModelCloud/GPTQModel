# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=0

"""Bounded OWQ codec, forward and quantization scratch regressions.

The previous unpack path materialized several full INT64 planes, and the
quantizer widened whole weights to FP64 before tiling.  These tests pin the
bounded peaks together with exact decode and quantized-weight parity.
"""

from __future__ import annotations

import math
import threading
import weakref
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel import OffloadConfig
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.owq_processor import OWQProcessor
from gptqmodel.nn_modules.qlinear.owq import OWQLinear
from gptqmodel.quantization.config import OWQConfig
from gptqmodel.quantization.owq import OWQ, OWQQuantResult, fit_owq_row_grid
from gptqmodel.quantization.owq_codec import (
    decode_owq_weight,
    pack_codes,
    pack_zeros,
    unpack_codes,
)
from gptqmodel.utils.load_policy import PlacementConfig


MIB = 1 << 20
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes produced by Torch ops during one call."""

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
        self.peak = max(self.peak, sum(size for _, size in self._refs.values()))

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


def _make_codec_case(rows, cols, bits, dtype, device, seed=41):
    generator = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 1 << bits, (rows, cols), generator=generator, dtype=torch.int64).to(
        device=device, dtype=torch.uint8
    )
    scales = (torch.rand(rows, generator=generator) * 0.25 + 0.01).to(device=device, dtype=dtype)
    zeros = torch.randint(0, 1 << bits, (rows,), generator=generator).to(device)
    weak_indices = torch.tensor([0, cols // 3], dtype=torch.int32, device=device)
    codes[:, weak_indices.long()] = zeros.to(torch.uint8).unsqueeze(1)
    weak_weight = torch.randn((rows, weak_indices.numel()), generator=generator).to(device=device, dtype=dtype)
    return codes, scales, zeros, weak_indices, weak_weight


def _expected_decoded(codes, scales, zeros, weak_indices, weak_weight, dtype):
    expected = (codes.to(torch.float64) - zeros.to(torch.float64).unsqueeze(1)) * scales.to(torch.float64).unsqueeze(1)
    expected[:, weak_indices.long()] = weak_weight.to(torch.float64)
    return expected.to(dtype)


@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("device", DEVICES)
def test_codec_odd_tail_parity(device, bits):
    rows, cols = 7, 35
    codes, scales, zeros, weak_indices, weak_weight = _make_codec_case(
        rows, cols, bits, torch.float16, device, seed=17 + bits
    )
    qweight = pack_codes(codes, bits)
    packed_zeros = pack_zeros(zeros, bits)
    assert torch.equal(unpack_codes(qweight, rows, cols, bits), codes)
    for dtype in (torch.float16, torch.float32, torch.float64):
        actual = decode_owq_weight(
            qweight,
            scales,
            packed_zeros,
            weak_indices,
            weak_weight,
            in_features=cols,
            out_features=rows,
            bits=bits,
            dtype=dtype,
        )
        expected = _expected_decoded(codes, scales, zeros, weak_indices, weak_weight, dtype)
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("device", DEVICES)
def test_unpack_and_decode_scratch_bounded(device):
    size = 512 if device == "cpu" else 2048
    bits = 3
    dtype = torch.float16
    codes, scales, zeros, weak_indices, weak_weight = _make_codec_case(size, size, bits, dtype, device)
    qweight = pack_codes(codes, bits)
    packed_zeros = pack_zeros(zeros, bits)

    assert torch.equal(unpack_codes(qweight, size, size, bits), codes)
    for out_dtype in (torch.float16, torch.float32):
        actual = decode_owq_weight(
            qweight,
            scales,
            packed_zeros,
            weak_indices,
            weak_weight,
            in_features=size,
            out_features=size,
            bits=bits,
            dtype=out_dtype,
        )
        expected = _expected_decoded(codes, scales, zeros, weak_indices, weak_weight, out_dtype)
        assert torch.equal(actual, expected)
        del actual, expected

    inputs = (qweight, scales, packed_zeros, weak_indices, weak_weight)
    unpack_peak = _measure_peak(device, lambda: unpack_codes(qweight, size, size, bits), inputs)
    decode16_peak = _measure_peak(
        device,
        lambda: decode_owq_weight(
            qweight,
            scales,
            packed_zeros,
            weak_indices,
            weak_weight,
            in_features=size,
            out_features=size,
            bits=bits,
            dtype=torch.float16,
        ),
        inputs,
    )
    decode32_peak = _measure_peak(
        device,
        lambda: decode_owq_weight(
            qweight,
            scales,
            packed_zeros,
            weak_indices,
            weak_weight,
            in_features=size,
            out_features=size,
            bits=bits,
            dtype=torch.float32,
        ),
        inputs,
    )
    if device == "cpu":
        assert unpack_peak < 6.0, f"CPU unpack peak {unpack_peak:.2f} MiB"
        assert decode16_peak < 6.0, f"CPU decode FP16 peak {decode16_peak:.2f} MiB"
        assert decode32_peak < 7.5, f"CPU decode FP32 peak {decode32_peak:.2f} MiB"
    else:
        assert unpack_peak < 48.0, f"CUDA unpack peak {unpack_peak:.2f} MiB"
        assert decode16_peak < 64.0, f"CUDA decode FP16 peak {decode16_peak:.2f} MiB"
        assert decode32_peak < 80.0, f"CUDA decode FP32 peak {decode32_peak:.2f} MiB"


@pytest.mark.parametrize("device", DEVICES)
def test_owq_forward_scratch_bounded_and_oracle(device):
    size = 512 if device == "cpu" else 2048
    bits = 3
    dtype = torch.float16
    codes, scales, zeros, weak_indices, weak_weight = _make_codec_case(size, size, bits, dtype, device, seed=73)
    result = OWQQuantResult(
        codes=codes,
        scales=scales,
        zeros=zeros,
        weak_indices=weak_indices,
        weak_weight=weak_weight,
        quantized_weight=None,
        in_features=size,
        out_features=size,
        bits=bits,
        weak_columns=weak_indices.numel(),
    )
    module = OWQLinear(
        bits=bits,
        in_features=size,
        out_features=size,
        bias=False,
        weak_columns=weak_indices.numel(),
        dtype=dtype,
        register_buffers=False,
    )
    module.pack(owq_result=result)
    module.to(device)

    generator = torch.Generator().manual_seed(99)
    x = torch.randn((2, size), generator=generator).to(device=device, dtype=dtype)
    expected_weight = _expected_decoded(codes, scales, zeros, weak_indices, weak_weight, torch.float64)
    expected = torch.nn.functional.linear(x.to(torch.float64), expected_weight, None).to(dtype)
    with torch.inference_mode():
        output = module(x)
        torch.testing.assert_close(output, expected, rtol=2e-2, atol=2e-2)
        peak = _measure_peak(
            device,
            lambda: module(x),
            (
                x,
                module.owq_qweight,
                module.owq_scales,
                module.owq_zeros,
                module.owq_weak_indices,
                module.owq_weak_weight,
            ),
        )
    limit = 7.5 if device == "cpu" else 32.0
    assert peak < limit, f"{device} OWQ forward peak {peak:.2f} MiB"


@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("device", DEVICES)
def test_grid_fit_scratch_bounded_and_grid_contract(device, bits):
    size = 512 if device == "cpu" else 2048
    dtype = torch.float16
    generator = torch.Generator().manual_seed(202 + bits)
    weights = torch.randn((size, size), generator=generator).to(device=device, dtype=dtype)
    scales, zeros, codes, decoded = fit_owq_row_grid(weights, bits, 4, dtype)
    assert scales.dtype == dtype and scales.shape == (size,)
    assert bool((scales > 0).all()) and bool(torch.isfinite(scales).all())
    assert zeros.dtype == torch.int64 and zeros.shape == (size,)
    assert codes.dtype == torch.uint8 and codes.shape == (size, size)
    expected = (codes.to(torch.float64) - zeros.to(torch.float64).unsqueeze(1)) * scales.to(torch.float64).unsqueeze(1)
    assert torch.equal(decoded, expected)
    peak = _measure_peak(
        device,
        lambda: fit_owq_row_grid(weights, bits, 4, dtype),
        (weights,),
    )
    limit = 10.0 if device == "cpu" else 90.0
    assert peak < limit, f"{device} OWQ fit peak {peak:.2f} MiB (bits={bits})"


@pytest.mark.parametrize("device", DEVICES)
def test_quantize_scratch_bounded_and_output_parity(device):
    size = 256 if device == "cpu" else 1024
    dtype = torch.float16
    generator = torch.Generator().manual_seed(303)
    layer = torch.nn.Linear(size, size, bias=False).to(device=device, dtype=dtype)
    with torch.no_grad():
        layer.weight.copy_(torch.randn((size, size), generator=generator).to(device=device, dtype=dtype))
    calibration = torch.randn((4, size), generator=generator).to(device=device, dtype=dtype)
    qcfg = OWQConfig(
        bits=3,
        weak_columns=4,
        selection_steps=2,
        search_steps=4,
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device=device),
    )

    def run():
        task = OWQ(layer, qcfg)
        task.add_batch(calibration.reshape(1, 4, size), None)
        return task.quantize()

    warm, _, _ = run()
    del warm
    peak = _measure_peak(device, run, (layer.weight, calibration))
    limit = 5.0 if device == "cpu" else 50.0
    assert peak < limit, f"{device} OWQ quantize peak {peak:.2f} MiB"

    result, _, loss = run()
    expected_weight = (
        (result.codes.to(torch.float64) - result.zeros.to(torch.float64).unsqueeze(1))
        * result.scales.to(torch.float64).unsqueeze(1)
    ).to(dtype)
    expected_weight[:, result.weak_indices.long()] = result.weak_weight
    assert torch.equal(result.quantized_weight, expected_weight)
    expected_loss = (result.quantized_weight.to(torch.float64) - layer.weight.to(torch.float64)).pow(2).mean().item()
    assert math.isclose(loss, expected_loss, rel_tol=1e-12, abs_tol=1e-15)
    weak_codes = result.codes[:, result.weak_indices.long()]
    expected_zeros = result.zeros.to(torch.uint8).unsqueeze(1).expand_as(weak_codes)
    assert torch.equal(weak_codes, expected_zeros)


@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_codec_odd_tail_parity_all_dtypes(bits, dtype):
    rows, cols = 7, 35
    codes, scales, zeros, weak_idx, weak_weight = _make_codec_case(
        rows, cols, bits, torch.float16, "cpu", seed=17 + bits
    )
    qweight = pack_codes(codes, bits)
    packed_zeros = pack_zeros(zeros, bits)
    assert torch.equal(unpack_codes(qweight, rows, cols, bits), codes)
    actual = decode_owq_weight(
        qweight,
        scales.to(dtype=dtype),
        packed_zeros,
        weak_idx,
        weak_weight.to(dtype=dtype),
        in_features=cols,
        out_features=rows,
        bits=bits,
        dtype=dtype,
    )
    expected = _expected_decoded(
        codes,
        scales.to(dtype=dtype),
        zeros,
        weak_idx,
        weak_weight.to(dtype=dtype),
        dtype,
    )
    assert torch.equal(actual, expected)


def _owq_processor_fixture(device, dtype, rows=2048, cols=2048):
    torch.manual_seed(17)
    linear = nn.Linear(cols, rows, bias=False, dtype=dtype, device=device)
    weight = torch.randn(rows, cols, dtype=dtype, device=device)
    linear.weight.data.copy_(weight)
    replay = torch.randn(rows, cols, dtype=dtype, device=device)
    named = NamedModule(
        linear, "proj", "model.layers.0.self_attn.q_proj", layer_index=0
    )
    result = SimpleNamespace(
        codes=torch.zeros((rows, cols // 8), dtype=torch.uint8, device=device),
        scales=torch.ones((rows,), dtype=torch.float16, device=device),
        zeros=torch.zeros((rows,), dtype=torch.uint8, device=device),
        weak_indices=torch.zeros((2,), dtype=torch.int32, device=device),
        weak_weight=torch.zeros((rows, 2), dtype=dtype, device=device),
        quantized_weight=replay,
        stats={},
    )

    class _Task:
        nsamples = 1

        def quantize(self):
            return result, 0.0, 0.0

        def free(self):
            pass

    processor = object.__new__(OWQProcessor)
    processor.calculate_w_wq_diff = True
    processor.tasks = {"proj": _Task()}
    processor.lock = threading.RLock()
    processor.draw_progress = lambda *args, **kwargs: None
    processor.record_stat_row = lambda *args, **kwargs: None
    return processor, named, weight, replay


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_owq_processor_diff_matches_fp32_reference(device, dtype):
    processor, named, weight, replay = _owq_processor_fixture(
        device, dtype, rows=37, cols=29
    )
    expected = weight.to(dtype=torch.float32) - replay.to(dtype=torch.float32)
    expected_replay = replay.clone()
    OWQProcessor.process(processor, named)
    assert named.state["w_wq_diff"].dtype == torch.float32
    assert torch.equal(named.state["w_wq_diff"], expected)
    assert torch.equal(named.weight.data, expected_replay)
    assert named.state["wq"].device.type == "cpu"
    assert torch.equal(named.state["wq"], expected_replay.cpu())
    # The CPU replay snapshot stays independent of later parameter mutations.
    named.weight.data.fill_(0)
    assert torch.equal(named.state["wq"], expected_replay.cpu())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rows,cols", [(0, 7), (1, 1), (3, 5), (17, 129)])
def test_owq_processor_diff_boundary_shapes(device, rows, cols):
    processor, named, weight, replay = _owq_processor_fixture(
        device, torch.float16, rows=rows, cols=cols
    )
    OWQProcessor.process(processor, named)
    expected = weight.to(dtype=torch.float32) - replay.to(dtype=torch.float32)
    assert torch.equal(named.state["w_wq_diff"], expected)
    assert tuple(named.state["w_wq_diff"].shape) == (rows, cols)


@pytest.mark.parametrize("device", DEVICES)
def test_owq_processor_diff_and_replay_stay_bounded(device):
    processor, named, _, replay = _owq_processor_fixture(
        device, torch.float16, rows=2048, cols=2048
    )
    probe = _LiveBytesProbe([named.weight.data, replay])
    with probe:
        OWQProcessor.process(processor, named)
    # Base: two full FP32 casts beside the FP32 result (48 MiB) plus the CPU
    # replay copy.  The bounded path holds the result plane and one small chunk.
    assert probe.peak <= 32 * MIB, (
        f"OWQ processor held {probe.peak / MIB:.1f} MiB; expected bounded diff"
    )
