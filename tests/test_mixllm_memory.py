# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""MixLLM quantization and inference scratch bounds and parity."""

from __future__ import annotations

import weakref
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

import gptqmodel.quantization.mixllm as mixllm_module
import gptqmodel.quantization.mixllm_selection as mixllm_selection
from gptqmodel import OffloadConfig
from gptqmodel.looper.mixllm_processor import MixLLMProcessor
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.nn_modules.qlinear.mixllm import MixLLMLinear
from gptqmodel.quantization.config import CalibrationConfig, MixLLMConfig
from gptqmodel.quantization.mixllm import MixLLM, low_bit_delta
from gptqmodel.quantization.mixllm_codec import (
    decode_w4_codes,
    decode_w8_codes,
    pack_w4_codes,
    unpack_w4_codes,
)
from gptqmodel.quantization.mixllm_selection import (
    collect_mixllm_scores,
    salience_from_gradients,
    select_high_rows,
)


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
ROW_CHUNK_ELEMENTS = 3 << 20
SCORE_CHUNK_ELEMENTS = 1 << 20
ACTIVATION_CHUNK_VALUES = 16 << 20


def _iter_tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _iter_tensors(item)


class AllocationTracker(TorchDispatchMode):
    """Track fresh tensor storages allocated inside the mode."""

    def __init__(self, *, target_numel=None, target_dtype=None):
        super().__init__()
        self.target_numel = target_numel
        self.target_dtype = target_dtype
        self._live = {}
        self._full = {}
        self.total_full = 0
        self.max_live_full = 0
        self.max_numel = 0
        self.peak_bytes = 0

    def _clean(self):
        for ptr in [p for p, ref in self._live.items() if ref() is None]:
            del self._live[ptr]
        for ptr in [p for p, ref in self._full.items() if ref() is None]:
            del self._full[ptr]

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        self._clean()
        for tensor in _iter_tensors(output):
            if tensor.numel() == 0 or tensor._base is not None:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._live:
                continue
            self._live[ptr] = weakref.ref(storage)
            if self.target_dtype is not None and tensor.dtype == self.target_dtype:
                self.max_numel = max(self.max_numel, tensor.numel())
            if (
                self.target_numel is not None
                and tensor.dtype == self.target_dtype
                and tensor.numel() == self.target_numel
                and storage.nbytes() == tensor.numel() * tensor.element_size()
            ):
                self.total_full += 1
                self._full[ptr] = weakref.ref(storage)
        self.max_live_full = max(self.max_live_full, len(self._full))
        self.peak_bytes = max(
            self.peak_bytes,
            sum(self._live[p]() is not None and self._live[p]().nbytes() or 0 for p in self._live),
        )
        return output


def _w4_grid_reference(lo: torch.Tensor, hi: torch.Tensor):
    nonneg = lo >= 0
    nonpos = hi <= 0
    mixed = ~(nonneg | nonpos)
    span = (hi - lo).clamp_min(1e-5)
    scale_mixed = span / 15.0
    scale_nonneg = hi.clamp_min(1e-5) / 15.0
    scale_nonpos = (-lo).clamp_min(1e-5) / 15.0
    scale_f32 = torch.where(mixed, scale_mixed, torch.where(nonneg, scale_nonneg, scale_nonpos))
    scale = scale_f32.to(torch.float16)
    stored_scale = scale.to(torch.float64)
    zero = torch.where(
        mixed,
        (-(lo / stored_scale).round()).clamp(0.0, 15.0),
        torch.where(nonneg, torch.zeros_like(lo), torch.full_like(lo, 15.0)),
    )
    return scale, zero


def _low_bit_delta_reference(weight: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    rows, columns = weight.shape
    groups = columns // group_size
    grouped = weight.to(torch.float64).view(rows, groups, group_size)
    lo = grouped.amin(dim=-1)
    hi = grouped.amax(dim=-1)
    scale, zero = _w4_grid_reference(lo, hi)
    scale64 = scale.to(torch.float64).unsqueeze(-1)
    zero64 = zero.unsqueeze(-1)
    codes = ((grouped / scale64).round() + zero64).clamp(0.0, 15.0)
    decoded = (codes - zero64) * scale64
    return (decoded - grouped).view(rows, columns)


def _packed_module(
    device,
    *,
    in_features=512,
    out_features=128,
    dtype=torch.float16,
    bias=True,
):
    torch.manual_seed(11)
    module = MixLLMLinear(
        bits=4,
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        group_size=128,
        dtype=dtype,
    ).to(device)
    generator = torch.Generator(device=device)
    generator.manual_seed(7)
    high_rows = max(1, out_features // 10)
    low_rows = out_features - high_rows
    groups = in_features // 128
    module.mixllm_w4_codes = torch.randint(
        0,
        256,
        (low_rows, in_features // 2),
        dtype=torch.uint8,
        device=device,
        generator=generator,
    )
    module.mixllm_w4_scales = (torch.rand((low_rows, groups), device=device, generator=generator) * 0.5 + 0.5).half()
    module.mixllm_w4_zeros = torch.randint(
        0,
        16,
        (low_rows, groups),
        dtype=torch.uint8,
        device=device,
        generator=generator,
    )
    module.mixllm_w8_codes = torch.randint(
        -127,
        128,
        (high_rows, in_features),
        dtype=torch.int8,
        device=device,
        generator=generator,
    )
    module.mixllm_w8_scales = (torch.rand((high_rows, groups), device=device, generator=generator) * 0.5 + 0.5).half()
    perm = torch.randperm(out_features, device=device, generator=generator)
    module.mixllm_w4_indices = perm[:low_rows].to(torch.int32)
    module.mixllm_w8_indices = perm[low_rows:].to(torch.int32)
    if module.bias is not None:
        module.bias = torch.randn(out_features, dtype=torch.float16, device=device, generator=generator)
    module._packed_validated = True
    return module


@pytest.mark.parametrize("device", DEVICES)
def test_quantizer_does_not_allocate_full_fp64_planes(device):
    torch.manual_seed(0)
    linear = nn.Linear(2048, 2048, bias=False).to(device)
    cfg = MixLLMConfig(
        bits=4,
        high_bits=8,
        group_size=128,
        high_percent=0,
        use_clip=False,
        offload=OffloadConfig(enabled=False),
    )
    tracker = AllocationTracker(target_numel=2048 * 2048, target_dtype=torch.float64)
    with torch.inference_mode(), tracker:
        result, _, _ = MixLLM(module=linear, qcfg=cfg, high_rows=[]).quantize()
    assert result.w4_codes.shape == (2048, 2048)
    assert tracker.total_full == 0
    assert tracker.max_numel <= ROW_CHUNK_ELEMENTS


@pytest.mark.parametrize("device", DEVICES)
def test_low_bit_delta_bounds_and_matches_full_oracle(device):
    torch.manual_seed(3)
    weight = torch.randn(2048, 2048, device=device) * 0.5
    full_numel = weight.numel()
    tracker = AllocationTracker(target_numel=full_numel, target_dtype=torch.float64)
    with tracker:
        actual = low_bit_delta(weight)
    expected = _low_bit_delta_reference(weight.cpu()).to(device)
    assert torch.equal(actual, expected)
    # Only the returned full FP64 delta plane may match the full shape.
    assert tracker.total_full <= 1
    assert tracker.max_live_full <= 1


@pytest.mark.parametrize("device", DEVICES)
def test_quantizer_chunks_match_single_chunk_bitwise(device, monkeypatch):
    torch.manual_seed(4)
    linear = nn.Linear(512, 64, bias=False).to(device)
    with torch.no_grad():
        linear.weight.normal_(0, 0.3)
    cfg = MixLLMConfig(
        bits=4,
        high_bits=8,
        group_size=128,
        high_percent=10,
        use_clip=True,
        offload=OffloadConfig(enabled=False),
    )
    high_rows = [1, 7, 31]
    monkeypatch.setattr(mixllm_module, "_ROW_CHUNK_ELEMENTS", 1 << 30)
    full, _, _ = MixLLM(module=linear, qcfg=cfg, high_rows=high_rows).quantize()
    monkeypatch.setattr(mixllm_module, "_ROW_CHUNK_ELEMENTS", 2 * 512)
    chunked, _, _ = MixLLM(module=linear, qcfg=cfg, high_rows=high_rows).quantize()
    for name in (
        "w4_codes",
        "w4_scales",
        "w4_zeros",
        "w8_codes",
        "w8_scales",
        "low_indices",
        "high_indices",
        "quantized_weight",
    ):
        assert torch.equal(getattr(chunked, name), getattr(full, name)), name


@pytest.mark.parametrize("device", DEVICES)
def test_collector_bounds_full_weight_gradient_and_matches_single_chunk(device):
    class ToyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(16, 1024)
            self.proj = nn.Linear(1024, 2048, bias=False)
            self.head = nn.Linear(2048, 16)

        def get_input_embeddings(self):
            return self.emb

        def forward(self, input_ids, use_cache=False):
            del use_cache
            return SimpleNamespace(logits=self.head(self.proj(self.emb(input_ids))))

    torch.manual_seed(5)
    model = ToyLM().to(device)
    ids = torch.randint(0, 16, (1, 8), device=device)
    delta = torch.randn(2048, 1024, dtype=torch.float64)
    full_numel = delta.numel()
    tracker = AllocationTracker(target_numel=full_numel, target_dtype=torch.float64)
    with tracker:
        scores = collect_mixllm_scores(
            model,
            {"proj": model.proj},
            [{"input_ids": ids}],
            device=device,
            low_delta_fn=lambda weight: delta,
        )["proj"]
    assert scores.shape == (2048,)
    assert tracker.total_full == 0
    assert tracker.max_numel <= SCORE_CHUNK_ELEMENTS

    original = mixllm_selection._SCORE_CHUNK_ELEMENTS
    try:
        mixllm_selection._SCORE_CHUNK_ELEMENTS = 1 << 30
        expected = collect_mixllm_scores(
            model,
            {"proj": model.proj},
            [{"input_ids": ids}],
            device=device,
            low_delta_fn=lambda weight: delta,
        )["proj"]
    finally:
        mixllm_selection._SCORE_CHUNK_ELEMENTS = original
    assert torch.equal(scores, expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "low_delta_fn",
    [low_bit_delta, partial(low_bit_delta, bits=4, group_size=128)],
    ids=["direct", "partial"],
)
def test_collector_standard_delta_recomputed_in_bounded_row_chunks(device, low_delta_fn):
    class ToyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(16, 1024)
            self.proj = nn.Linear(1024, 2048, bias=False)
            self.head = nn.Linear(2048, 16)

        def get_input_embeddings(self):
            return self.emb

        def forward(self, input_ids, use_cache=False):
            del use_cache
            return SimpleNamespace(logits=self.head(self.proj(self.emb(input_ids))))

    torch.manual_seed(5)
    model = ToyLM().to(device)
    ids = torch.randint(0, 16, (1, 8), device=device)
    full_numel = model.proj.weight.numel()
    tracker = AllocationTracker(target_numel=full_numel, target_dtype=torch.float64)
    with tracker:
        scores = collect_mixllm_scores(
            model,
            {"proj": model.proj},
            [{"input_ids": ids}],
            device=device,
            low_delta_fn=low_delta_fn,
        )["proj"]
    assert scores.shape == (2048,)
    assert tracker.total_full == 0
    assert tracker.max_numel <= SCORE_CHUNK_ELEMENTS

    expected = collect_mixllm_scores(
        model,
        {"proj": model.proj},
        [{"input_ids": ids}],
        device=device,
        low_delta_fn=lambda weight: low_bit_delta(weight),
    )["proj"]
    assert torch.equal(scores, expected)


@pytest.mark.parametrize("device", DEVICES)
def test_collector_row_local_matches_full_for_projects_ties_chunks_and_repeats(device, monkeypatch):
    class ToyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(8, 128)
            self.proj_a = nn.Linear(128, 67, bias=False)
            self.proj_b = nn.Linear(128, 35, bias=False)
            self.head = nn.Linear(102, 8, bias=False)

        def get_input_embeddings(self):
            return self.emb

        def forward(self, input_ids, use_cache=False):
            del use_cache
            hidden = self.emb(input_ids)
            return SimpleNamespace(logits=self.head(torch.cat((self.proj_a(hidden), self.proj_b(hidden)), dim=-1)))

    torch.manual_seed(13)
    model = ToyLM().to(device)
    with torch.no_grad():
        model.proj_b.weight.zero_()
    ids = torch.randint(0, 8, (1, 7), device=device)
    projections = {"proj_a": model.proj_a, "proj_b": model.proj_b}

    def collect(delta_fn, chunk_elements):
        monkeypatch.setattr(mixllm_selection, "_SCORE_CHUNK_ELEMENTS", chunk_elements)
        return collect_mixllm_scores(
            model,
            projections,
            [{"input_ids": ids}],
            device=device,
            low_delta_fn=delta_fn,
        )

    row_small = collect(low_bit_delta, 1 << 10)
    row_small_repeat = collect(low_bit_delta, 1 << 10)
    row_single = collect(low_bit_delta, 1 << 30)
    full_single = collect(lambda weight: low_bit_delta(weight), 1 << 30)

    for other in (row_small_repeat, row_single, full_single):
        for name in projections:
            assert torch.equal(row_small[name], other[name]), name
    selected = select_high_rows(row_small, 77)
    assert selected == select_high_rows(full_single, 77)
    assert selected["proj_a"] == list(range(67))
    assert selected["proj_b"] == list(range(10))


@pytest.mark.parametrize("device", DEVICES)
def test_collector_full_callback_receives_whole_weight(device):
    class ToyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(8, 128)
            self.proj = nn.Linear(128, 64, bias=False)
            self.head = nn.Linear(64, 8, bias=False)

        def get_input_embeddings(self):
            return self.emb

        def forward(self, input_ids, use_cache=False):
            del use_cache
            return SimpleNamespace(logits=self.head(self.proj(self.emb(input_ids))))

    torch.manual_seed(17)
    model = ToyLM().to(device)
    ids = torch.randint(0, 8, (1, 5), device=device)
    calls = []

    def full_weight_delta(weight):
        calls.append(tuple(weight.shape))
        return low_bit_delta(weight) * (1.0 + weight.to(torch.float64).mean())

    scores = collect_mixllm_scores(
        model,
        {"proj": model.proj},
        [{"input_ids": ids}],
        device=device,
        low_delta_fn=full_weight_delta,
    )["proj"]
    assert calls == [(64, 128)]
    assert scores.shape == (64,)


@pytest.mark.parametrize("device", DEVICES)
def test_prefill_forward_bounds_full_size_fp32_planes(device):
    in_features, out_features, rows = 4096, 128, 5000
    module = _packed_module(device, in_features=in_features, out_features=out_features)
    x = torch.randn(rows, in_features, dtype=torch.float16, device=device)
    full_numel = rows * in_features
    tracker = AllocationTracker(target_numel=full_numel, target_dtype=torch.float32)
    with torch.inference_mode(), tracker:
        output = module(x)
    assert output.shape == (rows, out_features)
    assert output.dtype == torch.float16
    assert tracker.total_full == 0
    assert tracker.max_numel <= ACTIVATION_CHUNK_VALUES


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_prefill_forward_chunks_match_oracle(device, dtype, monkeypatch):
    in_features, out_features, rows = 512, 128, 256
    module = _packed_module(device, in_features=in_features, out_features=out_features, dtype=dtype)
    x = torch.randn(rows, in_features, dtype=dtype, device=device)
    with torch.inference_mode():
        single = module(x)
        monkeypatch.setattr(MixLLMLinear, "ACTIVATION_CHUNK_VALUES", 32768, raising=False)
        chunked = module(x)
    weight = module.dequantize_weight(torch.float64)
    bias = None if module.bias is None else module.bias.to(torch.float64)
    expected = x.reshape(rows, in_features).to(torch.float64) @ weight.t()
    if bias is not None:
        expected = expected + bias
    expected = expected.to(dtype)
    tolerance = {
        torch.float16: {"rtol": 2e-3, "atol": 2e-2},
        torch.bfloat16: {"rtol": 2e-2, "atol": 2e-1},
        torch.float32: {"rtol": 2e-3, "atol": 2e-3},
    }[dtype]
    torch.testing.assert_close(chunked, single, **tolerance)
    torch.testing.assert_close(chunked, expected, **tolerance)


def test_codec_fp32_decode_matches_fp64_cast():
    torch.manual_seed(6)
    codes = torch.randint(0, 16, (32, 512), dtype=torch.uint8)
    zeros = torch.randint(0, 16, (32, 4), dtype=torch.uint8)
    scales = (torch.rand(32, 4) * 0.5 + 0.5).half()
    fp32 = decode_w4_codes(codes, scales, zeros, dtype=torch.float32)
    fp64 = decode_w4_codes(codes, scales, zeros).to(torch.float32)
    assert torch.equal(fp32, fp64)

    codes8 = torch.randint(-127, 128, (32, 512), dtype=torch.int8)
    fp32 = decode_w8_codes(codes8, scales, dtype=torch.float32)
    fp64 = decode_w8_codes(codes8, scales).to(torch.float32)
    assert torch.equal(fp32, fp64)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_processor_diff_bounds_fp32_casts_and_reuses_replay(device, dtype):
    torch.manual_seed(19)
    qcfg = MixLLMConfig(
        bits=4,
        high_bits=8,
        group_size=128,
        high_percent=0,
        use_clip=False,
        offload=OffloadConfig(enabled=False),
    )
    processor = MixLLMProcessor(
        tokenizer=None,
        qcfg=qcfg,
        calibration=CalibrationConfig(),
        calculate_w_wq_diff=True,
    )
    linear = nn.Linear(4096, 800, bias=False).to(device=device, dtype=dtype)
    original = linear.weight.data.clone()
    named = NamedModule(linear, "proj", "model.proj", 0)
    processor.tasks["proj"] = MixLLM(module=named, qcfg=qcfg, high_rows=[])
    full_numel = 800 * 4096
    tracker = AllocationTracker(target_numel=full_numel, target_dtype=torch.float32)
    with torch.inference_mode(), tracker:
        processor.process(named)
    replay = named.weight.data
    expected = original.to(torch.float32) - replay.to(torch.float32)
    assert torch.equal(named.state["w_wq_diff"], expected)
    # FP16/BF16 widen in chunks; only the returned FP32 diff plane is full-size.
    assert tracker.total_full <= (1 if dtype is not torch.float32 else 3)
    assert (
        named.state["wq"].untyped_storage().data_ptr()
        == replay.untyped_storage().data_ptr()
    )


@pytest.mark.parametrize("device", DEVICES)
def test_processor_diff_handles_empty_rows(device):
    qcfg = MixLLMConfig(
        bits=4,
        high_bits=8,
        group_size=128,
        high_percent=0,
        use_clip=False,
        offload=OffloadConfig(enabled=False),
    )
    processor = MixLLMProcessor(
        tokenizer=None,
        qcfg=qcfg,
        calibration=CalibrationConfig(),
        calculate_w_wq_diff=True,
    )
    linear = nn.Linear(256, 1, bias=False).to(device=device)
    linear.weight = nn.Parameter(
        torch.empty((0, 256), dtype=linear.weight.dtype, device=device)
    )
    linear.out_features = 0
    named = NamedModule(linear, "empty", "model.empty", 0)
    processor.tasks["empty"] = MixLLM(module=named, qcfg=qcfg, high_rows=[])
    with torch.inference_mode():
        processor.process(named)
    assert named.state["w_wq_diff"].shape == (0, 256)
    assert named.state["wq"].shape == (0, 256)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_salience_from_gradients_matches_fp64_oracle(dtype):
    torch.manual_seed(21)
    gradients = {
        "small": torch.randint(-2, 3, (17, 128), dtype=torch.int8).to(dtype),
        "batched": torch.randint(-2, 3, (3, 41, 128), dtype=torch.int8).to(dtype),
        "empty": torch.empty((0, 128), dtype=dtype),
    }
    deltas = {
        "small": torch.randint(-2, 3, (17, 128), dtype=torch.int8).to(dtype),
        "batched": torch.randint(-2, 3, (3, 41, 128), dtype=torch.int8).to(dtype),
        "empty": torch.empty((0, 128), dtype=dtype),
    }
    scores = salience_from_gradients(gradients, deltas)
    for name in gradients:
        g = gradients[name]
        d = deltas[name]
        if g.ndim == 2:
            g = g.unsqueeze(0)
            d = d.unsqueeze(0)
        u = (g.to(torch.float64) * d.to(torch.float64)).sum(dim=-1)
        expected = ((u + 0.5 * u.square()).abs().mean(dim=0)).to(torch.float32)
        assert torch.equal(scores[name], expected), name


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_salience_from_gradients_does_not_allocate_full_fp64_planes(device, dtype):
    torch.manual_seed(22)
    gradients = torch.randn(3, 4096, 128, dtype=dtype, device=device)
    deltas = torch.randn(3, 4096, 128, dtype=dtype, device=device)
    tracker = AllocationTracker(
        target_numel=gradients.numel(), target_dtype=torch.float64
    )
    with tracker:
        scores = salience_from_gradients({"p": gradients}, {"p": deltas})["p"]
    assert scores.shape == (4096,)
    assert tracker.total_full == 0


@pytest.mark.parametrize("device", DEVICES)
def test_pack_w4_codes_bounds_int64_plane_and_matches_reference(device):
    torch.manual_seed(23)
    codes = torch.randint(0, 16, (2048, 2048), dtype=torch.uint8, device=device)
    tracker = AllocationTracker(
        target_numel=codes.numel(), target_dtype=torch.int64
    )
    with tracker:
        packed = pack_w4_codes(codes)
    values = codes.to(torch.int64)
    expected = (values[:, 0::2] | (values[:, 1::2] << 4)).to(torch.uint8)
    assert torch.equal(packed, expected)
    assert tracker.total_full == 0
    assert torch.equal(pack_w4_codes(codes.to(torch.int16)), packed)

    empty = torch.empty((0, 128), dtype=torch.uint8, device=device)
    assert pack_w4_codes(empty).shape == (0, 64)
    with pytest.raises(ValueError, match="even column"):
        pack_w4_codes(torch.zeros((1, 129), dtype=torch.uint8, device=device))


@pytest.mark.parametrize(
    ("codes", "match"),
    [
        (torch.zeros((4096, 2048), dtype=torch.uint8), "4-bit code out of range"),
        (torch.full((4096, 2048), -1, dtype=torch.int16), "4-bit code out of range"),
    ],
    ids=["uint8-high", "int16-negative"],
)
def test_pack_w4_codes_validates_every_chunk(codes, match):
    codes[-1, -1] = 16 if codes.dtype == torch.uint8 else -1
    with pytest.raises(ValueError, match=match):
        pack_w4_codes(codes)


@pytest.mark.parametrize("device", DEVICES)
def test_unpack_w4_codes_without_full_temp_plane(device):
    torch.manual_seed(24)
    packed = torch.randint(0, 256, (4096, 2048), dtype=torch.uint8, device=device)
    tracker = AllocationTracker(
        target_numel=packed.numel(), target_dtype=torch.uint8
    )
    with tracker:
        unpacked = unpack_w4_codes(packed, 4096, 4096)
    expected = torch.empty((4096, 4096), dtype=torch.uint8, device=device)
    expected[:, 0::2] = packed & 0x0F
    expected[:, 1::2] = (packed >> 4) & 0x0F
    assert torch.equal(unpacked, expected)
    assert tracker.total_full == 0
    assert unpack_w4_codes(
        torch.empty((0, 2048), dtype=torch.uint8, device=device), 0, 4096
    ).shape == (0, 4096)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("low", [True, False], ids=["w4", "w8"])
def test_codec_decode_reuses_fp_plane_without_extra_full_copy(device, low):
    torch.manual_seed(25)
    rows, columns = 64, 4096
    groups = columns // 128
    scales = (torch.rand((rows, groups), device=device) * 0.5 + 0.5).half()
    tracker = AllocationTracker(
        target_numel=rows * columns, target_dtype=torch.float32
    )
    with tracker:
        if low:
            codes = torch.randint(
                0, 16, (rows, columns), dtype=torch.uint8, device=device
            )
            zeros = torch.randint(
                0, 16, (rows, groups), dtype=torch.uint8, device=device
            )
            decoded = decode_w4_codes(codes, scales, zeros, dtype=torch.float32)
        else:
            codes = torch.randint(
                -127, 128, (rows, columns), dtype=torch.int8, device=device
            )
            decoded = decode_w8_codes(codes, scales, dtype=torch.float32)
    if low:
        expected = (
            (
                codes.to(torch.float64).view(rows, groups, 128)
                - zeros.to(torch.float64).unsqueeze(-1)
            )
            * scales.to(torch.float64).unsqueeze(-1)
        ).view(rows, columns).to(torch.float32)
    else:
        expected = (
            codes.to(torch.float64).view(rows, groups, 128)
            * scales.to(torch.float64).unsqueeze(-1)
        ).view(rows, columns).to(torch.float32)
    assert torch.equal(decoded, expected)
    assert tracker.total_full == 1

    empty_scales = torch.empty((0, groups), dtype=torch.float16, device=device)
    empty_codes = torch.empty(
        (0, columns), dtype=torch.uint8 if low else torch.int8, device=device
    )
    if low:
        empty = decode_w4_codes(
            empty_codes,
            empty_scales,
            torch.empty((0, groups), dtype=torch.uint8, device=device),
            dtype=torch.float32,
        )
    else:
        empty = decode_w8_codes(empty_codes, empty_scales, dtype=torch.float32)
    assert empty.shape == (0, columns)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("high", [False, True], ids=["w4", "w8"])
def test_linear_decode_rows_bounds_fp32_plane(device, high):
    module = _packed_module(device, in_features=512, out_features=64)
    count = (
        module.mixllm_w8_indices.numel()
        if high
        else module.mixllm_w4_indices.numel()
    )
    tracker = AllocationTracker(
        target_numel=count * 512, target_dtype=torch.float32
    )
    with tracker:
        decoded = module._decode_rows(0, count, high=high, dtype=torch.float32)
    if high:
        expected = (
            module.mixllm_w8_codes[:count].to(torch.float64).view(count, 4, 128)
            * module.mixllm_w8_scales[:count].to(torch.float64).unsqueeze(-1)
        ).view(count, 512).to(torch.float32)
    else:
        packed = module.mixllm_w4_codes[:count]
        codes = torch.empty((count, 512), dtype=torch.uint8, device=device)
        codes[:, 0::2] = packed & 0x0F
        codes[:, 1::2] = (packed >> 4) & 0x0F
        expected = (
            (
                codes.to(torch.float64).view(count, 4, 128)
                - module.mixllm_w4_zeros[:count].to(torch.float64).unsqueeze(-1)
            )
            * module.mixllm_w4_scales[:count].to(torch.float64).unsqueeze(-1)
        ).view(count, 512).to(torch.float32)
    assert torch.equal(decoded, expected)
    assert tracker.total_full == 1
