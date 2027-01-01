# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=4

"""Bound QQQ and SINQ quantization-time transient scratch.

QQQ used to hold a second full FP32 output plane beside its working copy,
SINQ's CUDA ``torch.std`` reduction reserved a workspace several times the
reduced tile, the NF4/NF3 fit materialized a full INT64 code plane beside the
FP32 values, and A-SINQ kept the replay and folded plane alive through the
candidate projection.  These tests pin the bounded peaks, the bitwise output
contract, and the boundary tie rows of the codebook search.
"""

from __future__ import annotations

import weakref

import pytest
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

import gptqmodel.quantization.sinq as sinq_module
from gptqmodel import OffloadConfig
from gptqmodel.quantization.config import QQQConfig, QuantizeConfig, SINQConfig
from gptqmodel.quantization.qqq import QQQ, Quantizer
from gptqmodel.quantization.quantizer import SCALE_STORAGE_FLOOR, FitLimits
from gptqmodel.quantization.sinq import (
    NF3_CODEBOOK,
    NF4_CODEBOOK,
    SINQ,
    _sinkhorn_scales,
    codebook_tensor,
)
from gptqmodel.quantization.sinq_awq import compute_sinq_awq_scale
from gptqmodel.utils.load_policy import PlacementConfig


MIB = 1024 * 1024
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA or ROCm GPU required"
)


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


def _bit_equal(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False
    if actual.numel() == 0:
        return True
    if actual.is_floating_point():
        width = actual.element_size()
        view = {2: torch.int16, 4: torch.int32, 8: torch.int64}[width]
        return torch.equal(
            actual.contiguous().reshape(-1).view(view),
            expected.contiguous().reshape(-1).view(view),
        )
    return torch.equal(actual, expected)


def _make_linear(rows: int, cols: int, dtype: torch.dtype, device: str) -> nn.Linear:
    layer = nn.Linear(cols, rows, bias=False, device=device, dtype=dtype)
    generator = torch.Generator().manual_seed(7001 + rows * 13 + cols)
    weight = torch.randn((rows, cols), generator=generator).to(device=device, dtype=dtype)
    with torch.no_grad():
        layer.weight.copy_(weight)
    return layer


def _measure_peak(device: str, run, ignore=()) -> float:
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        result = run()
        torch.cuda.synchronize()
        peak = (torch.cuda.max_memory_allocated() - baseline) / MIB
        del result
        return peak
    probe = _LiveBytesProbe(ignore)
    with probe:
        result = run()
    del result
    return probe.peak / MIB


def _qqq_measure(layer: nn.Linear, device: str, group_size: int = 32) -> float:
    cols = layer.in_features
    identity = torch.eye(cols, dtype=torch.float32, device=device)

    def prepare():
        task = QQQ(
            layer,
            QuantizeConfig(
                bits=4,
                group_size=group_size,
                sym=True,
                desc_act=False,
            ),
        )
        task.quantizer.configure(
            4, perchannel=True, sym=True, groupsize=group_size
        )
        hessian = identity.clone()
        task.H = hessian
        task._materialized_samples = cols
        task.nsamples = cols
        return task, hessian

    # Load the fused block-update extension before measuring the allocator peak.
    warm_task, _ = prepare()
    warm_task.quantize(blocksize=128)

    task, hessian = prepare()
    ignore = [
        layer.weight,
        identity,
        hessian,
        task.quantizer.maxq,
        task.quantizer.scale,
        task.quantizer.zero,
        task.quantizer.code_lo,
        task.quantizer.code_hi,
    ]
    return _measure_peak(
        device, lambda: task.quantize(blocksize=128), ignore=ignore
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_qqq_quantize_bounds_full_working_plane_scratch(device, dtype):
    size = 256 if device == "cpu" else 2048
    layer = _make_linear(size, size, dtype, device)
    peak = _qqq_measure(layer, device)
    # The old path held a separate FP32 result plane beside the working copy:
    # 1.21 MiB on CPU at 256x256 and 82.5 MiB on CUDA at 2048x2048.
    limit = 1.05 if device == "cpu" else 74.0
    assert peak < limit, f"{device} {dtype} QQQ peak {peak:.2f} MiB"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_qqq_fallback_matches_separate_buffer_reference(device, dtype):
    rows, cols, group_size = 16, 32, 16
    layer = _make_linear(rows, cols, dtype, device)
    qcfg = QQQConfig(
        bits=4,
        group_size=group_size,
        sym=True,
        desc_act=False,
        mock_quantization=True,
        placement=PlacementConfig(device=device),
        offload=OffloadConfig(enabled=False),
    )
    task = QQQ(layer, qcfg)
    task.quantizer.configure(
        4, perchannel=True, sym=True, groupsize=group_size
    )
    actual = task.quantize(blocksize=128)

    reference_quantizer = Quantizer(qcfg=qcfg)
    reference_quantizer.configure(
        4, perchannel=True, sym=True, groupsize=group_size
    )
    source = layer.weight.detach().to(dtype=torch.float32, copy=True)
    expected_q = torch.empty_like(source)
    scale_chunks = []
    zero_chunks = []
    limits = FitLimits.for_module(layer)
    for start in range(0, cols, group_size):
        stop = min(start + group_size, cols)
        block = source[:, start:stop]
        grid = reference_quantizer.fit_weight(block, limits)
        expected_q[:, start:stop] = reference_quantizer.quantize(block)
        scale_chunks.append(grid.scale)
        zero_chunks.append(grid.zero)
    expected_q = expected_q.to(dtype)
    expected_scale = torch.cat(scale_chunks, dim=1)
    expected_zero = torch.cat(zero_chunks, dim=1)
    expected_gidx = torch.arange(cols, dtype=torch.int32, device=device) // group_size

    for actual_tensor, expected_tensor in (
        (actual[0], expected_q),
        (actual[1], expected_scale),
        (actual[2], expected_zero),
        (actual[3], expected_gidx),
    ):
        assert _bit_equal(actual_tensor, expected_tensor)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "tiling,codebook",
    [("1d", "uniform"), ("2d", "nf4")],
)
def test_sinq_quantize_bounds_sinkhorn_and_fit_scratch(dtype, tiling, codebook):
    size, group_size = 2048, 128
    layer = _make_linear(size, size, dtype, "cuda")
    config = SINQConfig(
        bits=4,
        group_size=group_size,
        tiling_mode=tiling,
        codebook=codebook,
        kurtosis_threshold=None,
        sinkhorn_iters=2,
    )

    def run():
        task = SINQ(layer, config)
        return task.quantize()

    run()
    peak = _measure_peak("cuda", run)
    # The old CUDA std workspace pinned 64 MiB of extra scratch at this shape.
    assert peak < 160.0, f"{dtype} {tiling}/{codebook} SINQ peak {peak:.2f} MiB"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "codebook,bits", [("nf3", 3), ("nf4", 4)]
)
def test_sinq_codebook_fit_bounds_code_and_value_scratch(
    monkeypatch, device, codebook, bits
):
    # A small distance budget keeps the test about the code/value planes.
    monkeypatch.setattr(sinq_module, "_CODEBOOK_CHUNK_ELEMENTS", 1 << 15)
    layer = _make_linear(64, 64, torch.float32, device)
    config = SINQConfig(
        bits=bits,
        group_size=32,
        tiling_mode="1d",
        codebook=codebook,
        kurtosis_threshold=None,
    )
    task = SINQ(layer, config)
    normalized = torch.randn(
        (4, 512, 512),
        generator=torch.Generator().manual_seed(4021),
        dtype=torch.float32,
    ).to(device)
    row_scale = torch.linspace(
        0.5, 2.0, 4 * 512, dtype=torch.float32, device=device
    ).reshape(4, 512, 1)
    codes = torch.empty_like(normalized, dtype=torch.uint8)
    ignore = [normalized, row_scale, codes]

    def run():
        return task._fit_codebook_tiles(
            normalized,
            row_scale,
            codebook,
            codes_out=codes,
            validate=False,
        )

    peak = _measure_peak(device, run, ignore=ignore)
    # The old fit materialized a full INT64 code plane beside the FP32 values.
    assert peak < 12.0, f"{device} {codebook} codebook peak {peak:.2f} MiB"


@requires_cuda
def test_sinq_awq_search_bounds_candidate_scratch():
    size, tokens = 2048, 2048
    linear = _make_linear(size, size, torch.float16, "cuda")
    generator = torch.Generator().manual_seed(8801)
    activations = torch.randn(
        (tokens, size), generator=generator, dtype=torch.float16
    ).to("cuda")
    config = SINQConfig(
        bits=4,
        group_size=128,
        tiling_mode="1d",
        codebook="uniform",
        kurtosis_threshold=None,
    )

    def run():
        return compute_sinq_awq_scale(
            linear, activations, config, grid=20, search="full"
        )

    run()
    peak = _measure_peak("cuda", run)
    assert peak < 190.0, f"A-SINQ candidate peak {peak:.2f} MiB"


@requires_cuda
@pytest.mark.parametrize(
    "shape,budget",
    [
        # Chunks of 2 tiles plus a 1-tile tail; every slice keeps 128 lanes.
        ((9, 1024, 128), 2 * 1024 * 128),
        # Fewer than 128 output lanes per slice must stay on the direct path.
        ((8, 1024, 64), 1 << 16),
    ],
)
def test_sinkhorn_chunked_std_is_bitwise_equal(monkeypatch, shape, budget):
    generator = torch.Generator().manual_seed(991)
    blocks = torch.randn(shape, generator=generator, dtype=torch.float32).cuda()
    # Boundary tiles: zero, constant, and rows with a single non-zero lane.
    blocks[0].zero_()
    blocks[1].fill_(0.125)
    blocks[2].zero_()
    blocks[2, :, 0] = torch.linspace(-1.0, 1.0, shape[1])
    blocks[3, 0, :] = torch.linspace(0.0, 2.0, shape[2])

    monkeypatch.setattr(sinq_module, "_STD_CHUNK_ELEMENTS", budget, raising=False)
    actual = _sinkhorn_scales(blocks, 4)
    monkeypatch.setattr(sinq_module, "_STD_CHUNK_ELEMENTS", 1 << 30, raising=False)
    expected = _sinkhorn_scales(blocks, 4)

    for actual_tensor, expected_tensor in zip(actual, expected, strict=True):
        assert _bit_equal(actual_tensor, expected_tensor)


def _reference_codebook_fit(normalized, row_scale, codebook):
    levels = codebook_tensor(
        codebook, device=normalized.device, dtype=torch.float32
    )
    width = normalized.shape[2]
    absmax = normalized.abs().amax(dim=2, keepdim=True)
    safe_limit = torch.finfo(torch.float32).max / (4.0 * max(width, 1))
    unit = torch.where(absmax > safe_limit, absmax, torch.ones_like(absmax))
    scaled = normalized / unit
    mean = scaled.mean(dim=2, keepdim=True)
    centered = scaled - mean
    step_floor = torch.maximum(
        (absmax / unit) * torch.finfo(scaled.dtype).eps,
        SCALE_STORAGE_FLOOR / (unit * row_scale),
    )
    step = torch.maximum(centered.abs().amax(dim=2, keepdim=True), step_floor)
    zero = -mean / step
    coordinates = centered.div_(step).reshape(-1)
    distances = (coordinates[:, None] - levels).abs()
    codes = torch.argmin(distances, dim=-1).view_as(centered)
    stored_scale = step * unit * row_scale
    dequant = (levels[codes] - zero) * step * unit * row_scale
    return dequant, stored_scale, zero, codes


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "codebook,bits,levels", [("nf3", 3, 8), ("nf4", 4, 16)]
)
def test_sinq_codebook_chunking_matches_full_reference_bitwise(
    monkeypatch, device, codebook, bits, levels
):
    layer = _make_linear(32, 32, torch.float32, device)
    config = SINQConfig(
        bits=bits,
        group_size=16,
        tiling_mode="2d",
        codebook=codebook,
        kurtosis_threshold=0.1,
        gate_scope="module",
    )
    task = SINQ(layer, config)
    generator = torch.Generator().manual_seed(8802 + levels)
    normalized = torch.randn(
        (2, 16, 32), generator=generator, dtype=torch.float32
    ).to(device)
    # Exact midpoints between codebook levels force tie-order boundaries.
    first_positive = NF3_CODEBOOK[4] if codebook == "nf3" else NF4_CODEBOOK[8]
    midpoint = torch.tensor(first_positive, dtype=torch.float32)
    below = torch.nextafter(midpoint, torch.tensor(0.0))
    above = torch.nextafter(midpoint, torch.tensor(1.0))
    normalized[0, 0, :6] = torch.stack(
        (below, -below, midpoint, -midpoint, above, -above)
    ).to(device)
    normalized[0, 0, 6:8] = torch.tensor([1.0, -1.0], device=device)
    normalized[1, 0].zero_()
    row_scale = torch.linspace(
        0.5, 2.0, 2 * 16, dtype=torch.float32, device=device
    ).reshape(2, 16, 1)
    codes = torch.empty_like(normalized, dtype=torch.uint8)

    monkeypatch.setattr(sinq_module, "_CODEBOOK_CHUNK_ELEMENTS", 512)
    actual = task._fit_codebook_tiles(
        normalized, row_scale, codebook, codes_out=codes, validate=False
    )
    expected = _reference_codebook_fit(normalized, row_scale, codebook)

    for actual_tensor, expected_tensor in zip(actual, expected[:3], strict=True):
        assert _bit_equal(actual_tensor, expected_tensor)
    assert torch.equal(codes, expected[3].to(torch.uint8))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("codebook,bits", [("nf3", 3), ("nf4", 4)])
@pytest.mark.parametrize("dtype,cols", [(torch.float32, 1088), (torch.bfloat16, 4160)])
def test_sinq_replay_codes_bound_distance_scratch(device, codebook, bits, dtype, cols):
    from gptqmodel.nn_modules.qlinear.sinq import SinqLinear

    rows = 512
    module = SinqLinear(
        bits=bits, group_size=32, desc_act=False, sym=False, in_features=cols,
        out_features=rows, bias=False, register_buffers=False, dtype=torch.bfloat16,
        compile=False, codebook=codebook,
    )
    layer = _make_linear(rows, cols, dtype, device)
    scales = torch.ones(rows, cols // 32, device=device)
    zeros = torch.zeros_like(scales)
    groups = torch.arange(cols, device=device) // 32
    levels = codebook_tensor(codebook, device=device, dtype=torch.float32)
    # Include a tie at the boundary between zero and the first positive level.
    layer.weight.detach()[0, -1] = levels[len(levels) // 2 + 1] / 2
    expected = (layer.weight.detach().float().unsqueeze(-1) - levels).abs().argmin(-1)

    def run():
        source = module._codebook_source(layer, scales, zeros, groups)
        return module._codebook_codes(*source, 0, cols)

    # Replay now produces CPU bytes even for weights resident on CUDA.
    actual = run()
    assert actual.device.type == "cpu" and actual.dtype == torch.uint8
    assert torch.equal(actual, expected.cpu())
    peak = _measure_peak(device, run, ignore=(layer.weight, scales, zeros, groups))
    assert peak < 25, f"{device} {codebook} replay peak {peak:.2f} MiB"


@pytest.mark.parametrize("codebook,bits", [("nf3", 3), ("nf4", 4)])
def test_sinq_codebook_pack_uses_byte_source(codebook, bits):
    from gptqmodel.nn_modules.qlinear.sinq import SinqLinear

    rows, cols = 512, 2048
    module = SinqLinear(
        bits=bits, group_size=128, desc_act=False, sym=False, in_features=cols,
        out_features=rows, bias=False, register_buffers=False, dtype=torch.bfloat16,
        compile=False, codebook=codebook,
    )
    layer = _make_linear(rows, cols, torch.bfloat16, "cpu")
    scales = torch.ones(rows, cols // 128)
    zeros = torch.zeros_like(scales)
    groups = torch.arange(cols, dtype=torch.int32) // 128
    codes = torch.randint(1 << bits, (rows, cols), dtype=torch.uint8, generator=torch.Generator().manual_seed(35))
    original = codes.clone()
    extra = torch.ones(cols)
    with _LiveBytesProbe(ignore=(codes, scales, zeros, groups, extra, layer.weight)) as probe:
        module.pack(layer, scales, zeros, groups, s_extra=extra, codes=codes, block_in=128)
    module.post_init()
    assert torch.equal(codes, original)
    assert torch.equal(module._unpack_weight_codes().T, original)
    assert probe.peak < 3 * MIB, probe.peak


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_sinq_kurtosis_reuses_scaled_tile(device, dtype):
    blocks = torch.randn(64, 128, 128, generator=torch.Generator().manual_seed(11)).to(device=device, dtype=dtype)
    blocks[0].zero_()
    blocks[1].fill_(3)
    original = blocks.clone()
    flat = blocks.flatten(1).float()
    tiny = torch.finfo(torch.float32).tiny
    scaled = flat / flat.abs().amax(dim=1, keepdim=True).clamp_min(tiny)
    centered = scaled - scaled.mean(dim=1, keepdim=True)
    squared = centered.pow(2)
    expected = squared.pow(2).mean(dim=1) / squared.mean(dim=1).pow(2).clamp_min(tiny)
    peak = _measure_peak(device, lambda: sinq_module._kurtosis_tiles(blocks), ignore=(blocks,))
    assert _bit_equal(sinq_module._kurtosis_tiles(blocks), expected)
    assert torch.equal(blocks, original)
    # One FP32 plane plus reductions and, for BF16 inputs, the FP32 conversion.
    assert peak <= (5 if dtype == torch.float32 else 9), peak
