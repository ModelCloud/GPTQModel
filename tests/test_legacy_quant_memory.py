# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bounded transient scratch for legacy RTN, GPTQ fallback, embedding and ResComp.

Each case pins the live scratch of one quantization entry point against an
independent FP32 oracle and a storage budget.  The unmodified paths allocate a
second full-size FP32 plane (RTN), a separate FP32 output plane plus full-size
diagnostic difference (fallback), a separate FP32 output plane plus full-size
permutation, difference and square planes (embedding), or an FP32 ResComp
snapshot for a half-precision module.
"""

from __future__ import annotations

import weakref

import pytest
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel import OffloadConfig
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.native_processor import NATIVE_INPUTS_STATE_KEY
from gptqmodel.models._const import DEVICE, normalize_device
from gptqmodel.quantization import rtn as rtn_mod
from gptqmodel.quantization.config import (
    FallbackStrategy,
    QuantizeConfig,
    ResCompConfig,
    RTNConfig,
    SmoothLog,
    SmoothMAD,
    SmoothMSE,
    SmoothOutlier,
    SmoothPercentile,
    SmoothRowCol,
    SmoothSoftNorm,
)
from gptqmodel.quantization.gptq import GPTQ
from gptqmodel.quantization.rescomp import ResComp
from gptqmodel.quantization.rtn import RTN


MIB = 1024 * 1024


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes of tensors produced by Torch ops in one call."""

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
        for ptr in [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]:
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


class _MaxSubNumel(TorchDispatchMode):
    """Largest elementwise-subtraction output produced inside the block."""

    def __init__(self):
        super().__init__()
        self.max_numel = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if str(func) == "aten.sub.Tensor":
            items = result if isinstance(result, (tuple, list)) else [result]
            for item in items:
                if isinstance(item, torch.Tensor):
                    self.max_numel = max(self.max_numel, item.numel())
        return result


def _assert_bitwise_equal(actual, expected):
    assert actual.dtype == expected.dtype, (actual.dtype, expected.dtype)
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    assert torch.equal(
        actual.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
        expected.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
    )


def _rtn_oracle(weight: torch.Tensor, bits: int, group_size: int, sym: bool, value_limit=None):
    """Independent FP32 grid fit for one group at a time.

    ``weight`` is an FP32 ``[rows, columns]`` tensor.  The returned scale and
    zero point are the group parameters in group-major order.  ``value_limit``
    bounds the selected codes to the finite range of the replay dtype.
    """

    rows, columns = weight.shape
    group = columns if group_size <= 0 else int(group_size)
    groupwise = group_size <= 0 and sym
    maxq = (1 << bits) - 1
    quantized = torch.empty_like(weight)
    scales = []
    zeros = []
    for start in range(0, columns, group):
        stop = min(start + group, columns)
        block = weight[:, start:stop]
        if sym:
            amax = block.abs().amax(dim=1, keepdim=True)
            xmin = -amax
            xmax = amax
            zero_sentinel = xmax == 0
            xmin = torch.where(zero_sentinel, torch.full_like(xmin, -1.0), xmin)
            xmax = torch.where(zero_sentinel, torch.full_like(xmax, 1.0), xmax)
            zero = torch.full_like(amax, float((maxq + 1) // 2))
        else:
            xmin = block.amin(dim=1, keepdim=True).clamp(max=0)
            xmax = block.amax(dim=1, keepdim=True).clamp(min=0)
            both_zero = (xmin == 0) & (xmax == 0)
            xmin = torch.where(both_zero, torch.full_like(xmin, -1.0), xmin)
            xmax = torch.where(both_zero, torch.full_like(xmax, 1.0), xmax)
            zero = None
        span = xmax - xmin
        scale = torch.where(
            torch.isinf(span),
            xmax / float(maxq) - xmin / float(maxq),
            span / float(maxq),
        )
        if zero is None:
            zero = torch.round(-xmin / scale)
        scale = torch.where((scale >= 0) & (scale < 1e-8), torch.full_like(scale, 1e-8), scale)
        if value_limit is not None and value_limit >= 0:
            steps = torch.floor(torch.tensor(float(value_limit)) / scale)
            steps = torch.where(scale * steps > value_limit, steps - 1, steps)
            if groupwise:
                lo = torch.clamp(-steps, min=-maxq)
                hi = torch.clamp(steps, max=maxq)
            else:
                lo = torch.clamp(zero - steps, 0, maxq)
                hi = torch.clamp(zero + steps, 0, maxq)
            lo = torch.minimum(lo, hi)
        else:
            lo = torch.zeros_like(zero) if not groupwise else torch.full_like(zero, -maxq)
            hi = torch.full_like(zero, maxq)
        code = torch.clamp(torch.round(block / scale) + zero, lo, hi)
        quantized[:, start:stop] = scale * (code - zero)
        scales.append(scale)
        zeros.append(zero)
    return quantized, torch.cat(scales, dim=1), torch.cat(zeros, dim=1)


def _rtn_layer(weight: torch.Tensor) -> nn.Linear:
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=False, dtype=weight.dtype)
    with torch.no_grad():
        layer.weight.copy_(weight)
    return layer


def _rtn_config(bits=4, group_size=16, sym=True, *, smooth=None):
    return RTNConfig(
        bits=bits,
        group_size=group_size,
        sym=sym,
        smooth=smooth,
        offload=OffloadConfig(enabled=False),
    )


class Conv1D(nn.Module):
    """GPT-2's transposed ``Conv1D`` layout without importing Transformers."""

    def __init__(self, nx, nf, dtype):
        super().__init__()
        self.nf = nf
        self.weight = nn.Parameter(torch.empty(nx, nf, dtype=dtype))


def _rtn_streamed_payload(layer, config):
    task = RTN(layer, config)
    result = task.quantize()
    return (
        result[0],
        result[1],
        result[2],
        result[3],
        getattr(task, "pack_weight", None),
    )


# ---------------------------------------------------------------------------
# RTN
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("sym", [True, False])
def test_rtn_streamed_matches_independent_fp32_oracle(dtype, sym):
    torch.manual_seed(31)
    rows, columns, group, bits = 6, 37, 16, 4
    weight = torch.randn(rows, columns).to(dtype)
    weight[0, :group].zero_()
    weight[2, 1] = torch.finfo(dtype).max if dtype != torch.float32 else 1000.0
    layer = _rtn_layer(weight)

    quantized, scale, zero, g_idx, *_ = RTN(layer, _rtn_config(bits, group, sym)).quantize()
    expected_q, expected_s, expected_z = _rtn_oracle(weight.float(), bits, group, sym, torch.finfo(dtype).max)

    _assert_bitwise_equal(quantized, expected_q.to(dtype))
    _assert_bitwise_equal(scale, expected_s)
    _assert_bitwise_equal(zero, expected_z)
    assert torch.equal(g_idx, torch.arange(columns, dtype=torch.int32) // group)
    assert torch.equal(layer.weight, weight)


@pytest.mark.parametrize(
    "smooth",
    [
        None,
        SmoothMAD(k=2.75),
        SmoothPercentile(percentile=99.0),
        SmoothRowCol(axis="row"),
    ],
    ids=["plain", "mad", "percentile", "row"],
)
def test_rtn_streamed_avoids_full_fp32_planes(monkeypatch, smooth):
    rows, columns = 8192, 512
    weight = torch.randn(rows, columns, dtype=torch.float16)
    layer = _rtn_layer(weight)
    calls = []
    real_empty_like = torch.empty_like

    def spy(tensor, *args, **kwargs):
        if (
            isinstance(tensor, torch.Tensor)
            and tuple(tensor.shape) == (rows, columns)
            and tensor.dtype == torch.float32
        ):
            calls.append(tensor.dtype)
        return real_empty_like(tensor, *args, **kwargs)

    monkeypatch.setattr(torch, "empty_like", spy)
    probe = _LiveBytesProbe(ignore=(layer.weight,))
    with probe:
        RTN(layer, _rtn_config(4, 128, True, smooth=smooth)).quantize()

    assert calls == [], "RTN allocated a full rows x columns FP32 empty_like"
    # The 8 MiB FP16 replay output plus one 1M-element CPU FP32 tile and the
    # bounded diagnostic reduce to 28 MiB; the legacy full planes peak at 48.
    assert probe.peak < 36 * MIB, f"RTN streamed scratch {probe.peak / MIB:.2f} MiB exceeds 36 MiB"


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA or ROCm accelerator is required"
            ),
        ),
    ],
)
@pytest.mark.parametrize(
    "case",
    [
        "plain-tail",
        "smooth-row",
        "smooth-col",
        "smooth-mad",
        "smooth-percentile",
        "smooth-outlier",
        "smooth-softnorm",
        "smooth-log",
        "smooth-mse",
        "conv1d",
        "conv2d",
        "gpt2-conv1d",
        "tp-pad",
        "bf16-pack",
    ],
)
def test_rtn_streamed_matches_legacy_path(monkeypatch, case, device):
    """Every streamed smoother/layout matches the full-plane legacy pass."""

    torch.manual_seed(73)
    bits, sym = 4, True
    if case == "plain-tail":
        cols, group, smooth = 37, 16, None
        template = nn.Linear(cols, 7, bias=False, dtype=torch.float16)
    elif case.startswith("smooth-"):
        cols, group = 256, 128
        smooth = {
            "smooth-row": SmoothRowCol(axis="row"),
            "smooth-col": SmoothRowCol(axis="col"),
            "smooth-mad": SmoothMAD(k=2.75),
            "smooth-percentile": SmoothPercentile(percentile=99.0),
            "smooth-outlier": SmoothOutlier(pct=1.0),
            "smooth-softnorm": SmoothSoftNorm(k=3.0),
            "smooth-log": SmoothLog(percentile=99.0, mu=8.0),
            "smooth-mse": SmoothMSE(steps=16, maxshrink=0.8),
        }[case]
        template = nn.Linear(cols, 7, bias=False, dtype=torch.float16)
    elif case == "conv1d":
        cols, group, smooth = 12, 4, None
        template = nn.Conv1d(4, 6, 3, bias=False, dtype=torch.float16)
    elif case == "conv2d":
        cols, group, smooth = 8, 4, None
        template = nn.Conv2d(2, 3, 2, bias=False, dtype=torch.float16)
    elif case == "gpt2-conv1d":
        cols, group, smooth = 6, 3, None
        template = Conv1D(6, 12, torch.float16)
    elif case == "tp-pad":
        cols, group, smooth = 64, 32, None
        template = nn.Linear(cols, 7, bias=False, dtype=torch.float16)
        template._tp_pad_info = {"pad_cols": 8}
    elif case == "bf16-pack":
        bits, sym = 8, False
        cols, group, smooth = 64, 16, None
        template = nn.Linear(cols, 6, bias=False, dtype=torch.bfloat16)
    else:
        raise AssertionError(case)

    with torch.no_grad():
        template.weight.normal_(0, 0.1)
    source = template.weight.detach().clone()

    def build():
        if isinstance(template, Conv1D):
            layer = Conv1D(template.weight.shape[0], template.nf, template.weight.dtype)
        elif isinstance(template, nn.Conv1d):
            layer = nn.Conv1d(4, 6, 3, bias=False, dtype=template.weight.dtype)
        elif isinstance(template, nn.Conv2d):
            layer = nn.Conv2d(2, 3, 2, bias=False, dtype=template.weight.dtype)
        else:
            layer = nn.Linear(template.weight.shape[1], template.weight.shape[0],
                              bias=False, dtype=template.weight.dtype)
        with torch.no_grad():
            layer.weight.copy_(source)
        if hasattr(template, "_tp_pad_info"):
            layer._tp_pad_info = template._tp_pad_info
        return layer.to(device)

    config = RTNConfig(
        bits=bits, group_size=group, sym=sym, smooth=smooth, offload=OffloadConfig(enabled=False)
    )
    # Exercise a partial final tile even for these small layout fixtures.
    budget = "_RTN_ROW_CPU_CHUNK_ELEMENTS" if device == "cpu" else "_RTN_ROW_CHUNK_ELEMENTS"
    tile_rows = 2 if case == "conv2d" else 5
    monkeypatch.setattr(rtn_mod, budget, tile_rows * cols)
    chunks = []
    read_chunk = RTN._weight_row_chunk

    def record_chunk(task, start, stop, device):
        chunks.append((start, stop))
        return read_chunk(task, start, stop, device)

    monkeypatch.setattr(RTN, "_weight_row_chunk", record_chunk)
    streamed = _rtn_streamed_payload(build(), config)
    if case == "smooth-col":
        assert not chunks
    else:
        assert len(chunks) > 1
        assert chunks[-1][1] - chunks[-1][0] < chunks[0][1] - chunks[0][0]

    monkeypatch.setattr(RTN, "_can_stream_rows", lambda *args, **kwargs: False, raising=False)
    legacy = _rtn_streamed_payload(build(), config)

    for index, (actual, expected) in enumerate(zip(streamed, legacy)):
        if actual is None or expected is None:
            assert actual is None and expected is None, (index, actual, expected)
        else:
            _assert_bitwise_equal(actual, expected)


def test_rtn_streamed_validates_each_row_chunk(monkeypatch):
    rows, columns = 8, 32
    layer = nn.Linear(columns, rows, bias=False, dtype=torch.float16)
    with torch.no_grad():
        layer.weight.normal_(0, 0.1)
        layer.weight[-1, -1] = float("inf")
    # Force more than one row chunk so the failing row is validated in a
    # later chunk, not only the first one.
    monkeypatch.setattr(
        rtn_mod, "_RTN_ROW_CPU_CHUNK_ELEMENTS", 4 * columns, raising=False
    )
    with pytest.raises(ValueError, match="source weight contains non-finite values"):
        RTN(layer, _rtn_config(4, 16, True)).quantize()


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA or ROCm accelerator is required"
)
def test_rtn_streamed_gpu_peak_is_bounded():
    device = torch.device("cuda", torch.cuda.current_device())
    expected_family = DEVICE.ROCM if torch.version.hip is not None else DEVICE.CUDA
    assert normalize_device(device) == expected_family
    rows, columns = 8192, 4096
    layer = nn.Linear(columns, rows, bias=False, dtype=torch.float16, device=device)
    with torch.no_grad():
        layer.weight.normal_(0, 0.1)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)

    RTN(layer, _rtn_config(4, 128, True)).quantize()
    torch.cuda.synchronize(device)

    peak = torch.cuda.max_memory_allocated(device) - baseline
    weight_bytes = rows * columns * 2
    # One FP32 row tile (64 MiB), the FP16 replay output (64 MiB) and the
    # bounded group-fit scratch stay under 4x the FP16 weight; the legacy
    # path keeps two full FP32 planes plus the same fit scratch.
    assert peak <= int(4.0 * weight_bytes), (
        f"RTN accelerator peak {peak / MIB:.2f} MiB exceeds "
        f"{4.0 * weight_bytes / MIB:.2f} MiB"
    )


# ---------------------------------------------------------------------------
# GPTQ fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "strategy",
    [
        FallbackStrategy.RTN,
        FallbackStrategy.MIDPOINT,
        FallbackStrategy.MEAN,
        FallbackStrategy.MEDIAN,
        FallbackStrategy.STDCLIP,
    ],
)
def test_gptq_fallback_avoids_second_fp32_plane(monkeypatch, dtype, strategy):
    rows, columns = 7, 37
    layer = nn.Linear(columns, rows, bias=False, dtype=dtype)
    with torch.no_grad():
        layer.weight.normal_(0, 0.1)
    qcfg = QuantizeConfig(
        bits=4,
        group_size=16,
        sym=True,
        fallback=None,
        mse=0,
        offload=OffloadConfig(enabled=False),
    )
    task = GPTQ(layer, qcfg=qcfg)
    task.quantizer.configure(perchannel=True)
    task.nsamples = 0

    calls = []
    real_empty_like = torch.empty_like

    def spy(tensor, *args, **kwargs):
        if (
            isinstance(tensor, torch.Tensor)
            and tuple(tensor.shape) == (rows, columns)
            and tensor.dtype == torch.float32
        ):
            calls.append(tensor.dtype)
        return real_empty_like(tensor, *args, **kwargs)

    monkeypatch.setattr(torch, "empty_like", spy)
    task._fallback_quantize(strategy, 128, target_device=layer.weight.device)

    assert calls == [], f"GPTQ fallback {strategy.value} allocated a second full FP32 plane"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_gptq_fallback_supplied_weight_reuses_plane(monkeypatch, dtype):
    torch.manual_seed(17)
    rows, columns = 7, 37
    layer = nn.Linear(columns, rows, bias=False, dtype=dtype)
    with torch.no_grad():
        layer.weight.normal_(0, 0.1)
    module_weight = layer.weight.detach().clone()
    qcfg = QuantizeConfig(
        bits=4,
        group_size=16,
        sym=True,
        fallback=None,
        mse=0,
        offload=OffloadConfig(enabled=False),
    )
    supplied = layer.weight.detach().float().clone()
    original_supplied = supplied.clone()

    calls = []
    real_empty_like = torch.empty_like

    def spy(tensor, *args, **kwargs):
        if (
            isinstance(tensor, torch.Tensor)
            and tuple(tensor.shape) == (rows, columns)
            and tensor.dtype == torch.float32
        ):
            calls.append(tensor.dtype)
        return real_empty_like(tensor, *args, **kwargs)

    task = GPTQ(layer, qcfg=qcfg)
    task.quantizer.configure(perchannel=True)
    task.nsamples = 0
    monkeypatch.setattr(torch, "empty_like", spy)
    result = task._fallback_quantize(
        FallbackStrategy.RTN, 128, target_device=layer.weight.device, weight=supplied,
    )
    assert calls == [], "GPTQ fallback with a supplied weight allocated a second FP32 plane"
    assert not torch.equal(supplied, original_supplied), "the working copy was not consumed in place"
    assert torch.equal(layer.weight.data, module_weight)

    reference_task = GPTQ(layer, qcfg=qcfg)
    reference_task.quantizer.configure(perchannel=True)
    reference_task.nsamples = 0
    reference = reference_task._fallback_quantize(
        FallbackStrategy.RTN, 128, target_device=layer.weight.device,
    )
    for actual, expected in zip(result[:4], reference[:4], strict=True):
        _assert_bitwise_equal(actual, expected)
    assert result[5] == reference[5]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("sym", [True, False])
def test_gptq_fallback_matches_independent_oracle(dtype, sym):
    torch.manual_seed(41)
    rows, columns, group, bits = 7, 37, 16, 4
    layer = nn.Linear(columns, rows, bias=False, dtype=dtype)
    with torch.no_grad():
        layer.weight.copy_(torch.randn(rows, columns))
    qcfg = QuantizeConfig(
        bits=bits,
        group_size=group,
        sym=sym,
        fallback=None,
        mse=0,
        offload=OffloadConfig(enabled=False),
    )
    task = GPTQ(layer, qcfg=qcfg)
    task.quantizer.configure(perchannel=True)
    task.nsamples = 0

    result = task._fallback_quantize(FallbackStrategy.RTN, 128, target_device=layer.weight.device)
    quantized, scale, zero, g_idx, _duration, avg_loss, damp, nsamples = result
    expected_q, expected_s, expected_z = _rtn_oracle(
        layer.weight.data.float(), bits, group, sym, torch.finfo(dtype).max
    )
    _assert_bitwise_equal(quantized, expected_q.to(dtype))
    _assert_bitwise_equal(scale, expected_s)
    _assert_bitwise_equal(zero, expected_z)
    assert torch.equal(g_idx, torch.arange(columns, dtype=torch.int32) // group)
    assert damp == 0.0 and nsamples == 0
    reported = float(avg_loss.split(":")[-1])
    direct = (quantized.float() - layer.weight.data.float()).abs().mean().item()
    # The legacy diagnostic reduced in the module dtype; the bounded FP32
    # reduction is at least as accurate and must stay close to the direct
    # FP32 mean.
    assert abs(reported - direct) < 1e-3, (reported, direct)


def test_gptq_fallback_diagnostic_subtraction_is_bounded():
    rows, columns = 2048, 4096
    layer = nn.Linear(columns, rows, bias=False, dtype=torch.float16)
    with torch.no_grad():
        layer.weight.normal_(0, 0.1)
    qcfg = QuantizeConfig(
        bits=4,
        group_size=128,
        sym=True,
        fallback=None,
        mse=0,
        offload=OffloadConfig(enabled=False),
    )
    task = GPTQ(layer, qcfg=qcfg)
    task.quantizer.configure(perchannel=True)
    task.nsamples = 0

    probe = _MaxSubNumel()
    with probe:
        task._fallback_quantize(FallbackStrategy.RTN, 128, target_device=layer.weight.device)

    # The diagnostic mean-abs reduction must not materialize the full
    # rows x columns difference plane.
    assert probe.max_numel <= 4 * 1024 * 1024, f"fallback subtraction reached {probe.max_numel} elements"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_gptq_fallback_cuda_peak_is_bounded():
    device = torch.device("cuda", torch.cuda.current_device())
    rows, columns = 8192, 4096
    layer = nn.Linear(columns, rows, bias=False, dtype=torch.float16, device=device)
    with torch.no_grad():
        layer.weight.normal_(0, 0.1)
    qcfg = QuantizeConfig(
        bits=4,
        group_size=128,
        sym=True,
        fallback=None,
        mse=0,
        offload=OffloadConfig(enabled=False),
    )
    task = GPTQ(layer, qcfg=qcfg)
    task.quantizer.configure(perchannel=True)
    task.nsamples = 0

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    task._fallback_quantize(FallbackStrategy.RTN, 128, target_device=layer.weight.device)
    torch.cuda.synchronize(device)

    peak = torch.cuda.max_memory_allocated(device) - baseline
    weight_bytes = rows * columns * 2
    # The FP32 clone (2x weight bytes) is released before the narrowed replay
    # and bounded diagnostic; the legacy path keeps a second FP32 output plane.
    assert peak <= int(3.2 * weight_bytes), (
        f"GPTQ fallback CUDA peak {peak / MIB:.2f} MiB exceeds {3.2 * weight_bytes / MIB:.2f} MiB"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_gptq_fallback_supplied_weight_cuda_peak_is_bounded():
    device = torch.device("cuda", torch.cuda.current_device())
    rows, columns = 8192, 4096
    layer = nn.Linear(columns, rows, bias=False, dtype=torch.float16, device=device)
    with torch.no_grad():
        layer.weight.normal_(0, 0.1)
    qcfg = QuantizeConfig(
        bits=4,
        group_size=128,
        sym=True,
        fallback=None,
        mse=0,
        offload=OffloadConfig(enabled=False),
    )
    task = GPTQ(layer, qcfg=qcfg)
    task.quantizer.configure(perchannel=True)
    task.nsamples = 0
    weight = layer.weight.detach().float().clone()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    task._fallback_quantize(
        FallbackStrategy.RTN, 128, target_device=device, weight=weight,
    )
    torch.cuda.synchronize(device)

    peak = torch.cuda.max_memory_allocated(device) - baseline
    weight_bytes = rows * columns * 2
    # The supplied FP32 working copy is quantized in place; the remaining
    # transient is the narrowed replay plane and bounded diagnostics.
    assert peak <= int(2.0 * weight_bytes), (
        f"GPTQ supplied-weight fallback CUDA peak {peak / MIB:.2f} MiB exceeds "
        f"{2.0 * weight_bytes / MIB:.2f} MiB"
    )


# ---------------------------------------------------------------------------
# GPTQ embedding
# ---------------------------------------------------------------------------


def _embedding_task(vocab, dim, dtype, *, bits=4, group=8, sym=True, desc=False, device=None):
    embedding = nn.Embedding(vocab, dim, dtype=dtype, device=device)
    with torch.no_grad():
        embedding.weight.normal_(0, 0.1)
    qcfg = QuantizeConfig(
        bits=bits,
        group_size=group,
        sym=sym,
        desc_act=desc,
        static_groups=False,
        fallback=None,
        mse=0,
        offload=OffloadConfig(enabled=False),
    )
    task = GPTQ(embedding, qcfg=qcfg)
    task.quantizer.configure(perchannel=True)
    task.nsamples = 64
    task._H_diag = ((torch.arange(vocab, dtype=torch.float32) % 7) + 0.5).to(embedding.weight.device)
    task._hessian_total_samples = 64
    task._hessian_dirty = False
    task._final_hessian_device_hint = embedding.weight.device
    return task, embedding


def _embedding_oracle(weight, diag, bits, group, sym, desc):
    """Independent FP32 group fit, permutation and replay narrowing."""

    columns = weight.shape[0]  # GPTQ shape: [dim, vocab]
    work = weight.float().t().contiguous()
    if desc:
        permutation = torch.argsort(diag, descending=True, stable=True)
        inverse = torch.argsort(permutation, stable=True)
        work = work[:, permutation]
    else:
        permutation = inverse = None
    step = columns if group <= 0 else group
    quantized, scale, zero = _rtn_oracle(work, bits, step, sym, torch.finfo(weight.dtype).max)
    base_group_index = torch.arange(columns, dtype=torch.int32) // step
    if desc:
        quantized = quantized[:, inverse]
        g_idx = base_group_index[inverse]
    else:
        g_idx = base_group_index
    return quantized.t().contiguous().to(weight.dtype), scale, zero, g_idx


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_gptq_embedding_avoids_full_quantized_copy(monkeypatch, dtype):
    vocab, dim = 24, 12
    task, embedding = _embedding_task(vocab, dim, dtype, desc=True)
    rows, columns = dim, vocab  # GPTQ transposes the embedding table
    calls = []
    real_empty_like = torch.empty_like

    def spy(tensor, *args, **kwargs):
        if (
            isinstance(tensor, torch.Tensor)
            and tuple(tensor.shape) == (rows, columns)
            and tensor.dtype == torch.float32
        ):
            calls.append(tensor.dtype)
        return real_empty_like(tensor, *args, **kwargs)

    monkeypatch.setattr(torch, "empty_like", spy)
    task.quantize()

    assert calls == [], "embedding quantization allocated a full FP32 empty_like"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("desc,sym", [(False, True), (False, False), (True, True), (True, False)])
def test_gptq_embedding_matches_independent_oracle(dtype, desc, sym):
    torch.manual_seed(57)
    vocab, dim, group, bits = 24, 12, 8, 4
    task, embedding = _embedding_task(vocab, dim, dtype, bits=bits, group=group, sym=sym, desc=desc)
    source = embedding.weight.detach().clone()
    diag = task._H_diag.clone()
    result = task.quantize()
    quantized, scale, zero, g_idx = result[0], result[1], result[2], result[3]
    expected_q, expected_s, expected_z, expected_g = _embedding_oracle(source, diag, bits, group, sym, desc)

    _assert_bitwise_equal(quantized, expected_q)
    _assert_bitwise_equal(scale, expected_s)
    _assert_bitwise_equal(zero, expected_z)
    assert torch.equal(g_idx, expected_g)
    assert torch.equal(embedding.weight, source)


def test_gptq_embedding_error_plane_is_bounded():
    vocab, dim = 8192, 1024
    task, embedding = _embedding_task(vocab, dim, torch.float16, group=128, desc=True)
    probe = _MaxSubNumel()
    with probe:
        task.quantize()

    # The diagnostic column error must not materialize the full rows x cols
    # difference plane.
    assert probe.max_numel <= 4 * 1024 * 1024, f"embedding subtraction reached {probe.max_numel} elements"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_gptq_embedding_cuda_peak_is_bounded():
    device = torch.device("cuda", torch.cuda.current_device())
    vocab, dim = 8192, 2048
    task, embedding = _embedding_task(vocab, dim, torch.float16, group=128, desc=True, device=device)

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    task.quantize()
    torch.cuda.synchronize(device)

    peak = torch.cuda.max_memory_allocated(device) - baseline
    plane_bytes = dim * vocab * 4
    # One FP32 working plane plus bounded permutation and error scratch stays
    # near 2x the FP32 plane; the legacy path held several full copies.
    assert peak <= int(2.2 * plane_bytes), (
        f"embedding CUDA peak {peak / MIB:.2f} MiB exceeds {2.2 * plane_bytes / MIB:.2f} MiB"
    )


# ---------------------------------------------------------------------------
# ResComp
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_rescomp_snapshot_uses_module_dtype(dtype):
    rows, columns = 4096, 2048
    layer = nn.Linear(columns, rows, bias=False, dtype=dtype)
    with torch.no_grad():
        layer.weight.normal_(0, 0.1)
    native = torch.randn(2, columns, dtype=dtype)
    named = NamedModule(layer, name="proj", full_name="model.layers.0.proj", layer_index=0)
    named.state[NATIVE_INPUTS_STATE_KEY] = [(0, native)]
    qcfg = QuantizeConfig(
        bits=3,
        group_size=-1,
        sym=True,
        desc_act=False,
        act_group_aware=False,
        static_groups=False,
        damp_percent=0.01,
        damp_auto_increment=0.0,
        offload=OffloadConfig(enabled=False),
        rescomp=ResCompConfig(alpha=1.0, beta=1.0, device="cpu"),
    )
    task = ResComp(named, qcfg)
    working = layer.weight.detach().to(torch.float32).clone()

    probe = _LiveBytesProbe(ignore=(working,))
    with probe:
        snapshot = task._capture_original_weight(working)

    assert snapshot.dtype == dtype
    _assert_bitwise_equal(snapshot.to(torch.float32), working)
    expected_bytes = working.numel() * working.element_size() // 2
    assert probe.peak <= int(1.2 * expected_bytes), (
        f"ResComp snapshot peak {probe.peak / MIB:.2f} MiB exceeds {1.2 * expected_bytes / MIB:.2f} MiB"
    )


_SPEC_W0 = torch.tensor(
    [[(5 * i + j - 4.3) / 3.0 for j in range(5)] for i in range(2)],
    dtype=torch.float32,
)
_SPEC_X = torch.cat(
    [torch.eye(5), torch.eye(5) + torch.ones(5, 1) @ torch.ones(1, 5) / 5],
    dim=1,
)
_SPEC_F = _SPEC_X + 0.2 * torch.roll(_SPEC_X, 1, dims=0)


def _run_rescomp_fixed_grid(weight, calibration, native, *, dtype, quant, force_fp32_snapshot=False):
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=False, dtype=dtype)
    with torch.no_grad():
        layer.weight.copy_(weight.to(dtype))
    named = NamedModule(layer, name="proj", full_name="model.layers.0.proj", layer_index=0)
    named.state[NATIVE_INPUTS_STATE_KEY] = [(0, native.T.contiguous().to(dtype))]
    qcfg = QuantizeConfig(
        bits=3,
        group_size=-1,
        sym=True,
        desc_act=False,
        act_group_aware=False,
        static_groups=False,
        damp_percent=0.01,
        damp_auto_increment=0.0,
        offload=OffloadConfig(enabled=False),
        rescomp=ResCompConfig(alpha=1.0, beta=1.0, device="cpu"),
    )
    task = ResComp(named, qcfg)
    task.quantizer.configure(perchannel=True)
    task.quantizer.quantize = quant
    task.quantizer.scale = torch.tensor([[1.0]])
    task.quantizer.zero = torch.tensor([[0.0]])
    task._fit_weight_params = lambda *args, **kwargs: None
    if force_fp32_snapshot:
        task._capture_original_weight = lambda w: w.detach().clone()
    task.add_batch(calibration.T.contiguous(), None, batch_index=0)
    result = task.quantize(blocksize=1)
    task.free()
    return result


def _fixed_quantizer():
    scale, zero_point, lo, hi = 0.5, 4, 0, 7

    def quant(x):
        code = (torch.round(x / scale) + zero_point).clamp(lo, hi)
        return (code - zero_point) * scale

    return quant


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_rescomp_snapshot_dtype_matches_fp32_snapshot(dtype):
    quant = _fixed_quantizer()
    actual = _run_rescomp_fixed_grid(_SPEC_W0, _SPEC_X, _SPEC_F, dtype=dtype, quant=quant)
    expected = _run_rescomp_fixed_grid(
        _SPEC_W0,
        _SPEC_X,
        _SPEC_F,
        dtype=dtype,
        quant=quant,
        force_fp32_snapshot=True,
    )
    for index in (0, 1, 2, 3):
        _assert_bitwise_equal(actual[index], expected[index])
    assert actual[5] == expected[5]
    assert actual[7] == expected[7]
