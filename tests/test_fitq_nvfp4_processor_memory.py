# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""FITQ and NVFP4 processor EoRA diff, replay and result staging bounds."""

from __future__ import annotations

import weakref
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.looper.fitq_processor import FITQProcessor
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.nvfp4_processor import NVFP4Processor
from gptqmodel.quantization.config import (
    CalibrationConfig,
    FITQConfig,
    NVFP4Config,
)
from gptqmodel.quantization.fitq import FITQQuantResult
from gptqmodel.quantization.nvfp4 import NVFP4QuantResult
from gptqmodel_torch.conv1d import Conv1D as OwnedConv1D


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
MIB = 1 << 20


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


class _FakeTask:
    def __init__(self, result):
        self._result = result
        self.nsamples = 1
        self.qcfg = SimpleNamespace(damp_percent=0.0)

    def quantize(self):
        return self._result, 0.0, 0.0

    def free(self):
        pass


def _fitq_processor():
    processor = FITQProcessor(
        tokenizer=None,
        qcfg=FITQConfig(),
        calibration=CalibrationConfig(),
        calculate_w_wq_diff=True,
    )
    processor.draw_progress = lambda *args, **kwargs: None
    processor.record_stat_row = lambda *args, **kwargs: None
    return processor


def _nvfp4_processor():
    processor = NVFP4Processor(
        tokenizer=None,
        qcfg=NVFP4Config(),
        calibration=CalibrationConfig(),
        calculate_w_wq_diff=True,
    )
    processor.draw_progress = lambda *args, **kwargs: None
    processor.record_stat_row = lambda *args, **kwargs: None
    return processor


def _fitq_result(replay, *, streams_rows=1):
    return FITQQuantResult(
        code="t3",
        unit=0.5,
        streams=torch.zeros((streams_rows, 1), dtype=torch.int32),
        s_row=torch.zeros(1, dtype=torch.float16),
        sign_in=torch.zeros(1, dtype=torch.int32),
        sign_out=torch.zeros(1, dtype=torch.int32),
        rot_in=1,
        rot_out=1,
        quantized_weight=replay,
        stats={"damp": 0.0},
    )


def _nvfp4_result(replay, rows, cols, device):
    return NVFP4QuantResult(
        weight=replay,
        packed=torch.zeros((rows, cols // 2), dtype=torch.uint8, device=device),
        scale_codes=torch.zeros((rows, cols // 16), dtype=torch.uint8, device=device),
        global_scale=torch.ones((), dtype=torch.float32, device=device),
        stats=None,
    )


def _named(module, name="proj"):
    return NamedModule(module, name=name, full_name=f"model.{name}", layer_index=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_fitq_processor_diff_matches_reference_and_shares_replay(device, dtype):
    rows, cols = 37, 29
    torch.manual_seed(11)
    linear = nn.Linear(cols, rows, bias=False, dtype=dtype, device=device)
    source = torch.randn((rows, cols), dtype=dtype, device=device)
    linear.weight.data.copy_(source)
    named = _named(linear)
    replay = torch.randn((rows, cols), dtype=dtype, device=device)
    processor = _fitq_processor()
    processor.tasks["proj"] = _FakeTask(_fitq_result(replay))

    FITQProcessor.process(processor, named)

    expected = source.to(torch.float32) - replay.to(torch.float32)
    assert torch.equal(named.state["w_wq_diff"], expected)
    assert named.state["w_wq_diff"].dtype is torch.float32
    assert torch.equal(named.weight.data, replay)
    assert (
        named.state["wq"].untyped_storage().data_ptr()
        == named.weight.data.untyped_storage().data_ptr()
    )
    assert named.state["wq"].device == named.weight.device
    assert named.state["fitq_result"].quantized_weight is None


@pytest.mark.parametrize("device", DEVICES)
def test_fitq_processor_conv1d_replay_and_diff(device):
    rows, cols = 64, 96
    layer = OwnedConv1D(nf=rows, nx=cols).to(device=device, dtype=torch.float16)
    source = layer.weight.data.clone()
    named = _named(layer)
    replay = torch.randn((rows, cols), dtype=torch.float16, device=device)
    processor = _fitq_processor()
    processor.tasks["proj"] = _FakeTask(_fitq_result(replay))

    FITQProcessor.process(processor, named)

    expected_replay = replay.t()
    expected_diff = source.to(torch.float32) - expected_replay.to(torch.float32)
    assert tuple(named.weight.data.shape) == (cols, rows)
    assert torch.equal(named.weight.data, expected_replay)
    assert torch.equal(named.state["w_wq_diff"], expected_diff)
    assert (
        named.state["wq"].untyped_storage().data_ptr()
        == named.weight.data.untyped_storage().data_ptr()
    )


@pytest.mark.parametrize("device", DEVICES)
def test_fitq_processor_empty_and_multi_chunk_diff(device):
    # Empty boundary: zero output rows still produces an empty FP32 plane.
    linear = nn.Linear(16, 0, bias=False, dtype=torch.float16, device=device)
    named = _named(linear)
    replay = torch.empty((0, 16), dtype=torch.float16, device=device)
    processor = _fitq_processor()
    processor.tasks["proj"] = _FakeTask(_fitq_result(replay))
    FITQProcessor.process(processor, named)
    assert named.state["w_wq_diff"].shape == (0, 16)
    assert named.state["w_wq_diff"].dtype is torch.float32

    # 4096 rows at 2048 columns crosses the 4M-element row-chunk budget twice.
    rows, cols = 4096, 2048
    linear = nn.Linear(cols, rows, bias=False, dtype=torch.float16, device=device)
    source = torch.randn((rows, cols), dtype=torch.float16, device=device)
    linear.weight.data.copy_(source)
    named = _named(linear)
    replay = torch.randn((rows, cols), dtype=torch.float16, device=device)
    processor = _fitq_processor()
    processor.tasks["proj"] = _FakeTask(_fitq_result(replay))
    FITQProcessor.process(processor, named)
    expected = source.to(torch.float32) - replay.to(torch.float32)
    assert torch.equal(named.state["w_wq_diff"], expected)
    assert torch.equal(named.weight.data, replay)


@pytest.mark.parametrize("device", DEVICES)
def test_fitq_processor_diff_and_replay_stay_bounded(device):
    rows = cols = 2048
    torch.manual_seed(17)
    linear = nn.Linear(cols, rows, bias=False, dtype=torch.float16, device=device)
    source = torch.randn((rows, cols), dtype=torch.float16, device=device)
    linear.weight.data.copy_(source)
    named = _named(linear)
    replay = torch.randn((rows, cols), dtype=torch.float16, device=device)
    processor = _fitq_processor()
    result = _fitq_result(replay)
    processor.tasks["proj"] = _FakeTask(result)

    probe = _LiveBytesProbe(
        ignore=(source, named.weight.data, replay, result.streams, result.s_row, result.sign_in, result.sign_out)
    )
    with probe:
        FITQProcessor.process(processor, named)
    peak_mib = probe.peak / MIB
    # Base materialized two full FP32 casts beside the diff and a full CPU
    # replay copy (48 MiB of new planes at this shape).  The bounded path owns
    # one 16 MiB FP32 diff plane and shares the device replay storage.
    assert peak_mib < 20.0, f"FITQ processor peak {peak_mib:.2f} MiB"
    assert (
        named.state["wq"].untyped_storage().data_ptr()
        == named.weight.data.untyped_storage().data_ptr()
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_nvfp4_processor_stages_replay_and_matches_diff(device, dtype):
    rows, cols = 37, 32
    torch.manual_seed(23)
    linear = nn.Linear(cols, rows, bias=False, dtype=dtype, device=device)
    source = torch.randn((rows, cols), dtype=dtype, device=device)
    linear.weight.data.copy_(source)
    named = _named(linear)
    replay_fp32 = torch.randn((rows, cols), dtype=torch.float32, device=device)
    result = _nvfp4_result(replay_fp32, rows, cols, device)
    processor = _nvfp4_processor()
    processor.tasks["proj"] = _FakeTask(result)

    NVFP4Processor.process(processor, named)

    expected_replay = replay_fp32.to(dtype=dtype)
    expected_diff = source.to(torch.float32) - expected_replay.to(torch.float32)
    assert torch.equal(named.weight.data, expected_replay)
    assert torch.equal(named.state["w_wq_diff"], expected_diff)
    assert (
        named.state["wq"].untyped_storage().data_ptr()
        == named.weight.data.untyped_storage().data_ptr()
    )
    staged = named.state["nvfp4_result"]
    assert staged.packed.device.type == "cpu"
    assert torch.equal(staged.packed, result.packed.cpu())
    assert torch.equal(staged.scale_codes, result.scale_codes.cpu())
    assert torch.equal(staged.global_scale, result.global_scale.cpu())


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32]
)
def test_nvfp4_processor_conv1d_stages_transposed_replay(dtype):
    rows, cols = 64, 96
    layer = OwnedConv1D(nf=rows, nx=cols).to(dtype=dtype)
    source = layer.weight.data.clone()
    named = _named(layer)
    replay_fp32 = torch.randn((rows, cols), dtype=torch.float32)
    result = _nvfp4_result(replay_fp32, rows, cols, torch.device("cpu"))
    processor = _nvfp4_processor()
    processor.tasks["proj"] = _FakeTask(result)

    NVFP4Processor.process(processor, named)

    expected_replay = replay_fp32.to(dtype=dtype).t().contiguous()
    expected_diff = source.to(torch.float32) - expected_replay.to(torch.float32)
    assert tuple(named.weight.data.shape) == (cols, rows)
    assert torch.equal(named.weight.data, expected_replay)
    assert torch.equal(named.state["w_wq_diff"], expected_diff)
    assert (
        named.state["wq"].untyped_storage().data_ptr()
        == named.weight.data.untyped_storage().data_ptr()
    )


@pytest.mark.parametrize(
    "shape",
    [(0, 16), (16, 0)],
    ids=["zero-rows", "zero-columns"],
)
def test_nvfp4_processor_empty_shapes(shape):
    rows, cols = shape
    linear = nn.Linear(cols, rows, bias=False, dtype=torch.float16)
    named = _named(linear)
    replay_fp32 = torch.empty(shape, dtype=torch.float32)
    result = _nvfp4_result(replay_fp32, rows, cols, torch.device("cpu"))
    processor = _nvfp4_processor()
    processor.tasks["proj"] = _FakeTask(result)
    NVFP4Processor.process(processor, named)
    assert named.state["w_wq_diff"].shape == shape
    assert named.state["w_wq_diff"].dtype is torch.float32
    assert tuple(named.weight.data.shape) == shape


@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
def test_nvfp4_processor_diff_and_replay_stay_bounded(device):
    rows = cols = 2048
    torch.manual_seed(29)
    linear = nn.Linear(cols, rows, bias=False, dtype=torch.float16, device=device)
    source = torch.randn((rows, cols), dtype=torch.float16, device=device)
    linear.weight.data.copy_(source)
    named = _named(linear)
    replay = torch.randn((rows, cols), dtype=torch.float32, device=device)
    result = _nvfp4_result(replay, rows, cols, device)
    processor = _nvfp4_processor()
    processor.tasks = {"proj": _FakeTask(result)}

    probe = _LiveBytesProbe(
        ignore=(
            source,
            named.weight.data,
            replay,
            result.packed,
            result.scale_codes,
            result.global_scale,
        )
    )
    with probe:
        NVFP4Processor.process(processor, named)
    peak_mib = probe.peak / MIB
    # Base allocated replay cast (8 MiB), two FP32 casts and diff (48 MiB)
    # plus a full CPU replay copy (8 MiB).  The bounded path reuses the
    # module storage, owns one 16 MiB diff plane and one 4 MiB cast chunk.
    assert peak_mib < 26.0, f"NVFP4 processor peak {peak_mib:.2f} MiB"
    expected_replay = replay.to(torch.float16)
    expected_diff = source.to(torch.float32) - expected_replay.to(torch.float32)
    assert torch.equal(named.weight.data, expected_replay)
    assert torch.equal(named.state["w_wq_diff"], expected_diff)
    assert (
        named.state["wq"].untyped_storage().data_ptr()
        == named.weight.data.untyped_storage().data_ptr()
    )
