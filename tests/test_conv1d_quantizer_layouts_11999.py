# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""External Conv1D projections must keep their layout through five quantizers."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gptqmodel.looper.cdquant_processor import CDQuantProcessor
from gptqmodel.looper.macaq_processor import MacaqProcessor
from gptqmodel.looper.module_preprocessor import _get_number_of_rows_and_cols
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.nvfp4_processor import NVFP4Processor
from gptqmodel.looper.rptq_processor import RPTQProcessor
from gptqmodel.looper.tetra_processor import TetraProcessor
from gptqmodel.quantization.cdquant import CDQuant
from gptqmodel.quantization.config import (
    CalibrationConfig,
    CDQuantConfig,
    MacaqConfig,
    NVFP4Config,
    RPTQConfig,
    TetraConfig,
)
from gptqmodel.quantization.macaq import Macaq
from gptqmodel.quantization.nvfp4 import NVFP4Task
from gptqmodel.quantization.rptq import RPTQ
from gptqmodel.quantization.tetra import Tetra
from gptqmodel_torch.conv1d import Conv1D as OwnedConv1D


IN_FEATURES = 128
OUT_FEATURES = 256

TASKS = (CDQuant, Tetra, Macaq, RPTQ, NVFP4Task)


class Conv1D(nn.Module):
    """A non-package projection with the external ``[in, out]`` layout."""

    def __init__(self, nf: int, nx: int):
        super().__init__()
        self.nf = nf
        self.nx = nx
        self.weight = nn.Parameter(torch.empty(nx, nf))
        self.bias = nn.Parameter(torch.zeros(nf))

def _layer(kind: str) -> nn.Module:
    if kind == "owned":
        return OwnedConv1D(nf=OUT_FEATURES, nx=IN_FEATURES)
    if kind == "structural":
        return Conv1D(nf=OUT_FEATURES, nx=IN_FEATURES)
    raise AssertionError(kind)


def _wrap(module: nn.Module, wrapped: bool) -> nn.Module:
    if not wrapped:
        return module
    return NamedModule(module, name="proj", full_name="model.proj", layer_index=0)


def _task(task_cls, module):
    config_cls = {
        CDQuant: CDQuantConfig,
        Tetra: TetraConfig,
        Macaq: MacaqConfig,
        RPTQ: RPTQConfig,
        NVFP4Task: NVFP4Config,
    }[task_cls]
    return task_cls(module, qcfg=config_cls(offload_to_disk=False))


@pytest.mark.parametrize("kind", ["owned", "structural"])
@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "named"])
def test_quantizers_accept_conv1d_layouts(kind, wrapped):
    module = _wrap(_layer(kind), wrapped)
    for task_cls in TASKS:
        task = _task(task_cls, module)
        assert (task.rows, task.columns) == (OUT_FEATURES, IN_FEATURES)
        assert tuple(task._layer_weight().shape) == (OUT_FEATURES, IN_FEATURES)


def test_quantizers_accept_transformers_conv1d():
    transformers = pytest.importorskip("transformers")
    module = transformers.pytorch_utils.Conv1D(OUT_FEATURES, IN_FEATURES)
    for task_cls in TASKS:
        task = _task(task_cls, module)
        assert (task.rows, task.columns) == (OUT_FEATURES, IN_FEATURES)
        assert tuple(task._layer_weight().shape) == (OUT_FEATURES, IN_FEATURES)


def test_quantizers_keep_linear_control():
    linear = nn.Linear(IN_FEATURES, OUT_FEATURES, bias=False)
    for task_cls in TASKS:
        task = _task(task_cls, linear)
        assert (task.rows, task.columns) == (OUT_FEATURES, IN_FEATURES)
        assert tuple(task._layer_weight().shape) == (OUT_FEATURES, IN_FEATURES)


def test_quantizers_reject_malformed_structural_conv1d():
    class Conv1D(nn.Module):
        def __init__(self):
            super().__init__()
            self.nf = 7
            self.weight = nn.Parameter(torch.randn(IN_FEATURES, OUT_FEATURES))

    module = Conv1D()
    for task_cls in TASKS:
        with pytest.raises(ValueError, match="nn.Linear.*transformers.Conv1D"):
            _task(task_cls, module)


@pytest.mark.parametrize("kind", ["owned", "structural"])
def test_module_preprocessor_reads_conv1d_dimensions(kind):
    assert _get_number_of_rows_and_cols(_layer(kind)) == (OUT_FEATURES, IN_FEATURES)


def test_module_preprocessor_keeps_linear_dimensions():
    linear = nn.Linear(IN_FEATURES, OUT_FEATURES, bias=False)
    assert _get_number_of_rows_and_cols(linear) == (OUT_FEATURES, IN_FEATURES)


class _Task:
    def __init__(self, result):
        self.result = result
        self.qcfg = SimpleNamespace(ridge=0.0, damp_percent=0.0)
        self.nsamples = 1

    def quantize(self):
        return self.result, 0.0, 0.0

    def free(self):
        pass


def _result(kind: str, replayed: torch.Tensor):
    if kind == "tetra":
        return SimpleNamespace(
            quantized_weight=replayed,
            codes=None,
            row_scales=None,
            gain_centroids=None,
            tail=None,
            rotation_signs=None,
            rotation_small=None,
        )
    if kind == "cdquant":
        empty = torch.zeros(1)
        return SimpleNamespace(
            quantized_weight=replayed,
            codes=empty,
            scales=empty,
            offsets=empty,
            stats={},
        )
    if kind == "rptq":
        empty = torch.zeros(1)
        return SimpleNamespace(
            quantized_weight=replayed,
            codes=empty,
            scales=empty,
            zeros=empty,
            perm=empty,
            bounds=empty,
            act_scales=empty,
            act_zeros=empty,
            stats={},
        )
    if kind == "nvfp4":
        return SimpleNamespace(
            weight=replayed,
            packed=torch.zeros(1, dtype=torch.uint8),
            scale_codes=torch.zeros(1, dtype=torch.uint8),
            global_scale=torch.ones(1),
        )
    if kind == "macaq":
        return SimpleNamespace(
            dequantized_weight=replayed,
            W_packed=torch.zeros(1, dtype=torch.uint8),
            W_scales=torch.ones(1),
            BH=torch.ones(1, 1),
            pre_scale=None,
        )
    raise AssertionError(kind)


def _processor(kind: str):
    calibration = CalibrationConfig()
    if kind == "tetra":
        return TetraProcessor(
            tokenizer=None,
            qcfg=TetraConfig(offload_to_disk=False),
            calibration=calibration,
        )
    if kind == "macaq":
        return MacaqProcessor(
            tokenizer=None,
            qcfg=MacaqConfig(offload_to_disk=False),
            calibration=calibration,
        )
    if kind == "nvfp4":
        return NVFP4Processor(
            tokenizer=None,
            qcfg=NVFP4Config(offload_to_disk=False),
            calibration=calibration,
        )
    if kind == "cdquant":
        return CDQuantProcessor(
            tokenizer=None,
            qcfg=CDQuantConfig(offload_to_disk=False),
            calibration=calibration,
        )
    if kind in ("rptq",):
        return RPTQProcessor(
            tokenizer=None,
            qcfg=RPTQConfig(offload_to_disk=False),
            calibration=calibration,
        )
    raise AssertionError(kind)


@pytest.mark.parametrize("kind", ["tetra", "macaq", "nvfp4", "cdquant", "rptq"])
def test_processor_restores_external_conv1d_layout(monkeypatch, kind):
    layer = _layer("structural")
    named = _wrap(layer, True)
    processor = _processor(kind)
    replayed = torch.arange(OUT_FEATURES * IN_FEATURES, dtype=torch.float32).reshape(
        OUT_FEATURES, IN_FEATURES
    )
    processor.tasks["proj"] = _Task(_result(kind, replayed))
    monkeypatch.setattr(processor, "draw_progress", lambda *args, **kwargs: None)
    monkeypatch.setattr(processor, "record_stat_row", lambda *args, **kwargs: None)
    if kind == "rptq":
        monkeypatch.setattr(processor, "_install_packed_replay", lambda *args, **kwargs: None)
    if kind == "macaq":
        monkeypatch.setattr(processor, "_effective_weight", lambda result: replayed)
        monkeypatch.setattr(processor, "_install_packed_replay", lambda *args, **kwargs: None)

    processor.process(named)

    assert tuple(named.weight.data.shape) == (IN_FEATURES, OUT_FEATURES)
    torch.testing.assert_close(named.weight.data, replayed.t(), rtol=0, atol=0)
