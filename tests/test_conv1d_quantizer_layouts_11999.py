# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""External Conv1D projections must keep their layout through five quantizers."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gptqmodel.adapter.adapter import Lora
from gptqmodel.looper.cdquant_processor import CDQuantProcessor
from gptqmodel.looper.eora_processor import EoraProcessor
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
    OffloadConfig,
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.linear(x, self.weight.t(), getattr(self, "bias", None))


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
    return task_cls(module, qcfg=config_cls(offload=OffloadConfig(enabled=False)))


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
            qcfg=TetraConfig(offload=OffloadConfig(enabled=False)),
            calibration=calibration,
        )
    if kind == "macaq":
        return MacaqProcessor(
            tokenizer=None,
            qcfg=MacaqConfig(offload=OffloadConfig(enabled=False)),
            calibration=calibration,
        )
    if kind == "nvfp4":
        return NVFP4Processor(
            tokenizer=None,
            qcfg=NVFP4Config(offload=OffloadConfig(enabled=False)),
            calibration=calibration,
        )
    if kind == "cdquant":
        return CDQuantProcessor(
            tokenizer=None,
            qcfg=CDQuantConfig(offload=OffloadConfig(enabled=False)),
            calibration=calibration,
        )
    if kind in ("rptq",):
        return RPTQProcessor(
            tokenizer=None,
            qcfg=RPTQConfig(offload=OffloadConfig(enabled=False)),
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


@pytest.mark.parametrize("kind", ["macaq", "rptq"])
@pytest.mark.parametrize("has_bias", [False, True], ids=["no-bias-attribute", "with-bias"])
def test_structural_conv1d_packed_replay_bias(kind, has_bias):
    rng = torch.Generator().manual_seed(41)
    layer = Conv1D(nf=32, nx=64)
    with torch.no_grad():
        layer.weight.copy_(torch.randn(layer.weight.shape, generator=rng))
        if has_bias:
            layer.bias.copy_(torch.randn(layer.bias.shape, generator=rng))
        else:
            del layer.bias
    bias = getattr(layer, "bias", None)
    model = SimpleNamespace(model=nn.Module(), lm_head="lm_head")
    model.model.proj = layer
    named = NamedModule(layer, name="proj", full_name="proj", layer_index=0)
    processor = _processor(kind)
    processor.preprocess(named)
    samples = torch.randn(128, 64, generator=rng)
    with torch.no_grad():
        processor.pre_process_fwd_hook(named.name)(layer, (samples,), layer(samples))
    assert processor.tasks[named.name].nsamples == len(samples)

    processor.process(named)
    probe = samples[:4]
    with torch.inference_mode():
        replay_output = layer(probe)
    assert torch.isfinite(replay_output).all()

    processor.submodule_finalize(named, model)
    packed = model.model.proj
    assert (packed.in_features, packed.out_features) == (64, 32)
    if has_bias:
        torch.testing.assert_close(packed.bias, bias, rtol=0, atol=0)
    else:
        assert packed.bias is None
    with torch.inference_mode():
        torch.testing.assert_close(packed(probe), replay_output, rtol=0, atol=0)


def test_macaq_conv1d_eora_preserves_storage_layout():
    rng = torch.Generator().manual_seed(42)
    layer = Conv1D(nf=32, nx=64).bfloat16()
    with torch.no_grad():
        layer.weight.copy_(torch.randn(layer.weight.shape, generator=rng))
    named = NamedModule(layer, name="proj", full_name="proj", layer_index=0)
    qcfg = MacaqConfig(adapter=Lora(rank=2), n_flip_iters=1, offload=OffloadConfig(enabled=False))
    calibration = CalibrationConfig()
    primary = MacaqProcessor(
        tokenizer=None, qcfg=qcfg, calibration=calibration, calculate_w_wq_diff=True,
    )
    samples = torch.randn(128, 64, generator=rng).bfloat16()
    primary.preprocess(named)
    primary.tasks[named.name].add_batch(samples)
    primary.process(named)
    packed_base = named.weight.detach().clone()

    eora = EoraProcessor(tokenizer=None, qcfg=qcfg, calibration=calibration)
    eora.num_batches = 1
    eora.preprocess(named)
    hook = layer.register_forward_hook(eora.pre_process_fwd_hook(named.name))
    try:
        with torch.no_grad():
            layer(samples)
    finally:
        hook.remove()
    eora.process(named)

    adapter = named.state["adapter"]
    assert adapter.lora_A.shape == (2, 64)
    assert adapter.lora_B.shape == (32, 2)
    delta = (adapter.lora_B @ adapter.lora_A).t()
    assert torch.count_nonzero(delta) > 0
    torch.testing.assert_close(named.weight, packed_base + delta, rtol=0, atol=0)
    torch.testing.assert_close(named.state["wq"], packed_base, rtol=0, atol=0)
