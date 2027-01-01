# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""SpQR config, processor registration and task lifecycle tests."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from gptqmodel import CalibrationConfig
from gptqmodel.looper.loop_processor import CalibrationTypes, CheckpointSupport
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.spqr_processor import SpQRProcessor
from gptqmodel.models.quantization_run_plan import (
    ProcessorStep,
    QuantizationRunPlan,
    processor_class,
)
from gptqmodel.quantization.config import (
    FORMAT,
    METHOD,
    QuantizeConfig,
    SpQRConfig,
)
from gptqmodel.quantization.spqr import SpQR, fit_spqr_weight
from gptqmodel.utils.backend import BACKEND
from gptqmodel_torch.conv1d import Conv1D


def test_config_defaults_validation_and_roundtrip():
    config = SpQRConfig()
    assert config.method is METHOD.SPQR
    assert config.format is FORMAT.SPQR
    assert config.bits == 3
    assert config.group_size == 16
    assert config.row_group_size == 16
    assert config.outlier_relative_threshold == 0.2
    assert config.simplified_outliers is False
    assert config.layout_version == "spqr-v1"
    assert config.desc_act is False
    assert config.sym is False
    config.calculate_bits_per_weight()

    payload = config.to_dict()
    assert payload["method"] == METHOD.SPQR
    assert payload["format"] == FORMAT.SPQR
    assert payload["row_group_size"] == 16
    assert payload["outlier_relative_threshold"] == 0.2
    restored = QuantizeConfig.from_quant_config(payload)
    assert isinstance(restored, SpQRConfig)
    assert restored.to_dict() == payload

    for override in (
        {"bits": 4},
        {"group_size": 8},
        {"row_group_size": 8},
        {"desc_act": True},
        {"sym": True},
        {"outlier_relative_threshold": -1.0},
        {"outlier_relative_threshold": float("nan")},
        {"simplified_outliers": "no"},
        {"layout_version": "other"},
        {"static_groups": True},
        {"act_group_aware": True},
        {"mock_quantization": True},
        {"activation": "w4a"},
    ):
        kwargs = {"bits": 3}
        kwargs.update(override)
        with pytest.raises((ValueError, TypeError)):
            SpQRConfig(**kwargs)


def test_config_serializes_infinite_threshold_as_json_safe_value():
    config = SpQRConfig(outlier_relative_threshold=float("inf"))
    payload = config.to_dict()
    assert payload["outlier_relative_threshold"] == "inf"
    restored = QuantizeConfig.from_quant_config(payload)
    assert isinstance(restored, SpQRConfig)
    assert restored.outlier_relative_threshold == float("inf")
    assert restored.to_dict() == payload


def test_processor_registration_and_lifecycle():
    config = SpQRConfig()
    plan = QuantizationRunPlan.build(
        config,
        format_code=FORMAT.SPQR,
        pack_backend=BACKEND.SPQR_TORCH,
        loop_backend=BACKEND.AUTO,
        batch_size=1,
        needs_lora=False,
    )
    assert plan.method is METHOD.SPQR
    assert plan.format is FORMAT.SPQR
    assert plan.processors == (ProcessorStep.SPQR,)
    assert plan.checkpoint_supported is False
    assert processor_class(ProcessorStep.SPQR) is SpQRProcessor
    assert SpQRProcessor.method is METHOD.SPQR
    assert SpQRProcessor.format is FORMAT.SPQR
    assert SpQRProcessor.name() == "spqr"
    assert SpQRProcessor.task_cls is SpQR

    lifecycle = SpQRProcessor.lifecycle
    assert lifecycle.forward.required is True
    assert lifecycle.forward.replay_after_process is True
    assert lifecycle.calibration is CalibrationTypes.EACH_MODULE_NEEDS_INPUT
    assert lifecycle.checkpointing is CheckpointSupport.UNSUPPORTED
    assert SpQRProcessor.calibration_dataset_owner == "SpQRProcessor"
    assert SpQRProcessor.supports_attn_sink_weight is True


def test_processor_builds_spqr_task_and_preserves_state():
    linear = torch.nn.Linear(32, 5, bias=True)
    named = NamedModule(linear, "proj", "model.layers.0.proj", layer_index=0)
    processor = SpQRProcessor(
        tokenizer=None,
        qcfg=SpQRConfig(simplified_outliers=True),
        calibration=CalibrationConfig(),
    )
    processor.total_calibration_tokens = 16
    processor.preprocess(named)
    task = processor.tasks["proj"]
    assert isinstance(task, SpQR)
    assert task.qcfg.bits == 3
    assert task.expected_nsamples == 16

    x = torch.randn(4, 32)
    task.add_batch(x, None)
    result, duration, loss = task.quantize()
    assert result.in_features == 32
    assert result.out_features == 5
    assert duration >= 0.0
    assert loss >= 0.0

    class _FakeTask:
        nsamples = 4
        fwd_counter = 1
        freed = False

        def quantize(self):
            return result, 0.1, 0.2

        def free(self):
            self.freed = True

    fake = _FakeTask()
    processor.tasks["proj"] = fake
    processor.process(named)
    assert fake.freed is True
    stored = named.state["spqr_result"]
    assert stored.quantized_weight is None
    assert stored.qweight.device.type == "cpu"
    assert processor.log
    assert processor.log[-1]["samples"] == "4"


def test_processor_rejects_fp16_replay_overflow_before_replacing_weight():
    linear = torch.nn.Linear(16, 1, bias=False, dtype=torch.float16)
    with torch.no_grad():
        linear.weight.zero_()
        linear.weight[0, :2] = torch.tensor([-65504.0, 65504.0])
    source = linear.weight.detach().clone()
    named = NamedModule(linear, "proj", "model.layers.0.proj", layer_index=0)
    processor = SpQRProcessor(
        tokenizer=None,
        qcfg=SpQRConfig(outlier_relative_threshold=float("inf")),
        calibration=CalibrationConfig(),
    )
    processor.preprocess(named)

    with pytest.raises(ValueError, match="overflow"):
        processor.process(named)
    assert torch.equal(linear.weight, source)
    assert "spqr_result" not in named.state


def test_processor_helpers_and_invalid_configs():
    processor = SpQRProcessor(
        tokenizer=None,
        qcfg=SpQRConfig(),
        calibration=CalibrationConfig(),
    )
    assert processor.has_captured_input_ids("missing") is False
    processor.tasks["layer"] = SimpleNamespace(fwd_counter=2)
    assert processor.has_captured_input_ids("layer") is True
    with pytest.raises(NotImplementedError):
        processor.set_calibration_dataset(object())


def test_processor_conv1d_source_dtype_and_replay_match_direct_fit():
    linear = Conv1D(nf=32, nx=16).to(torch.float16)
    with torch.no_grad():
        linear.weight.copy_(
            torch.randn((16, 32), dtype=torch.float16) * 0.2
        )
        linear.bias.copy_(torch.randn((32,), dtype=torch.float16) * 0.1)
    named = NamedModule(linear, "proj", "model.layers.0.proj", layer_index=0)
    processor = SpQRProcessor(
        tokenizer=None,
        qcfg=SpQRConfig(simplified_outliers=True),
        calibration=CalibrationConfig(),
    )
    processor.total_calibration_tokens = 4
    processor.preprocess(named)
    processor.tasks["proj"].nsamples = 0

    expected = fit_spqr_weight(
        linear.weight.detach().t().contiguous(),
        hessian=None,
        outlier_relative_threshold=0.2,
        simplified_outliers=True,
    )
    processor.process(named)
    result = named.state["spqr_result"]
    assert result.quantized_weight is None
    assert result.qweight.device.type == "cpu"
    assert linear.weight.dtype == torch.float16
    assert torch.equal(
        linear.weight.detach(),
        expected.quantized_weight.t().contiguous(),
    )
    assert torch.equal(result.qweight, expected.qweight)
    assert torch.equal(result.group_codes, expected.group_codes)
