# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Configuration and integration contracts for TesseraQ."""

from types import SimpleNamespace

import pytest
import torch

from gptqmodel.looper.gptq_checkpoint import validate_checkpoint_support
from gptqmodel.looper.module_looper import _restrict_quant_devices_for_method
from gptqmodel.looper.tesseraq_processor import TesseraQProcessor
from gptqmodel.quantization.config import (
    FORMAT,
    METHOD,
    TESSERAQ_DEFAULT_THRESHOLDS,
    QuantizeConfig,
    TesseraQConfig,
)


def test_tesseraq_config_defaults_and_round_trip():
    cfg = TesseraQConfig()

    assert cfg.method is METHOD.TESSERAQ
    assert cfg.quant_method == METHOD.TESSERAQ
    assert cfg.export_quant_method() is METHOD.GPTQ
    assert cfg.format is FORMAT.GPTQ
    assert cfg.bits == 4
    assert cfg.group_size == 128
    assert cfg.sym is False
    assert cfg.desc_act is False
    assert cfg.rounds == len(TESSERAQ_DEFAULT_THRESHOLDS) == 20
    assert tuple(cfg.thresholds) == TESSERAQ_DEFAULT_THRESHOLDS
    assert cfg.iterations == 250
    assert cfg.batch_size == 4
    assert cfg.learning_rate == pytest.approx(1e-3)
    assert cfg.scale_learning_rate == pytest.approx(1e-3)
    assert cfg.scale_weight_decay == pytest.approx(1e-4)
    assert cfg.optimize_scale is True
    assert cfg.seed == 42
    assert cfg.rounding_activation == "rectified"
    assert cfg.harden_direction == "high_score"
    assert cfg.quant_out is True
    assert cfg.scale_floor == pytest.approx(1e-5)

    payload = cfg.to_dict()
    assert payload["quant_method"] == "gptq"
    assert payload["method"] == "tesseraq"
    assert payload["format"] == "gptq"
    meta = payload["meta"]
    assert meta["rounds"] == 20
    assert meta["thresholds"] == list(TESSERAQ_DEFAULT_THRESHOLDS)
    assert meta["iterations"] == 250
    assert meta["rounding_activation"] == "rectified"
    assert meta["harden_direction"] == "high_score"
    assert meta["quant_out"] is True

    restored = QuantizeConfig.from_quant_config(payload)
    assert isinstance(restored, TesseraQConfig)
    assert restored.method is METHOD.TESSERAQ
    assert restored.bits == 4
    assert restored.group_size == 128
    assert tuple(restored.thresholds) == TESSERAQ_DEFAULT_THRESHOLDS
    assert restored.rounding_activation == "rectified"


def test_tesseraq_config_dispatch_by_method_and_format():
    from_method = QuantizeConfig(method=METHOD.TESSERAQ)
    assert isinstance(from_method, TesseraQConfig)

    from_json = QuantizeConfig.from_quant_config({"method": "tesseraq", "bits": 2})
    assert isinstance(from_json, TesseraQConfig)
    assert from_json.bits == 2


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_tesseraq_config_supported_bits(bits):
    assert TesseraQConfig(bits=bits).bits == bits


@pytest.mark.parametrize("bits", [1, 5, 6, 7, 8])
def test_tesseraq_config_rejects_unsupported_bits(bits):
    with pytest.raises(ValueError):
        TesseraQConfig(bits=bits)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"sym": True}, "sym=False"),
        ({"desc_act": True}, "desc_act"),
        ({"static_groups": True}, "static_groups"),
        ({"act_group_aware": True}, "act_group_aware"),
        ({"mock_quantization": True}, "mock_quantization"),
        ({"activation": {"mode": "w4afp8"}}, "activation"),
        ({"preprocessors": [object()]}, "preprocessors"),
        ({"offload_to_disk": True}, "offload_to_disk"),
        ({"lm_head": True}, "lm_head"),
        ({"damp_percent": 0.01}, "damp_percent"),
        ({"damp_auto_increment": 0.01}, "damp_auto_increment"),
        ({"mse": 0.1}, "MSE"),
        ({"format": FORMAT.MARLIN}, "unsupported export"),
    ],
)
def test_tesseraq_config_rejects_unsupported_options(kwargs, message):
    with pytest.raises(ValueError, match=message):
        TesseraQConfig(**kwargs)


def test_tesseraq_config_rejects_fallback_and_gptaq_style_extensions():
    from gptqmodel.quantization.config import Fallback, GPTAQConfig

    with pytest.raises(ValueError, match="fallback"):
        TesseraQConfig(fallback=Fallback(strategy="rtn", threshold="5%"))
    with pytest.raises(ValueError, match="gptaq"):
        TesseraQConfig(gptaq=GPTAQConfig())
    with pytest.raises(ValueError, match="rotation"):
        TesseraQConfig(rotation="random")


def test_tesseraq_config_validates_schedule_and_numerics():
    with pytest.raises(ValueError, match="thresholds"):
        TesseraQConfig(rounds=2, thresholds=(0.8,))
    with pytest.raises(ValueError, match="non-increasing"):
        TesseraQConfig(rounds=2, thresholds=(0.5, 0.6))
    with pytest.raises(ValueError, match=r"in \(0, 1\)"):
        TesseraQConfig(rounds=2, thresholds=(0.8, 0.0))
    with pytest.raises(ValueError, match=r"in \(0, 1\)"):
        TesseraQConfig(rounds=2, thresholds=(0.8, 1.0))
    with pytest.raises(ValueError, match="finite"):
        TesseraQConfig(rounds=2, thresholds=(0.8, float("nan")))
    with pytest.raises(ValueError, match="iterations"):
        TesseraQConfig(iterations=0)
    with pytest.raises(ValueError, match="rounding_activation"):
        TesseraQConfig(rounding_activation="tanh")
    with pytest.raises(ValueError, match="harden_direction"):
        TesseraQConfig(harden_direction="mid")


def test_tesseraq_config_dynamic_only_allows_bits():
    cfg = TesseraQConfig(
        dynamic={"model.layers.0.self_attn.q_proj": {"bits": 3}},
    )
    assert cfg.dynamic["model.layers.0.self_attn.q_proj"]["bits"] == 3

    with pytest.raises(ValueError, match="may only set"):
        TesseraQConfig(
            dynamic={"model.layers.0.self_attn.q_proj": {"bits": 3, "group_size": 32}}
        )


def test_tesseraq_batch_loss_accepts_inference_mode_keep_mask():
    with torch.inference_mode():
        keep_mask = torch.tensor([[True, False, True], [False, True, False]])
    target = torch.tensor(
        [[[0.0, 0.0], [9.0, 9.0], [0.0, 0.0]], [[9.0, 9.0], [0.0, 0.0], [9.0, 9.0]]]
    )
    produced = torch.zeros_like(target, requires_grad=True)
    loss = TesseraQProcessor._batch_loss(produced, target, keep_mask)
    assert loss is not None
    loss.backward()
    assert produced.grad is not None
    # Only the three kept tokens contribute, and each has zero squared error.
    assert torch.count_nonzero(produced.grad) == 0
    assert loss.item() == 0.0


def test_tesseraq_processor_capabilities():
    assert TesseraQProcessor.name() == "tesseraq"
    assert TesseraQProcessor.method is METHOD.TESSERAQ
    assert TesseraQProcessor.format is FORMAT.GPTQ
    assert TesseraQProcessor.lifecycle.forward.required is True
    assert TesseraQProcessor.lifecycle.forward.replay_after_process is True
    assert TesseraQProcessor.lifecycle.forward.subset_early_stop is True
    assert TesseraQProcessor.lifecycle.calibration.value == "not_required"
    assert TesseraQProcessor.lifecycle.checkpointing.value == "unsupported"
    assert TesseraQProcessor.offloads_finalized_modules is False
    assert TesseraQProcessor.checkpoint_subset_boundaries is False

    processor = TesseraQProcessor.__new__(TesseraQProcessor)
    assert processor.uses_grouped_optimization() is True
    assert processor.needs_pristine_layer_clone() is True
    assert processor.capture_layer_forward_context_during_subset() is False


def test_tesseraq_rejects_checkpoint_resume():
    model = SimpleNamespace(quantize_config=TesseraQConfig())
    with pytest.raises(NotImplementedError, match="block reconstruction state"):
        validate_checkpoint_support(model)


def test_tesseraq_restricts_quantization_to_one_device():
    devices = [torch.device("cuda:0"), torch.device("cuda:1")]
    assert _restrict_quant_devices_for_method(METHOD.TESSERAQ, devices) == [
        torch.device("cuda:0")
    ]
    assert _restrict_quant_devices_for_method(METHOD.PARO, devices) == [
        torch.device("cuda:0")
    ]
    assert _restrict_quant_devices_for_method(METHOD.GPTQ, devices) == devices
