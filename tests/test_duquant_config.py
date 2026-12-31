# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""DuQuant configuration, recipe, backend and constructor contract tests."""

from __future__ import annotations

import pytest

from gptqmodel.looper.duquant_processor import DuQuantProcessor
from gptqmodel.looper.loop_processor import CalibrationTypes, CheckpointSupport
from gptqmodel.models.quantization_run_plan import (
    ProcessorStep,
    QuantizationRunPlan,
    processor_class,
)
from gptqmodel.quantization.config import (
    FORMAT,
    METHOD,
    CalibrationConfig,
    DuQuantConfig,
    QuantizeConfig,
    SinkTokenPolicy,
)
from gptqmodel.quantization.recipe import as_recipe
from gptqmodel.utils.backend import BACKEND, normalize_backend


def test_defaults_and_serialization_roundtrip():
    config = DuQuantConfig()
    assert config.method is METHOD.DUQUANT
    assert config.format is FORMAT.DUQUANT
    assert config.bits == 4
    assert config.activation_bits == 4
    assert config.group_size == -1
    assert config.desc_act is False
    assert config.sym is False
    assert config.block_size == 128
    assert config.max_rotation_steps == 256
    assert config.permutation_rounds == 1
    assert config.alpha == 0.6
    assert config.clip_ratio_activation == 0.9
    assert config.clip_ratio_weight == 0.8
    assert config.rotation_seed == 0
    assert config.shared_rotation is False
    assert config.smoothing is True
    assert config.layout_version == "duquant-v1"

    payload = config.to_dict()
    assert payload["method"] == METHOD.DUQUANT
    assert payload["format"] == FORMAT.DUQUANT
    assert payload["layout_version"] == "duquant-v1"
    restored = QuantizeConfig.from_quant_config(payload)
    assert isinstance(restored, DuQuantConfig)
    assert restored.to_dict() == payload
    config.calculate_bits_per_weight()


@pytest.mark.parametrize(
    "override",
    [
        {"bits": 3},
        {"activation_bits": 8},
        {"group_size": 128},
        {"desc_act": True},
        {"sym": True},
        {"block_size": 0},
        {"block_size": True},
        {"max_rotation_steps": -1},
        {"max_rotation_steps": True},
        {"permutation_rounds": 2},
        {"permutation_rounds": 1, "max_rotation_steps": 0},
        {"alpha": -0.1},
        {"alpha": 1.1},
        {"alpha": float("nan")},
        {"clip_ratio_activation": 0.0},
        {"clip_ratio_activation": 1.1},
        {"clip_ratio_weight": 0.0},
        {"clip_ratio_weight": float("inf")},
        {"rotation_seed": -1},
        {"rotation_seed": True},
        {"shared_rotation": "yes"},
        {"smoothing": 1},
        {"layout_version": "other"},
        {"lm_head": True},
        {"mock_quantization": True},
    ],
)
def test_invalid_config_rejected(override):
    kwargs = dict(override)
    with pytest.raises((ValueError, TypeError)):
        DuQuantConfig(**kwargs)


def test_recipe_backend_and_constructor_kwargs():
    recipe = as_recipe("duquant")
    assert isinstance(recipe, DuQuantConfig)
    assert normalize_backend("torch", quant_method=METHOD.DUQUANT) == BACKEND.DUQUANT_TORCH
    assert BACKEND.DUQUANT_TORCH.value == "duquant_torch"

    config = DuQuantConfig(
        block_size=64,
        shared_rotation=True,
        activation_bits=4,
        clip_ratio_activation=0.85,
        max_rotation_steps=12,
        alpha=0.5,
        rotation_seed=9,
    )
    kwargs = config.quant_linear_init_kwargs()
    assert set(kwargs) == {
        "kernel",
        "layout_version",
        "block_size",
        "shared_rotation",
        "activation_bits",
        "clip_ratio_activation",
        "rotation_groups",
    }
    assert kwargs["layout_version"] == "duquant-v1"
    assert kwargs["block_size"] == 64
    assert kwargs["shared_rotation"] is True
    assert kwargs["activation_bits"] == 4
    assert kwargs["clip_ratio_activation"] == pytest.approx(0.85)
    assert kwargs["rotation_groups"] == 2
    assert "max_rotation_steps" not in kwargs
    assert "alpha" not in kwargs
    assert "clip_ratio_weight" not in kwargs
    assert "rotation_seed" not in kwargs

    assert config.allowed_quant_methods() == (METHOD.DUQUANT,)
    assert config.supported_export_formats() == (FORMAT.DUQUANT,)
    assert config.default_desc_act() is False
    assert config.uses_weight_only_lifecycle() is False
    assert config.requires_calibration_dataset() is True
    assert config.is_load_only() is False


def test_dynamic_overrides_only_allow_bits():
    config = DuQuantConfig()
    assert (
        config._normalize_dynamic_layer_config(
            "model.layers.0.mlp",
            {"bits": 4},
            valid_bit_widths=[4],
            checkpoint_format=FORMAT.DUQUANT,
        )
        is None
    )
    with pytest.raises(ValueError, match="bits"):
        config._normalize_dynamic_layer_config(
            "model.layers.0.mlp",
            {"alpha": 0.5},
            valid_bit_widths=[4],
            checkpoint_format=FORMAT.DUQUANT,
        )
    with pytest.raises(ValueError):
        config._normalize_dynamic_layer_config(
            "model.layers.0.mlp",
            {"bits": 3},
            valid_bit_widths=[4],
            checkpoint_format=FORMAT.DUQUANT,
        )


def test_processor_registration_and_lifecycle():
    config = DuQuantConfig()
    plan = QuantizationRunPlan.build(
        config,
        format_code=FORMAT.DUQUANT,
        pack_backend=BACKEND.DUQUANT_TORCH,
        loop_backend=BACKEND.AUTO,
        batch_size=1,
        needs_lora=False,
    )
    assert plan.method is METHOD.DUQUANT
    assert plan.format is FORMAT.DUQUANT
    assert plan.processors == (ProcessorStep.DUQUANT,)
    assert plan.checkpoint_supported is False
    assert processor_class(ProcessorStep.DUQUANT) is DuQuantProcessor
    assert DuQuantProcessor.method is METHOD.DUQUANT
    assert DuQuantProcessor.format is FORMAT.DUQUANT
    assert DuQuantProcessor.name() == "duquant"
    lifecycle = DuQuantProcessor.lifecycle
    assert lifecycle.forward.required is True
    assert lifecycle.forward.replay_after_process is True
    assert lifecycle.calibration is CalibrationTypes.EACH_MODULE_NEEDS_INPUT
    assert lifecycle.checkpointing is CheckpointSupport.UNSUPPORTED


def test_processor_rejects_weighted_attention_sink():
    assert DuQuantProcessor.supports_attn_sink_weight is False
    calibration = CalibrationConfig(attention_sink=[SinkTokenPolicy(weight=4.0)])
    with pytest.raises(ValueError, match="weighted SinkTokenPolicy"):
        DuQuantProcessor(tokenizer=None, qcfg=DuQuantConfig(), calibration=calibration)
