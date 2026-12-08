# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""OSTQuant configuration surface, factory resolution and model support gate."""

from types import SimpleNamespace

import pytest
import torch

from gptqmodel._quant_methods import EXPORTED_QUANT_METHOD_NAMES
from gptqmodel.looper.gptq_checkpoint import validate_checkpoint_support
from gptqmodel.models.base import (
    OST_SUPPORTED_MODEL_TYPES,
    ost_supported,
    validate_ost_model_support,
)
from gptqmodel.models.definitions.gemma2 import Gemma2QModel
from gptqmodel.models.definitions.llama import LlamaQModel
from gptqmodel.models.definitions.qwen2 import Qwen2QModel
from gptqmodel.models.quantization_run_plan import ProcessorStep, QuantizationRunPlan
from gptqmodel.quantization.config import (
    FORMAT,
    METHOD,
    METHOD_SUPPORTED_BITS,
    QUANT_METHOD_FORMAT_MAPPING,
    GPTAQConfig,
    GSQConfig,
    GSQTrainingConfig,
    OstQuantConfig,
    QuantizeConfig,
    SmootherConfig,
)
from gptqmodel.quantization.ost import ostquant_ready
from gptqmodel.utils.packing import _normalize_method
from tests.log_capture import capture_log


def _fake_definition(cls, model_type):
    instance = object.__new__(cls)
    instance.model = SimpleNamespace(config=SimpleNamespace(model_type=model_type))
    return instance


def test_ostquant_method_metadata_and_export():
    assert METHOD.OSTQUANT.value == "ostquant"
    assert METHOD_SUPPORTED_BITS[METHOD.OSTQUANT] == (3, 4, 5, 6, 7, 8)
    assert QUANT_METHOD_FORMAT_MAPPING[METHOD.OSTQUANT] == {
        FORMAT.GPTQ,
        FORMAT.GPTQ_V2,
        FORMAT.GPTQ_P,
        FORMAT.MARLIN,
        FORMAT.BITBLAS,
    }
    assert EXPORTED_QUANT_METHOD_NAMES["ostquant"] == "gptq"
    assert _normalize_method("ostquant") == METHOD.GPTQ


def test_ostquant_config_defaults():
    config = OstQuantConfig()
    assert config.method == METHOD.OSTQUANT
    assert config.format == FORMAT.GPTQ
    assert config.export_quant_method() == METHOD.GPTQ
    assert config.bits == 4
    assert config.group_size == -1
    assert config.sym is True
    assert config.ost_steps == 150
    assert config.ost_kl_top == 1000
    assert config.ost_batch_size == 8
    assert config.ost_micro_batch_size == 1
    assert config.ost_teacher_cache == "auto"
    assert config.ost_teacher_cache_max_mb == 2048
    assert config.ost_seed == 42
    assert config.ost_womi is True
    assert config.ost_neutrality_tol == pytest.approx(1e-2)
    assert config.ost_stage_fused_checkpoint is False
    # Disk offload defaults to True on the base config; OSTQuant disables it.
    assert config.offload_to_disk is False


def test_ostquant_default_group_size_is_per_channel_and_roundtrips():
    # The paper's W4A16 setting is per-channel. The grouped default made
    # `OstQuantConfig()` match or underperform plain GPTQ on small models.
    config = OstQuantConfig()
    assert config.group_size == -1
    assert config.to_dict()["group_size"] == -1

    restored = QuantizeConfig.from_quant_config(config.to_dict())
    assert isinstance(restored, OstQuantConfig)
    assert restored.group_size == -1

    factory = QuantizeConfig(method="ostquant")
    assert isinstance(factory, OstQuantConfig)
    assert factory.group_size == -1


def test_ostquant_explicit_grouped_weights_warns_about_the_measured_default():
    with capture_log() as logs:
        config = OstQuantConfig(group_size=128)
    assert config.group_size == 128
    assert "group_size=128" in logs.text
    assert "per-channel" in logs.text
    assert "match or underperform plain GPTQ" in logs.text


def test_ostquant_factory_and_serialization_roundtrip():
    factory = QuantizeConfig(
        method="ostquant",
        bits=4,
        group_size=64,
        ost_steps=7,
        ost_batch_size=4,
        ost_micro_batch_size=2,
        ost_seed=11,
    )
    assert isinstance(factory, OstQuantConfig)
    assert factory.ost_steps == 7
    assert factory.ost_batch_size == 4
    assert factory.ost_micro_batch_size == 2
    assert factory.ost_seed == 11

    payload = factory.to_dict()
    assert payload["method"] == METHOD.OSTQUANT
    assert payload["quant_method"] == "gptq"
    assert payload["meta"]["ost"]["ost_steps"] == 7
    assert payload["meta"]["ost"]["ost_batch_size"] == 4
    assert payload["meta"]["ost"]["ost_micro_batch_size"] == 2
    assert payload["meta"]["ost"]["version"] == 1
    # The teacher cache is a runtime choice; it must not enter the checkpoint.
    assert "ost_teacher_cache" not in payload["meta"]["ost"]
    assert "ost_teacher_cache_max_mb" not in payload["meta"]["ost"]

    restored = QuantizeConfig.from_quant_config(payload)
    assert isinstance(restored, OstQuantConfig)
    assert restored.method == METHOD.OSTQUANT
    assert restored.ost_steps == 7
    assert restored.ost_batch_size == 4
    assert restored.ost_micro_batch_size == 2
    assert restored.ost_seed == 11
    assert restored.bits == 4
    assert restored.group_size == 64


def test_ostquant_accepts_mse_shrink_search_and_roundtrips_it():
    # The reference `w_clip` search is the GPTQ MSE shrink grid. The training
    # fake quantizer and the final solve must read the same exponent.
    config = OstQuantConfig(bits=4, group_size=-1, mse=2.4)
    assert config.mse.norm == pytest.approx(2.4)

    payload = config.to_dict()
    assert payload["meta"]["mse"] == pytest.approx(2.4)
    restored = QuantizeConfig.from_quant_config(payload)
    assert isinstance(restored, OstQuantConfig)
    assert restored.mse.norm == pytest.approx(2.4)


@pytest.mark.parametrize("budget", [0, "4M"])
def test_ostquant_roundtrips_explicit_mse_workspace_budget(budget):
    config = OstQuantConfig(mse={"norm": 2.4, "grid_budget": budget})
    restored = QuantizeConfig.from_quant_config(config.to_dict())
    assert restored.mse == config.mse


def test_ostquant_rejects_an_mse_component_the_quantizer_ignores():
    # OSTQuant runs the GPTQ shrink grid, not AWQ's clip grid.
    with pytest.raises(ValueError, match="clip_grid_budget"):
        OstQuantConfig(bits=4, mse={"norm": 2.4, "clip_grid_budget": 1024})


def test_ostquant_run_plan_uses_the_gptq_processor():
    plan = QuantizationRunPlan.build(
        OstQuantConfig(bits=4, group_size=128),
        format_code=FORMAT.GPTQ,
        pack_backend=None,
        loop_backend=None,
        batch_size=1,
        needs_lora=False,
    )
    assert plan.method == METHOD.OSTQUANT
    assert plan.export_method == METHOD.GPTQ
    assert plan.processors == (ProcessorStep.GPTQ,)
    assert plan.describe()["checkpoint_supported"] is False


def test_ostquant_checkpoint_preflight_explains_unsupported_resume():
    owner = SimpleNamespace(
        model=SimpleNamespace(config=SimpleNamespace(model_type="llama")),
        quantize_config=OstQuantConfig(),
    )
    with pytest.raises(NotImplementedError, match="OSTQuant.*checkpoint"):
        validate_checkpoint_support(owner)


def test_ostquant_loads_existing_head_override_but_rejects_it_for_training():
    payload = OstQuantConfig(bits=4, group_size=16, lm_head=True).to_dict()
    payload["dynamic"] = {"lm_head": {"bits": 8, "group_size": 32, "sym": True, "desc_act": False, "mse": 2.4}}
    config = QuantizeConfig.from_quant_config(payload)
    assert config.dynamic_get("lm_head", "bits") == 8
    assert config.dynamic_get("lm_head", "group_size") == 32
    with pytest.raises(ValueError, match="dynamic"):
        ostquant_ready(SimpleNamespace(quantize_config=config))


def test_ostquant_5_6_7_bit_selects_the_planar_layout():
    # GPTQ-family 5/6/7-bit weights only exist in the planar checkpoint layout;
    # the shared config validation must switch OSTQuant to it as well.
    for bits in (5, 6, 7):
        assert OstQuantConfig(bits=bits).format == FORMAT.GPTQ_P
    assert OstQuantConfig(bits=4).format == FORMAT.GPTQ


def test_ostquant_rejects_two_bit_weights():
    with pytest.raises(ValueError):
        OstQuantConfig(bits=2)


def test_ostquant_rejects_desc_act():
    # The transformation stage trains against a static grid. The GPTQ solver
    # would permute columns by activation magnitude, so accepting the flag
    # would silently train and solve on different grids.
    with pytest.raises(ValueError, match="activation-order"):
        OstQuantConfig(desc_act=True)

    assert OstQuantConfig(desc_act=False).desc_act is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"activation": "w4afp8"},
        {"rotation": "hadamard"},
        {"sym": False},
        {"dynamic": {"q_proj": {"bits": 3}}},
        {"preprocessors": [SmootherConfig()]},
        {"smoother": SmootherConfig()},
        {"gptaq": GPTAQConfig()},
        {"gsq": GSQConfig(enabled=True)},
        {"gsq_training": GSQTrainingConfig(enabled=True)},
        {"mock_quantization": True},
        {"static_groups": True},
        {"act_group_aware": True},
    ],
)
def test_ostquant_rejects_incompatible_options(kwargs):
    with pytest.raises((TypeError, ValueError, NotImplementedError)):
        OstQuantConfig(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ost_steps": -1},
        {"ost_kl_top": 0},
        {"ost_batch_size": 0},
        {"ost_micro_batch_size": 0},
        {"ost_batch_size": True},
        {"ost_micro_batch_size": 1.5},
        {"ost_teacher_cache": "gpu"},
        {"ost_teacher_cache": 1},
        {"ost_teacher_cache_max_mb": 0},
        {"ost_teacher_cache_max_mb": True},
        {"ost_seed": -1},
        {"ost_learning_rate": 0.0},
        {"ost_scaling_learning_rate": -1.0},
        {"ost_neutrality_tol": 0.0},
        {"ost_womi": "yes"},
        {"ost_stage_fused_checkpoint": "yes"},
    ],
)
def test_ostquant_rejects_invalid_schedule_values(kwargs):
    with pytest.raises((TypeError, ValueError)):
        OstQuantConfig(**kwargs)


def test_ostquant_rejects_micro_batch_larger_than_batch():
    with pytest.raises(ValueError, match="ost_micro_batch_size"):
        OstQuantConfig(ost_batch_size=2, ost_micro_batch_size=3)


def test_ostquant_support_gate_is_per_model_type():
    assert OST_SUPPORTED_MODEL_TYPES == frozenset({"llama", "qwen2"})
    assert LlamaQModel.__dict__["supports_ost"] == frozenset({"llama"})
    assert Qwen2QModel.__dict__["supports_ost"] == frozenset({"qwen2"})

    assert ost_supported(_fake_definition(LlamaQModel, "llama")) is True
    assert ost_supported(_fake_definition(Qwen2QModel, "qwen2")) is True
    assert ost_supported(_fake_definition(LlamaQModel, "mistral")) is False
    assert ost_supported(_fake_definition(Gemma2QModel, "gemma2")) is False

    class _InheritedOnly(LlamaQModel):
        pass

    # A subclass without its own declaration must not inherit the opt-in.
    assert ost_supported(_fake_definition(_InheritedOnly, "llama")) is False
    with pytest.raises(ValueError, match="OSTQuant is not supported"):
        validate_ost_model_support(_fake_definition(_InheritedOnly, "llama"))


def test_ostquant_refuses_a_lazy_checkpoint_shell():
    # LazyTurtle was replaced by `checkpoint_source` (#6473); the guard must
    # follow the rename or it never fires and the user gets the generic
    # meta-parameter error instead of the actionable one.
    owner = SimpleNamespace(
        quantize_config=OstQuantConfig(bits=4),
        checkpoint_source=object(),
        model=torch.nn.Linear(2, 2),
    )
    with pytest.raises(ValueError, match="lazy checkpoint shell"):
        ostquant_ready(owner)
