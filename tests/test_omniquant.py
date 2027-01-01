# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""OmniQuant configuration, registration, and model-support gates."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from gptqmodel import OffloadConfig
from gptqmodel._quant_methods import EXPORTED_QUANT_METHOD_NAMES
from gptqmodel.looper.gptq_checkpoint import validate_checkpoint_support
from gptqmodel.looper.omniquant_processor import OmniQuantProcessor
from gptqmodel.models.base import (
    OMNI_SUPPORTED_MODEL_TYPES,
    omni_supported,
    validate_omni_model_support,
)
from gptqmodel.models.definitions.gemma2 import Gemma2QModel
from gptqmodel.models.definitions.llama import LlamaQModel
from gptqmodel.models.definitions.qwen2 import Qwen2QModel
from gptqmodel.models.quantization_run_plan import (
    ProcessorStep,
    QuantizationRunPlan,
    processor_class,
)
from gptqmodel.quantization.config import (
    FORMAT,
    METHOD,
    METHOD_SUPPORTED_BITS,
    QUANT_METHOD_FORMAT_MAPPING,
    GPTAQConfig,
    GSQConfig,
    GSQTrainingConfig,
    OmniQuantConfig,
    QuantizeConfig,
    SmootherConfig,
)
from gptqmodel.utils.packing import _normalize_method


def _fake_definition(cls, model_type):
    instance = object.__new__(cls)
    instance.model = SimpleNamespace(config=SimpleNamespace(model_type=model_type))
    return instance


def test_omniquant_method_metadata_and_export():
    assert METHOD.OMNIQUANT.value == "omniquant"
    assert METHOD_SUPPORTED_BITS[METHOD.OMNIQUANT] == (2, 3, 4, 5, 6, 7, 8)
    assert QUANT_METHOD_FORMAT_MAPPING[METHOD.OMNIQUANT] == {
        FORMAT.GPTQ,
        FORMAT.GPTQ_V2,
        FORMAT.GPTQ_P,
        FORMAT.MARLIN,
        FORMAT.BITBLAS,
    }
    assert EXPORTED_QUANT_METHOD_NAMES["omniquant"] == "gptq"
    assert _normalize_method("omniquant") == METHOD.GPTQ


def test_omniquant_config_defaults():
    config = OmniQuantConfig()
    assert config.method is METHOD.OMNIQUANT
    assert config.format is FORMAT.GPTQ
    assert config.export_quant_method() is METHOD.GPTQ
    assert config.bits == 4
    assert config.group_size == 128
    assert config.desc_act is False
    assert config.sym is False
    assert config.lm_head is False
    assert config.lwc is True
    assert config.let is False
    assert config.epochs == 20
    assert config.lwc_lr == pytest.approx(1e-2)
    assert config.let_lr == pytest.approx(1e-2)
    assert config.alpha == pytest.approx(0.5)
    assert config.weight_decay == pytest.approx(0.0)
    assert config.offload.enabled is False


def test_omniquant_factory_and_serialization_roundtrip():
    config = QuantizeConfig(
        method="omniquant",
        bits=4,
        group_size=32,
        lwc=False,
        let=True,
        epochs=3,
        lwc_lr=0.004,
        let_lr=0.007,
        alpha=0.4,
        weight_decay=0.01,
    )
    assert isinstance(config, OmniQuantConfig)
    payload = config.to_dict()
    assert payload["method"] == METHOD.OMNIQUANT
    assert payload["quant_method"] == "gptq"
    assert payload["format"] == FORMAT.GPTQ
    meta = payload["meta"]
    assert meta["lwc"] is False
    assert meta["let"] is True
    assert meta["epochs"] == 3
    assert meta["lwc_lr"] == pytest.approx(0.004)
    assert meta["let_lr"] == pytest.approx(0.007)
    assert meta["alpha"] == pytest.approx(0.4)
    assert meta["weight_decay"] == pytest.approx(0.01)

    restored = QuantizeConfig.from_quant_config(payload)
    assert isinstance(restored, OmniQuantConfig)
    assert restored.method is METHOD.OMNIQUANT
    assert restored.bits == 4
    assert restored.group_size == 32
    assert restored.lwc is False
    assert restored.let is True
    assert restored.epochs == 3
    assert restored.lwc_lr == pytest.approx(0.004)
    assert restored.let_lr == pytest.approx(0.007)
    assert restored.alpha == pytest.approx(0.4)
    assert restored.weight_decay == pytest.approx(0.01)


@pytest.mark.parametrize("bits", [5, 6, 7])
def test_omniquant_5_6_7_bit_selects_planar_layout(bits):
    assert OmniQuantConfig(bits=bits).format is FORMAT.GPTQ_P


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sym": True},
        {"desc_act": True},
        {"lm_head": True},
        {"activation": "w4a8"},
        {"rotation": "hadamard"},
        {"preprocessors": [SmootherConfig()]},
        {"smoother": SmootherConfig()},
        {"gptaq": GPTAQConfig()},
        {"gsq": GSQConfig(enabled=True)},
        {"gsq_training": GSQTrainingConfig(enabled=True)},
        {"mock_quantization": True},
        {"mse": 2.4},
        {"static_groups": True},
        {"act_group_aware": True},
        {"dynamic": {"-:q_proj": {"bits": 4}}},
        {"dynamic": {"q_proj": {"bits": 4, "group_size": 32}}},
        {"p2p": {"group": "g"}},
        {"epochs": -1},
        {"epochs": 0},
        {"epochs": 2, "lwc": False, "let": False},
        {"lwc_lr": 0.0},
        {"let_lr": -1.0},
        {"alpha": 1.1},
        {"weight_decay": -0.1},
        {"group_size": 0},
        {"group_size": -2},
        {"bits": 1},
        {"bits": 9},
        {"bits": 4.0},
        {"bits": True},
    ],
)
def test_omniquant_rejects_incompatible_options(kwargs):
    with pytest.raises((TypeError, ValueError, NotImplementedError)):
        OmniQuantConfig(**kwargs)


def test_omniquant_dynamic_overrides_only_bits():
    config = OmniQuantConfig(dynamic={"+:.*down.*": {"bits": 3}})
    assert config.dynamic["+:.*down.*"]["bits"] == 3
    with pytest.raises(ValueError):
        OmniQuantConfig(dynamic={"+:.*down.*": {"group_size": 64}})


def test_omniquant_zero_epochs_requires_disabled_learning():
    config = OmniQuantConfig(epochs=0, lwc=False, let=False)
    assert config.epochs == 0
    assert config.lwc is False
    assert config.let is False
    with pytest.raises(ValueError, match="epochs"):
        OmniQuantConfig(epochs=0, lwc=True, let=False)


def test_omniquant_disables_offload_to_disk():
    config = OmniQuantConfig(offload=OffloadConfig(enabled=True))
    assert config.offload.enabled is False


def test_omniquant_run_plan_and_processor_registration():
    plan = QuantizationRunPlan.build(
        OmniQuantConfig(bits=4, group_size=32),
        format_code=FORMAT.GPTQ,
        pack_backend=None,
        loop_backend=None,
        batch_size=1,
        needs_lora=False,
    )
    assert plan.method is METHOD.OMNIQUANT
    assert plan.export_method is METHOD.GPTQ
    assert plan.processors == (ProcessorStep.OMNIQUANT,)
    assert plan.describe()["checkpoint_supported"] is False
    assert processor_class(ProcessorStep.OMNIQUANT) is OmniQuantProcessor
    assert OmniQuantProcessor.method is METHOD.OMNIQUANT
    assert OmniQuantProcessor.format is FORMAT.GPTQ
    assert OmniQuantProcessor.name() == "omniquant"


def test_omniquant_checkpoint_preflight_rejects_resume():
    owner = SimpleNamespace(
        model=SimpleNamespace(config=SimpleNamespace(model_type="llama")),
        quantize_config=OmniQuantConfig(),
    )
    with pytest.raises(NotImplementedError, match="OmniQuant.*checkpoint"):
        validate_checkpoint_support(owner)


def test_omniquant_support_gate_is_per_model_type():
    assert OMNI_SUPPORTED_MODEL_TYPES == frozenset({"llama", "qwen2"})
    assert LlamaQModel.__dict__["supports_omni"] == frozenset({"llama"})
    assert Qwen2QModel.__dict__["supports_omni"] == frozenset({"qwen2"})

    assert omni_supported(_fake_definition(LlamaQModel, "llama")) is True
    assert omni_supported(_fake_definition(Qwen2QModel, "qwen2")) is True
    assert omni_supported(_fake_definition(LlamaQModel, "mistral")) is False
    assert omni_supported(_fake_definition(Gemma2QModel, "gemma2")) is False

    class _InheritedOnly(LlamaQModel):
        pass

    assert omni_supported(_fake_definition(_InheritedOnly, "llama")) is False
    with pytest.raises(ValueError, match="OmniQuant is not supported"):
        validate_omni_model_support(_fake_definition(_InheritedOnly, "llama"))
