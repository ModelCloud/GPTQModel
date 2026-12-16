# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Attention-sink exclusion is a per-model default, off unless measured (#6498).

GPTQ on Llama-3.2-1B lost the whole model to the BOS attention sink in layer 0
``down_proj`` (wikitext2 PPL 53.9 vs 15.0 with the BOS token excluded). The
exclusion is not a safe global default (it must not change other models), so
``AttentionSinkConfig.exclude=None`` resolves to the model definition's own
opt-in, and an explicit ``True`` / ``False`` always wins.
"""

from types import SimpleNamespace

import pytest

from gptqmodel.models.base import BaseQModel, resolve_calibration_attention_sinks
from gptqmodel.models.definitions.llama import LlamaQModel
from gptqmodel.models.definitions.qwen2 import Qwen2QModel
from gptqmodel.quantization.config import (
    AttentionSinkConfig,
    AWQConfig,
    CalibrationConfig,
    GPTQConfig,
    QQQConfig,
    RTNConfig,
)


LLAMA3 = SimpleNamespace(rope_parameters={"rope_type": "llama3", "factor": 32.0})
LLAMA2 = SimpleNamespace(rope_parameters={"rope_type": "default"})  # TinyLlama, Llama 2


def _resolved(model_cls, quantize_config, model_config=LLAMA3, **sink):
    calibration = CalibrationConfig(attention_sink=AttentionSinkConfig(**sink))
    return resolve_calibration_attention_sinks(
        model_cls, quantize_config, calibration, model_config
    ).attention_sink.exclude


def test_default_is_deferred_to_the_model():
    assert CalibrationConfig().attention_sink.exclude is None


@pytest.mark.parametrize("value", ["False", 0, 1])
def test_non_bool_values_are_still_rejected(value):
    with pytest.raises(TypeError, match="bool or None"):
        AttentionSinkConfig(exclude=value)


def test_llama3_gptq_excludes_attention_sinks_by_default():
    assert _resolved(LlamaQModel, GPTQConfig(bits=4, group_size=128)) is True
    legacy = SimpleNamespace(rope_scaling={"rope_type": "llama3"})  # pre-v5 attribute name
    assert _resolved(LlamaQModel, GPTQConfig(bits=4, group_size=128), model_config=legacy) is True


@pytest.mark.parametrize("model_config", [LLAMA2, SimpleNamespace(), None], ids=["llama2-rope", "no-rope", "no-config"])
def test_other_llama_checkpoints_keep_attention_sinks(model_config):
    # TinyLlama (Llama 2 architecture) got slightly worse with the exclusion.
    assert _resolved(LlamaQModel, GPTQConfig(bits=4, group_size=128), model_config=model_config) is False


@pytest.mark.parametrize("model_cls", [BaseQModel, Qwen2QModel])
def test_other_models_keep_attention_sinks_by_default(model_cls):
    # Qwen2QModel subclasses LlamaQModel: the opt-in must not be inherited.
    assert issubclass(Qwen2QModel, LlamaQModel)
    assert _resolved(model_cls, GPTQConfig(bits=4, group_size=128)) is False


def test_llama3_qqq_excludes_attention_sinks_by_default():
    # QQQ builds the same GPTQ-style Hessian and has no group-aware ordering, so
    # the Llama 3 BOS sink wrecks it even harder than GPTQ: Llama-3.2-1B QQQ4
    # g128, 128 C4 rows, wikitext2 (2048-token windows) PPL 1105 with the BOS
    # kept vs 11.5 with it excluded (fp16 9.75).
    assert _resolved(LlamaQModel, QQQConfig(bits=4, group_size=128)) is True


@pytest.mark.parametrize("model_config", [LLAMA2, SimpleNamespace(), None], ids=["llama2-rope", "no-rope", "no-config"])
def test_other_llama_checkpoints_keep_attention_sinks_for_qqq(model_config):
    assert _resolved(LlamaQModel, QQQConfig(bits=4, group_size=128), model_config=model_config) is False


def test_llama_default_applies_only_to_the_measured_method():
    assert _resolved(LlamaQModel, AWQConfig(bits=4, group_size=128)) is False


def test_weight_only_runs_resolve_to_false():
    assert _resolved(LlamaQModel, RTNConfig(bits=4, group_size=128)) is False


@pytest.mark.parametrize("explicit", [True, False])
def test_an_explicit_value_always_wins(explicit):
    assert _resolved(LlamaQModel, GPTQConfig(bits=4, group_size=128), exclude=explicit) is explicit
    assert _resolved(Qwen2QModel, GPTQConfig(bits=4, group_size=128), exclude=explicit) is explicit
