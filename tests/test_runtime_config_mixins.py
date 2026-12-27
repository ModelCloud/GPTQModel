# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Parity tests for the package-owned configuration mixins."""

from __future__ import annotations

import copy

import pytest
import transformers
from transformers import PreTrainedConfig as FrameworkConfig
from transformers.integrations.heterogeneity.configuration_utils import (
    AmbiguousGlobalPerLayerAttributeError as FrameworkAmbiguousError,
)
from transformers.integrations.heterogeneity.configuration_utils import (
    HeterogeneousConfigMixin as FrameworkHeterogeneousConfigMixin,
)
from transformers.modeling_rope_utils import RotaryEmbeddingConfigMixin as FrameworkRotaryEmbeddingConfigMixin

from gptqmodel.models.ports.runtime import (
    AmbiguousGlobalPerLayerAttributeError,
    HeterogeneousConfigMixin,
    RotaryEmbeddingConfigMixin,
    rope_config_validation,
)


class _FrameworkRope(FrameworkRotaryEmbeddingConfigMixin):
    is_heterogeneous = False


class _PackageRope(RotaryEmbeddingConfigMixin):
    is_heterogeneous = False


def _rope_config(config_cls, **kwargs):
    config = config_cls()
    config.rope_parameters = kwargs.pop("rope_parameters", {})
    config.max_position_embeddings = kwargs.pop("max_position_embeddings", 2048)
    config.hidden_size = kwargs.pop("hidden_size", 64)
    config.num_attention_heads = kwargs.pop("num_attention_heads", 4)
    config.head_dim = kwargs.pop("head_dim", 16)
    config.ignore_keys_at_rope_validation = kwargs.pop("ignore_keys_at_rope_validation", set())
    for key, value in kwargs.items():
        setattr(config, key, value)
    return config


@pytest.mark.parametrize(
    "rope_parameters",
    [
        {"rope_type": "default", "rope_theta": 10_000.0},
        {"rope_type": "linear", "factor": 2.0, "rope_theta": 10_000.0},
        {"rope_type": "dynamic", "factor": 2.0, "rope_theta": 10_000.0},
        {
            "rope_type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 512,
            "rope_theta": 10_000.0,
        },
        {
            "rope_type": "longrope",
            "short_factor": [1.0] * 8,
            "long_factor": [1.0] * 8,
            "original_max_position_embeddings": 512,
            "rope_theta": 10_000.0,
        },
        {
            "rope_type": "llama3",
            "factor": 8.0,
            "original_max_position_embeddings": 512,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "rope_theta": 500_000.0,
        },
        {
            "rope_type": "proportional",
            "rope_theta": 10_000.0,
            "partial_rotary_factor": 0.5,
        },
        {"rope_type": "default", "rope_theta": 10_000.0, "partial_rotary_factor": 0.5},
    ],
)
def test_standardize_and_validate_rope_match_framework(rope_parameters):
    framework = _rope_config(_FrameworkRope, rope_parameters=copy.deepcopy(rope_parameters))
    package = _rope_config(_PackageRope, rope_parameters=copy.deepcopy(rope_parameters))

    framework.standardize_rope_params()
    package.standardize_rope_params()
    assert package.rope_parameters == framework.rope_parameters

    framework.validate_rope()
    package.validate_rope()


def test_convert_rope_params_to_dict_matches_framework():
    kwargs = {"rope_theta": 1234.0, "partial_rotary_factor": 0.5}
    framework = _rope_config(
        _FrameworkRope, rope_parameters={"rope_type": "linear", "factor": 2.0}
    )
    package = _rope_config(
        _PackageRope, rope_parameters={"rope_type": "linear", "factor": 2.0}
    )
    remaining_framework = framework.convert_rope_params_to_dict(**dict(kwargs))
    remaining_package = package.convert_rope_params_to_dict(**dict(kwargs))
    assert remaining_package == remaining_framework
    assert package.rope_parameters == framework.rope_parameters
    assert package.ignore_keys_at_rope_validation == framework.ignore_keys_at_rope_validation


def test_nested_rope_parameters_match_framework():
    rope_parameters = {
        "full_attention": {"rope_type": "yarn", "factor": 2.0, "original_max_position_embeddings": 512, "rope_theta": 10000.0},
        "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
    }
    framework = _rope_config(
        _FrameworkRope,
        rope_parameters=copy.deepcopy(rope_parameters),
        layer_types=["full_attention", "sliding_attention"],
    )
    package = _rope_config(
        _PackageRope,
        rope_parameters=copy.deepcopy(rope_parameters),
        layer_types=["full_attention", "sliding_attention"],
    )
    framework.standardize_rope_params()
    package.standardize_rope_params()
    assert package.rope_parameters == framework.rope_parameters
    framework.validate_rope()
    package.validate_rope()


def test_rope_validation_errors_match_framework():
    # Missing required key for a scaled rope type.
    for mixin in (FrameworkRotaryEmbeddingConfigMixin, RotaryEmbeddingConfigMixin):
        with pytest.raises(KeyError) as exc_info:
            mixin()._validate_yarn_rope_parameters(
                {"rope_type": "yarn", "factor": 2.0},
            )
        assert "original_max_position_embeddings" in str(exc_info.value)

    for config_cls in (_FrameworkRope, _PackageRope):
        config = _rope_config(
            config_cls,
            rope_parameters={"rope_type": "linear", "rope_theta": 10000.0},
        )
        config.standardize_rope_params()
        with pytest.raises(KeyError) as exc_info:
            config.validate_rope()
        assert "factor" in str(exc_info.value)

    # Odd full head_dim is rejected.
    for config_cls in (_FrameworkRope, _PackageRope):
        config = _rope_config(
            config_cls,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
            head_dim=5,
        )
        config.standardize_rope_params()
        with pytest.raises(ValueError, match="even rotary dimension"):
            config.validate_rope()


def test_check_received_keys_matches_framework():
    cases = [
        ({"rope_type"}, {"rope_type"}, set()),
        ({"type"}, {"rope_type"}, set()),
        ({"rope_type", "factor"}, {"rope_type", "factor"}, {"rope_theta"}),
        ({"rope_type", "unexpected"}, {"rope_type"}, set()),
    ]
    for received, required, optional in cases:
        for mixin in (FrameworkRotaryEmbeddingConfigMixin, RotaryEmbeddingConfigMixin):
            try:
                mixin._check_received_keys("test", set(received), set(required), set(optional))
                outcome = None
            except Exception as exc:  # noqa: BLE001 - compare exception type/message
                outcome = (type(exc), str(exc))
            if mixin is FrameworkRotaryEmbeddingConfigMixin:
                expected = outcome
            else:
                assert outcome == expected


def test_rope_config_validation_warns_and_standardizes():
    config = _rope_config(_PackageRope, rope_parameters={"rope_type": "linear", "factor": 2.0}, rope_theta=10000.0)
    with pytest.warns(FutureWarning):
        rope_config_validation(config)
    assert config.rope_parameters["rope_theta"] == 10000.0


class _PackageHeterogeneousConfig(HeterogeneousConfigMixin):
    attribute_map = {}

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

    def to_dict(self):
        output = copy.deepcopy(self.__dict__)
        self._update_heterogeneous_to_dict_output(output)
        return output


def _framework_hetero_config(**kwargs):
    return FrameworkConfig(**kwargs)


def _package_hetero_config(**kwargs):
    return _PackageHeterogeneousConfig(**kwargs)


@pytest.mark.parametrize("factory,ambiguous", [
    (_framework_hetero_config, FrameworkAmbiguousError),
    (_package_hetero_config, AmbiguousGlobalPerLayerAttributeError),
])
def test_heterogeneous_config_per_layer_behavior(factory, ambiguous):
    config = factory(
        num_hidden_layers=4,
        hidden_size=16,
        num_attention_heads=2,
        sliding_window=32,
    )
    config.per_layer_config = {1: {"hidden_size": 32}, 3: {"skip": ["mlp"]}}
    assert config.is_heterogeneous is True
    assert config.per_layer_attributes == {"hidden_size"}
    assert config.per_layer_config[0].hidden_size == 16
    assert config.per_layer_config[1].hidden_size == 32
    assert config.per_layer_config[1].skip == []
    assert config.per_layer_config[3].skip == ["mlp"]
    assert [layer.hidden_size for layer in config.per_layer_config[:2]] == [16, 32]

    with pytest.raises(ambiguous):
        config.hidden_size

    config.allow_global_per_layer_attribute_access = True
    assert config.hidden_size == 16
    assert config.allow_global_per_layer_attribute_access is True

    serialized = config.to_dict()["per_layer_config"]
    assert serialized == {"1": {"hidden_size": 32}, "3": {"skip": ["mlp"]}}


def test_heterogeneous_config_serializes_explicit_per_layer_config():
    config = _package_hetero_config(
        num_hidden_layers=2,
        hidden_size=16,
        num_attention_heads=2,
    )
    config.per_layer_config = {1: {"hidden_size": 32}}
    config.serialize_explicit_per_layer_config = True
    serialized = config.to_dict()["per_layer_config"]
    assert serialized == {"0": {"hidden_size": 16}, "1": {"hidden_size": 32}}


@pytest.mark.parametrize(
    "bad_config, error",
    [
        ({"num_hidden_layers": 2, "hidden_size": 16, "num_attention_heads": 2, "per_layer_config": {2: {"hidden_size": 32}}}, ValueError),
        ({"num_hidden_layers": 2, "hidden_size": 16, "num_attention_heads": 2, "sliding_window": 8, "attention_chunk_size": 8}, ValueError),
    ],
)
def test_heterogeneous_config_validation_errors(bad_config, error):
    per_layer_config = bad_config.pop("per_layer_config", None)
    config = _package_hetero_config(**bad_config)
    if per_layer_config is None:
        with pytest.raises(error):
            config.per_layer_config = {0: {"hidden_size": 32}}
    else:
        with pytest.raises(error):
            config.per_layer_config = per_layer_config


def test_package_mixins_are_not_framework_classes():
    assert RotaryEmbeddingConfigMixin is not FrameworkRotaryEmbeddingConfigMixin
    assert HeterogeneousConfigMixin is not FrameworkHeterogeneousConfigMixin
    assert issubclass(transformers.PretrainedConfig, FrameworkHeterogeneousConfigMixin)
