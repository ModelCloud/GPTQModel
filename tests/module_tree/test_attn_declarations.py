# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Check declarations against the actual package port, including inherited dispatch."""

import pytest
import torch

from gptqmodel import ATTN, GPTQModel
from gptqmodel.capabilities import FEATURE, capabilities_for
from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.ports.runtime import ALL_ATTN_FUNCTIONS
from tests.module_tree.test_registry_leaf_coverage import CONFIG_OVERRIDES, _auto_config, _definition_for


@pytest.mark.parametrize("model_type", sorted(MODEL_MAP))
def test_declared_backends_resolve_in_package(model_type):
    caps = GPTQModel.capabilities(model_type)
    assert caps.traits
    assert caps.attention_known
    for backend in ATTN:
        if backend is ATTN.AUTO:
            continue
        if backend in caps.attention:
            if backend is not ATTN.EAGER:
                assert callable(ALL_ATTN_FUNCTIONS.get_interface(backend.value, None))
        else:
            with pytest.raises(ValueError, match="does not support"):
                caps.validate(model_type, backend)


# These types need checkpoint-specific metadata. Inspect their concrete port
# classes directly instead of inventing a configuration or skipping a variant.
def _port(model_type):
    if model_type in {"deepseek_v41", "llada2_moe", "minicpmv", "nemotron-nas"}:
        from gptqmodel.models.local import _local_class

        cls = _local_class(MODEL_MAP[model_type].loader.model_class)
        return cls.__new__(cls)
    if model_type == "kimi_k3":
        from gptqmodel.models.ports.kimi_k3.modeling_kimi_k3 import KimiK3ForConditionalGeneration

        return KimiK3ForConditionalGeneration.__new__(KimiK3ForConditionalGeneration)
    if model_type == "marin":
        from gptqmodel.models.ports.native.qwen3.modeling_qwen3 import Qwen3ForCausalLM

        return Qwen3ForCausalLM.__new__(Qwen3ForCausalLM)
    if model_type == "kimi_k2":
        from gptqmodel.models.ports.native.deepseek_v3.modeling_deepseek_v3 import DeepseekV3ForCausalLM

        return DeepseekV3ForCausalLM.__new__(DeepseekV3ForCausalLM)
    if model_type == "sensenova_loop":
        from gptqmodel.models.ports.sensenova_loop.modeling_sensenova_loop import SenseNovaLoopForConditionalGeneration

        return SenseNovaLoopForConditionalGeneration.__new__(SenseNovaLoopForConditionalGeneration)
    if model_type == "xclip":
        from gptqmodel.models.ports.xclip.modeling import XCLIPModel

        return XCLIPModel.__new__(XCLIPModel)
    config = _auto_config(model_type)
    override = CONFIG_OVERRIDES.get(model_type)
    if override is not None:
        config = override(config) or config
    definition = _definition_for(model_type, config)
    with torch.device("meta"):
        return definition.loader.build(config)


@pytest.mark.parametrize("model_type", sorted(MODEL_MAP))
def test_attn_routes_are_accepted_by_the_implementation(model_type):
    from gptqmodel.models.definitions.kimi_linear import KimiLinearNativeQModel

    definition = KimiLinearNativeQModel if model_type == "kimi_linear" else MODEL_MAP[model_type]
    port = _port(model_type)
    caps = capabilities_for(definition, model_type)
    # Port features are an upper bound. Specialized definitions can narrow it,
    # as HY-V4 does for its indexed attention and GPT-Neo does for FA2.
    for backend in caps.attention.intersection({ATTN.FLASH2, ATTN.FLASH3, ATTN.FLASH4}):
        assert FEATURE(backend.value) in port.attn_features
    for backend in caps.attention:
        assert port._check_and_adjust_attn_implementation(backend.value) == backend.value


def test_hrm_text_flash_requires_causal_mask():
    from gptqmodel.models.auto import select_model_definition

    config = _auto_config("hrm_text")
    assert config.prefix_lm
    default = GPTQModel.capabilities("hrm_text")
    assert default.attention == {ATTN.EAGER, ATTN.SDPA, ATTN.FLEX}
    assert GPTQModel.capabilities("hrm_text", config=config) == default
    flash = {ATTN.FLASH2, ATTN.FLASH3, ATTN.FLASH4}
    for backend in flash:
        with pytest.raises(ValueError, match="does not support"):
            default.validate("hrm_text", backend)

    config.prefix_lm = False
    causal = GPTQModel.capabilities("hrm_text", config=config)
    assert causal.attention == default.attention | flash
    definition = select_model_definition("hrm_text", config)
    with torch.device("meta"):
        port = definition.loader.build(config)
    for backend in flash:
        assert port._check_and_adjust_attn_implementation(backend.value) == backend.value
