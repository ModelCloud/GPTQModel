# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from gptqmodel import (
    ATTN,
    FEATURE,
    TRAIT,
    AttnConfig,
    AutoAttn,
    EagerAttn,
    Flash2Attn,
    Flash3Attn,
    Flash4Attn,
    FlexAttn,
    GPTQModel,
    SDPAttn,
)
from gptqmodel.capabilities import TRANSFORMS, capabilities_for
from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.loader import _quantized_attention_args
from scripts.model_capabilities import DOC, markdown


def test_inventory_matches_declarations():
    assert DOC.read_text() == markdown()
    assert GPTQModel.list_models() == list(MODEL_MAP)
    for feature in TRANSFORMS:
        assert set(GPTQModel.list_models(supports={feature})) == {"llama", "qwen2"}
    assert "qwen3_moe" in GPTQModel.list_models(traits={TRAIT.MOE}, supports={FEATURE.ATTN_SDPA})
    assert not GPTQModel.capabilities("mamba").attention


def test_aliases_and_subclasses_are_scoped():
    assert MODEL_MAP["llama"] is MODEL_MAP["mistral"]
    assert GPTQModel.supports("LLaMa", FEATURE.ROTATION)
    assert not GPTQModel.supports("mistral", FEATURE.ROTATION)
    assert not GPTQModel.supports("qwen3", FEATURE.ROTATION)
    assert GPTQModel.capabilities("longllama").attention == {ATTN.EAGER}

    class Child(MODEL_MAP["llama"]):
        pass

    assert not capabilities_for(Child, "llama").supports


def test_attention_validation_separates_conditional_and_declared():
    caps = GPTQModel.capabilities("gemma2")
    with pytest.raises(ValueError, match="gemma2 does not support sdpa"):
        caps.validate("gemma2", ATTN.SDPA)
    caps.validate("gemma2", ATTN.AUTO)
    assert ATTN.FLEX in caps.attention
    conditional = GPTQModel.capabilities("cohere2")
    assert ATTN.FLASH4 not in conditional.attention
    assert conditional.permits(ATTN.FLASH4)
    with pytest.raises(ValueError):
        AttnConfig("typo")


@pytest.mark.parametrize("preset, backend", [
    (AutoAttn, ATTN.AUTO), (Flash3Attn, ATTN.FLASH3), (Flash4Attn, ATTN.FLASH4), (FlexAttn, ATTN.FLEX),
])
def test_presets(preset, backend):
    assert preset().backend is backend
    assert preset().implementation == backend.value


def test_quantized_cpu_explicit_attention_bypasses_auto_flash_gate():
    for preset in (EagerAttn(), SDPAttn(), FlexAttn()):
        args = _quantized_attention_args(object, None, torch.device("cpu"), preset)
        assert args == {"attn_implementation": preset.implementation}
    with pytest.raises(ValueError, match="requires CUDA or ROCm"):
        _quantized_attention_args(object, None, torch.device("cpu"), Flash2Attn())


def test_loaded_capabilities_and_cpu_diagnostics():
    wrapper = MODEL_MAP["llama"].__new__(MODEL_MAP["llama"])
    torch.nn.Module.__init__(wrapper)
    wrapper.model = torch.nn.Linear(2, 2)
    wrapper.model.config = SimpleNamespace(model_type="llama", _attn_implementation="paged|sdpa")
    assert wrapper.attn is ATTN.SDPA
    assert wrapper.supports(FEATURE.OMNI)
    assert TRAIT.ROPE in wrapper.traits
    assert ATTN.SDPA in wrapper.available_attention()
    assert "CUDA" in wrapper.explain_attention()[ATTN.FLASH2]


def test_tiny_llama_cpu_load_and_forward(tmp_path):
    from transformers import LlamaConfig, LlamaForCausalLM

    from tests.tiny_tokenizer import write_tiny_tokenizer

    config = LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                         num_attention_heads=4, num_key_value_heads=2)
    LlamaForCausalLM(config).save_pretrained(tmp_path)
    write_tiny_tokenizer(tmp_path, vocab_size=config.vocab_size)
    outputs = []
    with torch.no_grad():
        for request in (EagerAttn(), SDPAttn(), AutoAttn()):
            wrapper = GPTQModel.load(str(tmp_path), device="cpu", attn=request)
            if request.backend is not ATTN.AUTO:
                assert wrapper.attn is request.backend
            outputs.append(wrapper.model(input_ids=torch.tensor([[4, 9, 7]])).logits)
    for output in outputs[1:]:
        torch.testing.assert_close(output, outputs[0], atol=0.005, rtol=0.005)
