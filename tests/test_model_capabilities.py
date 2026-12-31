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
    PlacementConfig,
    SDPAttn,
)
from gptqmodel.capabilities import TRANSFORMS, capabilities_for
from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.loader import _quantized_attn_args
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


def test_attn_validation_uses_versioned_routes():
    caps = GPTQModel.capabilities("gemma2")
    with pytest.raises(ValueError, match="gemma2 does not support sdpa"):
        caps.validate("gemma2", ATTN.SDPA)
    caps.validate("gemma2", ATTN.AUTO)
    assert ATTN.FLEX in caps.attention
    from gptqmodel.models.ports.native.gpt_neo.modeling_gpt_neo import GPT_NEO_ATTN_CLASSES

    neo = GPTQModel.capabilities("gpt_neo")
    assert neo.attention == {ATTN(key) for key in GPT_NEO_ATTN_CLASSES}
    for backend in (ATTN.FLASH3, ATTN.FLASH4):
        with pytest.raises(ValueError, match="does not support"):
            neo.validate("gpt_neo", backend)
    assert GPTQModel.capabilities("hy_v4").attention == {ATTN.EAGER}
    assert ATTN.FLASH4 in GPTQModel.capabilities("cohere2").attention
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
        args = _quantized_attn_args(object, None, torch.device("cpu"), preset)
        assert args == {"attn_implementation": preset.implementation}
    with pytest.raises(ValueError, match="requires CUDA or ROCm"):
        _quantized_attn_args(object, None, torch.device("cpu"), Flash2Attn())


def test_loaded_capabilities_and_cpu_diagnostics():
    wrapper = MODEL_MAP["llama"].__new__(MODEL_MAP["llama"])
    torch.nn.Module.__init__(wrapper)
    wrapper.model = torch.nn.Linear(2, 2)
    wrapper.model.config = SimpleNamespace(model_type="llama", _attn_implementation="paged|sdpa")
    assert wrapper.attn is ATTN.SDPA
    assert wrapper.supports(FEATURE.OMNI)
    assert TRAIT.ROPE in wrapper.traits
    assert ATTN.SDPA in wrapper.available_attn()
    assert "CUDA" in wrapper.explain_attn()[ATTN.FLASH2]


def test_tiny_llama_cpu_load_and_forward(tmp_path):
    from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
    from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM

    from tests.tiny_tokenizer import write_tiny_tokenizer

    config = LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                         num_attention_heads=4, num_key_value_heads=2)
    LlamaForCausalLM(config).save(dst=tmp_path)
    write_tiny_tokenizer(tmp_path, vocab_size=config.vocab_size)
    outputs = []
    with torch.no_grad():
        for request in (EagerAttn(), SDPAttn(), AutoAttn()):
            wrapper = GPTQModel.load(str(tmp_path), placement=PlacementConfig(device="cpu"), attn=request)
            if request.backend is not ATTN.AUTO:
                assert wrapper.attn is request.backend
            outputs.append(wrapper.model(input_ids=torch.tensor([[4, 9, 7]])).logits)
    for output in outputs[1:]:
        torch.testing.assert_close(output, outputs[0], atol=0.005, rtol=0.005)


@pytest.mark.parametrize("backend, capability, dtype, dim, failure", [
    (ATTN.FLASH2, (7, 5), torch.float16, 64, "GPU"),
    (ATTN.FLASH2, (8, 0), torch.float32, 64, "float16"),
    (ATTN.FLASH2, (8, 0), torch.float16, 320, "dimension"),
    (ATTN.FLASH3, (8, 9), torch.float16, 128, "GPU"),
    (ATTN.FLASH3, (9, 0), torch.bfloat16, 128, None),
    (ATTN.FLASH4, (8, 0), torch.float16, 128, "GPU"),
    (ATTN.FLASH4, (12, 1), torch.bfloat16, 64, None),
])
def test_flash_device_constraints(backend, capability, dtype, dim, failure):
    from gptqmodel.models._const import DEVICE
    from gptqmodel.models.attn_support import AttnTarget

    issue = AttnTarget(DEVICE.CUDA, capability, dtype, dim).incompatibility(backend)
    if failure is None:
        assert issue is None
    else:
        assert failure in issue
    if backend != ATTN.FLASH2:
        assert "NVIDIA" in AttnTarget(DEVICE.ROCM, None, dtype, dim).incompatibility(backend)
