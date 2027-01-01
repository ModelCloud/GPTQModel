# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from gptqmodel import OffloadConfig
from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.ports.gemma4_assistant.modeling import (
    Gemma4AssistantConfig,
    Gemma4AssistantForCausalLM,
    Gemma4UnifiedAssistantConfig,
    Gemma4UnifiedAssistantForCausalLM,
)


@pytest.mark.parametrize("classes", [(Gemma4AssistantConfig, Gemma4AssistantForCausalLM),
                                    (Gemma4UnifiedAssistantConfig, Gemma4UnifiedAssistantForCausalLM)])
@torch.no_grad()
def test_assistant_checkpoint_and_shared_cache(tmp_path, classes):
    cfg, cls = classes
    config = cfg(backbone_hidden_size=32, use_ordered_embeddings=cls is Gemma4AssistantForCausalLM,
                 num_centroids=4, centroid_intermediate_top_k=2, text_config={
                     "hidden_size": 32, "hidden_size_per_layer_input": 0, "intermediate_size": 64, "vocab_size": 64, "num_hidden_layers": 2,
                     "num_kv_shared_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
                     "head_dim": 8, "global_head_dim": 8, "layer_types": ["sliding_attention", "full_attention"],
                     "rope_parameters": {"sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                                         "full_attention": {"rope_type": "default", "rope_theta": 10000.0}},
                     "enable_moe_block": False, "attention_k_eq_v": False, "sliding_window": 2,
                 })
    model = cls(config).eval()
    assert model.lm_head.weight is model.get_input_embeddings().weight
    wrapper = MODEL_MAP[config.model_type](model=model, quantized=False, quantization=None)
    assert wrapper.extract_layers_node() == ["model.layers"]
    assert {s for s in ("self_attn.q", "self_attn.out", "mlp.up", "mlp.gate", "mlp.down")
            if wrapper.module_plan().find(s).quantize} == {
                "self_attn.q", "self_attn.out", "mlp.up", "mlp.gate", "mlp.down"
            }
    model.save(tmp_path)
    loaded = type(wrapper).loader.load(tmp_path)
    assert loaded.lm_head.weight is loaded.get_input_embeddings().weight
    shared = {kind: tuple(torch.randn(1, 2, 5, 8) for _ in range(2)) for kind in config.text_config.layer_types}
    saved = {kind: tuple(x.clone() for x in values) for kind, values in shared.items()}
    inputs = {"inputs_embeds": torch.randn(1, 1, 64), "position_ids": torch.tensor([[4]]),
              "shared_kv_states": shared, "attention_mask": torch.ones(1, 5)}
    out = model(**inputs)
    actual = loaded(**inputs)
    assert out.logits.shape == (1, 1, 64)
    assert out.last_hidden_state.shape == (1, 1, 32)
    torch.testing.assert_close(actual.logits, out.logits)
    torch.testing.assert_close(shared, saved)
    for cached in shared["sliding_attention"]:
        cached[:, :, :2].fill_(88)
    torch.testing.assert_close(model(**inputs).logits, out.logits)
    with pytest.raises(ValueError, match="does not allocate"):
        model(**inputs, use_cache=True)


@torch.no_grad()
def test_native_gemma_assisted_generation():
    from gptqmodel.models.ports.native.gemma4_unified.configuration_gemma4_unified import Gemma4UnifiedTextConfig
    from gptqmodel.models.ports.native.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedForCausalLM

    common = {
        "hidden_size": 32, "intermediate_size": 64, "vocab_size": 64, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "global_head_dim": 8,
        "layer_types": ["sliding_attention", "full_attention"], "attention_k_eq_v": False,
        "pad_token_id": 0, "eos_token_id": 1,
        "rope_parameters": {"sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                            "full_attention": {"rope_type": "default", "rope_theta": 10000.0}},
    }
    target = Gemma4UnifiedForCausalLM(Gemma4UnifiedTextConfig(**common, num_kv_shared_layers=0)).eval()
    assistant = Gemma4UnifiedAssistantForCausalLM(Gemma4UnifiedAssistantConfig(
        backbone_hidden_size=32, text_config={**common, "num_kv_shared_layers": 2}
    )).eval()
    ids = torch.tensor([[2, 13, 5, 7]])
    opts = {"max_new_tokens": 5, "min_new_tokens": 5, "do_sample": False}
    assert torch.equal(target.generate(ids, **opts), target.generate(ids, assistant_model=assistant, **opts))


@pytest.mark.parametrize("kind", ["gptq", "awq"])
def test_assistant_quantization_roundtrip(tmp_path, kind):
    from gptqmodel import BACKEND, AWQConfig, CalibrationConfig, DtypeConfig, GPTQConfig, GPTQModel, PlacementConfig
    from tests.tiny_tokenizer import write_tiny_tokenizer

    if kind == "gptq":
        cfg, cls, quant = Gemma4AssistantConfig, Gemma4AssistantForCausalLM, GPTQConfig
    else:
        cfg, cls, quant = Gemma4UnifiedAssistantConfig, Gemma4UnifiedAssistantForCausalLM, AWQConfig
    config = cfg(backbone_hidden_size=32, text_config={
        "hidden_size": 32, "hidden_size_per_layer_input": 0, "intermediate_size": 64, "vocab_size": 64,
        "num_hidden_layers": 2, "num_kv_shared_layers": 2, "attention_k_eq_v": False,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "global_head_dim": 8,
        "layer_types": ["sliding_attention", "full_attention"],
        "rope_parameters": {"sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                            "full_attention": {"rope_type": "default", "rope_theta": 10000.0}},
    })
    model = cls(config).eval()
    model.save(tmp_path)
    write_tiny_tokenizer(tmp_path, vocab_size=64)
    quant_config = quant(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False))
    wrapper = GPTQModel.load(str(tmp_path), quantization=quant_config, backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.bfloat16))
    dtype = torch.bfloat16
    shared = {k: tuple(torch.randn(1, 2, 20, 8, dtype=dtype) for _ in range(2))
              for k in config.text_config.layer_types}
    row = {"inputs_embeds": torch.randn(1, 16, 64, dtype=dtype), "position_ids": torch.full((1, 16), 19),
           "shared_kv_states": shared, "attention_mask": torch.ones(1, 20)}
    wrapper.quantize(CalibrationConfig(dataset=[row], batch_size=1, min_length=0), backend=BACKEND.TORCH)
    output = tmp_path / "packed"
    wrapper.save(str(output))
    loaded = GPTQModel.load(str(output), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=dtype))
    assert all(sum(hasattr(mod, "qweight") for mod in layer.modules()) == 5 for layer in loaded.model.model.layers)
    assert loaded.model.generation_config.num_assistant_tokens == 6
    assert torch.isfinite(loaded.model(**row).logits).all()
