# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch
from native_parity_naming import align_state
from transformers import AutoConfig, AutoModelForCausalLM

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.ports.language_variants import InternLM3Config, SarvamMLAConfig


VARIANTS = ("internlm3", "iquestcoder", "param2moe", "sarvam_moe", "sarvam_mla")


def tiny_config(family):
    config = {"vocab_size": 64, "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 2,
                  "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "pad_token_id": 0}
    if family in ("param2moe", "sarvam_moe", "sarvam_mla"):
        config.update(num_experts=4, num_shared_experts=1, num_experts_per_tok=2, moe_intermediate_size=16)
    if family == "sarvam_mla":
        config.update(num_key_value_heads=4, qk_nope_head_dim=4, qk_rope_head_dim=4, v_head_dim=8, kv_lora_rank=8)
    return AutoConfig.for_model(family, **config)


@pytest.mark.parametrize("family", VARIANTS)
def test_release_defaults_and_cached_generation_from_saved_weights(family, tmp_path):
    loader = MODEL_MAP[family].loader
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"model_type": family}))
    defaults = loader.load_config(tmp_path)
    for key, value in AutoConfig.for_model(family).to_dict().items():
        assert defaults.to_dict().get(key) == value, key

    native_config = tiny_config(family)
    torch.manual_seed(55)
    oracle = AutoModelForCausalLM.from_config(native_config, attn_implementation="eager").eval()
    oracle.save_pretrained(tmp_path)
    saved = json.loads(path.read_text())
    saved["auto_map"] = {"AutoModelForCausalLM": "foreign.Model"}
    path.write_text(json.dumps(saved))
    model = loader.from_pretrained(tmp_path, attn_implementation="eager").eval()
    assert model.config.model_type == family
    assert type(model).__module__.startswith("gptqmodel.models.ports.")
    pairs, missing, unexpected = align_state(oracle.state_dict(), model.state_dict())
    assert not missing and not unexpected
    for source, target in pairs.items():
        torch.testing.assert_close(model.state_dict()[target], oracle.state_dict()[source], rtol=0, atol=0)
    tokens = torch.tensor([[5, 7, 3, 9]])
    with torch.inference_mode():
        reference = oracle(tokens).logits
        torch.testing.assert_close(model(tokens).logits, reference, atol=0, rtol=0)
        prompt = model(tokens[:, :-1], use_cache=True)
        torch.testing.assert_close(model(tokens[:, -1:], cache=prompt.cache).logits, reference[:, -1:], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(model.generate(tokens, max_new_tokens=2), oracle.generate(tokens, max_new_tokens=2))
    model.save_pretrained(tmp_path / "roundtrip")
    restored = loader.from_pretrained(tmp_path / "roundtrip", attn_implementation="eager").eval()
    with torch.inference_mode():
        torch.testing.assert_close(restored(tokens).logits, reference, atol=0, rtol=0)


def test_release_field_meanings():
    assert InternLM3Config(qkv_bias=True, bias=True).attention_bias
    with pytest.raises(ValueError, match="bias"):
        InternLM3Config(qkv_bias=True)
    config = SarvamMLAConfig(head_dim=576, qk_rope_head_dim=64, rope_scaling={
        "type": "deepseek_yarn", "factor": 40.0, "original_max_position_embeddings": 4096,
    })
    assert config.head_dim == 64
    assert config.rope_parameters["rope_type"] == "yarn"
