# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from importlib import import_module

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM


@pytest.mark.parametrize("model_type", ["moshi", "biogpt", "gpt_neox_japanese", "modernbert-decoder", "ctrl", "openai-gpt", "nanochat", "jais2", "persimmon"])
def test_checkpoint_prefill_cache_and_local_reload(model_type, tmp_path):
    torch.manual_seed(397)
    config = AutoConfig.for_model(
        model_type, ffn_dim=64, vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
        bos_token_id=0, pad_token_id=1, eos_token_id=2, attn_implementation="eager",
    )
    reference = AutoModelForCausalLM.from_config(config).eval()
    if model_type == "openai-gpt":
        with torch.no_grad():
            reference.transformer.h[0].mlp.c_fc.weight.mul_(25)
    if model_type == "gpt_neox_japanese":
        with torch.no_grad():
            reference.gpt_neox_japanese.layers[-1].attention.dense_bias.normal_()
    reference.save_pretrained(tmp_path)
    port = import_module("gptqmodel.models.ports." + model_type.replace("-", "_"))
    local = getattr(port, type(reference).__name__).from_pretrained(tmp_path, attn_implementation="eager")
    # Resolve the released checkpoint names through the same boundary the
    # loader uses, so canonical runtime modules are compared like for like.
    from gptqmodel.models.auto import MODEL_MAP
    from gptqmodel_torch.checkpoint import runtime_checkpoint_key_map

    released = list(reference.state_dict())
    convert = getattr(MODEL_MAP.get(model_type), "checkpoint_key_for_load", None)
    if convert is not None:
        released = [convert(name) for name in released]
    assert set(local.state_dict()) == set(runtime_checkpoint_key_map(local, released).values())
    ids = torch.tensor([[4, 5, 6, 3], [1, 1, 8, 9]])
    mask = ids.ne(1)
    with torch.inference_mode():
        target = reference(ids, attention_mask=mask)
        actual = local(ids, attention_mask=mask)
        torch.testing.assert_close(actual.logits[mask], target.logits[mask], atol=2e-6, rtol=1e-5)
        mask = torch.cat([mask, mask[:, -1:]], dim=-1)
        continuation = ids[:, -1:]
        if model_type == "openai-gpt":
            target = reference(torch.cat([ids, continuation], dim=1), attention_mask=mask)
        else:
            target = reference(continuation, attention_mask=mask, cache=target.cache)
        actual = local(continuation, attention_mask=mask, cache=actual.cache)
        torch.testing.assert_close(actual.logits, target.logits[:, -1:], atol=2e-6, rtol=1e-5)


def test_cpmant_prefix_prefill_and_cached_generation(tmp_path):
    from gptqmodel.models.ports.cpmant import CpmAntForCausalLM
    torch.manual_seed(23)
    config = AutoConfig.for_model("cpmant", hidden_size=32, dim_ff=64, num_attention_heads=4,
                                  dim_head=8, num_hidden_layers=2, vocab_size=48, prompt_length=3)
    reference = AutoModelForCausalLM.from_config(config).eval()
    reference.save_pretrained(tmp_path)
    local = CpmAntForCausalLM.from_pretrained(tmp_path)
    from gptqmodel.models.auto import MODEL_MAP
    from gptqmodel_torch.checkpoint import runtime_checkpoint_key_map

    convert = getattr(MODEL_MAP["cpmant"], "checkpoint_key_for_load", None)
    released = list(reference.state_dict())
    if convert is not None:
        released = [convert(name) for name in released]
    assert set(local.state_dict()) == set(runtime_checkpoint_key_map(local, released).values())
    ids = torch.tensor([[2, 3, 4, 7], [0, 0, 4, 8]])
    with torch.inference_mode():
        target, actual = reference(ids), local(ids)
        torch.testing.assert_close(actual.logits, target.logits, atol=2e-5, rtol=2e-5)
        tokens = torch.cat([ids, ids[:, -1:]], dim=-1)
        target = reference(tokens, cache=target.cache)
        actual = local(tokens, cache=actual.cache)
        torch.testing.assert_close(actual.logits, target.logits, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(local.generate(ids, max_new_tokens=3), reference.generate(ids, max_new_tokens=3))


@pytest.mark.parametrize("key", ["biogpt", "cpmant", "ctrl", "gpt_neox_japanese", "jais2",
                                  "modernbert-decoder", "nanochat", "openai-gpt", "persimmon"])
def test_default_checkpoint_configuration(key):
    expected = AutoConfig.for_model(key)
    module = import_module("gptqmodel.models.ports." + key.replace("-", "_"))
    local = getattr(module, type(expected).__name__)()
    for field, value in expected.to_dict().items():
        if field != "transformers_version":
            assert getattr(local, field, None) == value, field
