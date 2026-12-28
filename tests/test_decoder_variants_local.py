# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from native_parity_naming import align_state
from transformers import AutoConfig, AutoModelForCausalLM

from gptqmodel.models.ports.decoder_variants import configuration, modeling


CASES = [
    ("arcee", "Arcee", {}),
    ("nemotron", "Nemotron", {}),
    (
        "hyperclovax",
        "HyperCLOVAX",
        {"attention_multiplier": 0.3, "embedding_multiplier": 2.5, "residual_multiplier": 0.7, "logits_scaling": 1.5},
    ),
    ("vaultgemma", "VaultGemma", {"sliding_window": 3, "query_pre_attn_scalar": 8}),
    ("ministral", "Ministral", {"sliding_window": 3, "layer_types": ["sliding_attention", "full_attention"]}),
    (
        "youtu",
        "Youtu",
        {
            "num_key_value_heads": 4,
            "q_lora_rank": 16,
            "kv_lora_rank": 16,
            "qk_rope_head_dim": 8,
            "qk_nope_head_dim": 8,
            "v_head_dim": 8,
        },
    ),
    (
        "axk1",
        "AXK1",
        {
            "num_key_value_heads": 4,
            "q_lora_rank": 16,
            "kv_lora_rank": 16,
            "qk_rope_head_dim": 8,
            "qk_nope_head_dim": 8,
            "v_head_dim": 8,
            "n_routed_experts": 4,
            "n_group": 1,
            "topk_group": 1,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 16,
            "mlp_layer_types": ["sparse", "dense"],
        },
    ),
    (
        "kolibri1",
        "Kolibri1",
        {
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 16,
            "shared_expert_intermediate_size": 16,
            "layer_types": ["sliding_attention", "full_attention"],
            "sliding_window": 3,
        },
    ),
]


@pytest.mark.parametrize(("model_type", "prefix", "specific"), CASES)
def test_checkpoint_logits_and_cached_generation(model_type, prefix, specific):
    common = {
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "attn_implementation": "eager",
    }
    kwargs = common | specific
    if model_type != "nemotron":
        kwargs["rms_norm_eps"] = 2e-4
    torch.manual_seed(793)
    reference = AutoModelForCausalLM.from_config(AutoConfig.for_model(model_type, **kwargs)).eval()
    # Unequal learned norm weights distinguish normalizing an individual branch
    # from normalizing the sum of the shared and routed outputs.
    with torch.no_grad():
        for name, weight in reference.named_parameters():
            if "norm" in name and name.endswith("weight"):
                weight.add_(torch.linspace(-0.2, 0.2, weight.numel()).view_as(weight))
    config = getattr(configuration, prefix + "Config")(**kwargs)
    port = getattr(modeling, prefix + "ForCausalLM")(config).eval()
    reference_state = reference.state_dict()
    pairs, missing, unexpected = align_state(reference_state, port.state_dict())
    assert not missing and not unexpected, f"{prefix}: missing={missing} unexpected={unexpected}"
    port.load_state_dict(
        {target: reference_state[source] for source, target in pairs.items()},
        strict=True,
    )
    ids = torch.tensor([[1, 3, 7, 9, 4, 15]])
    with torch.inference_mode():
        embeddings = reference.get_input_embeddings()(ids)
        torch.testing.assert_close(
            port(inputs_embeds=embeddings).logits, reference(inputs_embeds=embeddings).logits, atol=1e-5, rtol=1e-5
        )
        capture = {"output_router_logits": True} if model_type in ("axk1", "kolibri1") else {}
        expected = reference(
            ids, use_cache=True, output_hidden_states=True, output_attentions=True, labels=ids, **capture
        )
        actual = port(ids, use_cache=True, output_hidden_states=True, output_attentions=True, labels=ids, **capture)
        assert type(actual).__name__ == type(expected).__name__
        if capture:
            assert len(actual.router_logits) == len(expected.router_logits)
            for state, target in zip(actual.router_logits, expected.router_logits):
                torch.testing.assert_close(state, target, atol=1e-5, rtol=1e-5)
        assert len(actual.attentions) == len(expected.attentions)
        for state, target in zip(actual.attentions, expected.attentions):
            torch.testing.assert_close(state, target, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(actual.loss, expected.loss)
        assert len(actual.hidden_states) == len(expected.hidden_states)
        for state, target in zip(actual.hidden_states, expected.hidden_states):
            torch.testing.assert_close(state, target, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(actual.logits, expected.logits, atol=1e-5, rtol=1e-5)
        next_id = expected.logits[:, -1:].argmax(-1)
        expected_next = reference(next_id, cache=expected.cache)
        actual_next = port(next_id, cache=actual.cache)
        torch.testing.assert_close(actual_next.logits, expected_next.logits, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("schedule", [None, ["sliding_attention", "sliding_attention"]])
def test_regular_mistral_keeps_its_registered_loader(schedule, tmp_path):
    from gptqmodel.models.auto import MODEL_MAP
    from gptqmodel.models.local import local_model_loader_for_config
    from gptqmodel.utils.loading import load_model_config

    config = AutoConfig.for_model("mistral", num_hidden_layers=2)
    if schedule is not None:
        config.layer_types = schedule
    config.save_pretrained(tmp_path)
    assert local_model_loader_for_config(config.to_dict()) is MODEL_MAP["mistral"].loader
    assert load_model_config(tmp_path).model_type == "mistral"
