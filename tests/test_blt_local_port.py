# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json

import pytest
import torch
from native_parity_naming import align_state, load_oracle_state
from transformers import BltConfig as ReferenceConfig
from transformers import BltForCausalLM as Reference

from gptqmodel.models.ports.blt import BltConfig, BltForCausalLM


_BLT_ALIASES = {"q_proj": "q", "k_proj": "k", "v_proj": "v", "o_proj": "out"}


def tiny():
    base = {
        "hidden_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "intermediate_size": 32,
        "vocab_size": 260,
        "head_dim": 4,
        "max_position_embeddings": 64,
    }
    return {
        "vocab_size": 260,
        "local_attention_window_len": 3,
        "patch_size": 3,
        "encoder_hash_byte_group_nb_functions": 2,
        "encoder_hash_byte_group_size": [2, 3],
        "encoder_hash_byte_group_vocab": 113,
        "attn_implementation": "eager",
        "encoder_config": base | {"hidden_size_global": 32, "sliding_window": 3},
        "decoder_config": base | {"hidden_size_global": 32},
        "global_config": base | {"hidden_size": 32, "head_dim": 8},
        "patcher_config": base | {"sliding_window": 3},
    }


@pytest.mark.parametrize("patches", [None, torch.tensor([[1, 3, 2, 2]])])
def test_explicit_and_entropy_patched_logits(patches):
    torch.manual_seed(19)
    reference = Reference(ReferenceConfig(**tiny())).eval()
    port = BltForCausalLM(BltConfig(**tiny())).eval()
    load_oracle_state(port, reference.state_dict(), aliases=_BLT_ALIASES)
    ids = torch.tensor([[7, 9, 2, 11, 4, 19, 22, 5]])
    with torch.inference_mode():
        expected = reference(ids, patch_lengths=patches, use_cache=False).logits
        actual = port(ids, patch_lengths=patches, use_cache=False).logits
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_masked_batched_byte_sequences_cross_attention_and_generation():
    attrs = tiny()
    attrs["encoder_config"]["cross_attn_all_layers"] = True
    attrs["decoder_config"]["cross_attn_all_layers"] = False
    attrs["global_config"]["hidden_size"] = 48
    attrs["global_config"]["head_dim"] = 12
    attrs["global_config"]["encoder_cross_output_size"] = 32
    attrs["decoder_config"]["hidden_size_global"] = 48
    torch.manual_seed(53)
    ref = Reference(ReferenceConfig(**attrs)).eval()
    port = BltForCausalLM(BltConfig(**attrs)).eval()
    load_oracle_state(port, ref.state_dict(), aliases=_BLT_ALIASES)
    ids = torch.tensor([[1, 17, 9, 4, 18, 7, 11, 2], [1, 7, 4, 19, 3, 11, 5, 7]])
    valid = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0, 0, 0]])
    patches = torch.tensor([[1, 3, 4], [1, 6, 1]])
    with torch.inference_mode():
        expected = ref(ids, attention_mask=valid, patch_lengths=patches, use_cache=False).logits
        actual = port(ids, attention_mask=valid, patch_lengths=patches, use_cache=False).logits
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)
        expected = ref.generate(ids[:1], max_new_tokens=3, do_sample=False, use_cache=False)
        actual = port.generate(ids[:1], max_new_tokens=3, do_sample=False)
        torch.testing.assert_close(actual, expected)


def test_published_one_billion_parameter_checkpoint_header():
    # Range-read tensor names and shapes from itazap/blt-1b-hf/model.safetensors.
    config = BltConfig(encoder_config={"intermediate_size": 2816})
    with torch.device("meta"):
        model = BltForCausalLM(config)
        reference = Reference(ReferenceConfig(encoder_config={"intermediate_size": 2816}))
    inventory = sorted((name, list(weight.shape)) for name, weight in reference.state_dict().items())
    assert len(inventory) == 510
    fingerprint = hashlib.sha256(json.dumps(inventory, separators=(",", ":")).encode()).hexdigest()
    assert fingerprint == "dcf11022a57166fc51e7f364d2e6a077c1a96c84c47172e8516b3f79d122c507"
    pairs, missing, unexpected = align_state(
        reference.state_dict(), model.state_dict(), aliases=_BLT_ALIASES
    )
    assert not missing and not unexpected
    for source, target in pairs.items():
        assert tuple(reference.state_dict()[source].shape) == tuple(model.state_dict()[target].shape)


def test_entropy_boundaries_for_mixed_rows_and_patch_length_cap():
    from gptqmodel.models.ports.blt import BltPatcher

    entropy = torch.tensor([[0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    expected = [[1, 2, 5], [1, 7, 0]]
    assert BltPatcher.patch_lengths_from_entropies(entropy, 8, 3, 1.0).tolist() == expected
    bounded = BltPatcher.patch_lengths_from_entropies(entropy, 8, 3, 1.0, max_patch_length=2)
    assert bounded.tolist() == [[1, 2, 2, 2, 1], [1, 2, 2, 2, 1]]


def test_training_dropout_matches_reference():
    attrs = tiny()
    for name in ("encoder_config", "decoder_config", "global_config", "patcher_config"):
        attrs[name] = attrs[name] | {"dropout": 0.5}
    torch.manual_seed(63)
    reference = Reference(ReferenceConfig(**attrs)).eval()
    port = BltForCausalLM(BltConfig(**attrs)).eval()
    load_oracle_state(port, reference.state_dict(), aliases=_BLT_ALIASES)
    reference.train()
    port.train()
    ids = torch.tensor([[7, 9, 2, 11, 4, 19, 22, 5]])
    patches = torch.tensor([[1, 3, 2, 2]])
    with torch.no_grad():
        torch.manual_seed(1234)
        expected = reference(ids, patch_lengths=patches, use_cache=False).logits
        torch.manual_seed(1234)
        actual = port(ids, patch_lengths=patches, use_cache=False).logits
        torch.manual_seed(5678)
        expected_other = reference(ids, patch_lengths=patches, use_cache=False).logits
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)
    assert (expected - expected_other).abs().max().item() > 0.1
