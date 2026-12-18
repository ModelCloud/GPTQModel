# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Released hybrid decoder checkpoints map to canonical runtime parameters."""

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel_torch.checkpoint_keys import native_checkpoint_key_mapping


BASE_CONFIG = {
    "hidden_size": 32,
    "vocab_size": 64,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "max_position_embeddings": 64,
    "pad_token_id": 0,
    "bos_token_id": 1,
    "eos_token_id": 2,
}

DECODERS = {
    "recurrent_gemma": {"block_types": ["recurrent", "attention"]},
    "reformer": {
        "is_decoder": True,
        "attn_layers": ["local", "lsh"],
        "axial_pos_embds": False,
        "attention_head_size": 8,
        "feed_forward_size": 64,
        "local_attn_chunk_length": 4,
        "lsh_attn_chunk_length": 4,
        "num_hashes": 2,
        "num_buckets": 4,
        "hash_seed": 17,
    },
    "rwkv": {},
}

SELECTORS = {
    "recurrent_gemma": (
        (("temporal_block", ".q.weight"), ("temporal_block", ".q_proj.weight")),
        (("temporal_block", ".out.bias"), ("temporal_block", ".o_proj.bias")),
        (("mlp.", ".up.weight"), ("mlp_block", ".up_proj.weight")),
    ),
    "reformer": (
        (("self_attn.attention", ".q.weight"), ("attention.self_attention", ".query.weight")),
        (("self_attn.attention", ".fused_qk.weight"), ("attention.self_attention", ".query_key.weight")),
        (("mlp.dense.up", ".weight"), ("feed_forward.dense.dense", ".weight")),
    ),
    "rwkv": (
        (("blocks.0.mixer", ".key.weight"), ("blocks.0.attention", ".key.weight")),
        (("blocks.0.mlp", ".key.weight"), ("blocks.0.feed_forward", ".key.weight")),
    ),
}


def _pick(keys, needle, suffix):
    matches = sorted(key for key in keys if needle in key and key.endswith(suffix))
    assert matches, f"no key contains {needle!r} and ends with {suffix!r}: {sorted(keys)}"
    return matches[0]


def _pairs(family, runtime_keys, released_keys):
    return [
        (_pick(runtime_keys, runtime_needle, runtime_suffix), _pick(released_keys, released_needle, released_suffix))
        for (runtime_needle, runtime_suffix), (released_needle, released_suffix) in SELECTORS[family]
    ]


def _oracle(tmp_path, family):
    config = AutoConfig.for_model(family, **BASE_CONFIG, **DECODERS[family])
    torch.manual_seed(729)
    oracle = AutoModelForCausalLM.from_config(config, attn_implementation="eager").eval().half()
    source = tmp_path / "original"
    oracle.save_pretrained(source)
    return oracle, source


@pytest.mark.parametrize("family", sorted(DECODERS))
def test_released_hybrid_checkpoint_keys_use_shared_canonical_mapping(tmp_path, family):
    oracle, source = _oracle(tmp_path, family)
    loader = MODEL_MAP[family].loader
    port_config = loader.load_config(source)
    with torch.device("meta"):
        runtime = loader.from_config(port_config)
    runtime_keys = set(runtime.state_dict())
    pairs = _pairs(family, runtime_keys, oracle.state_dict())
    released = [released_key for _, released_key in pairs]
    expected = {released_key: runtime_key for runtime_key, released_key in pairs}
    assert native_checkpoint_key_mapping(runtime_keys, released) == expected
    assert native_checkpoint_key_mapping(runtime_keys, runtime_keys) == {}


@pytest.mark.parametrize("family", sorted(DECODERS))
def test_released_hybrid_checkpoint_loads_without_key_mismatch(tmp_path, family):
    oracle, source = _oracle(tmp_path, family)
    model, info = MODEL_MAP[family].loader.from_pretrained(
        source,
        dtype=torch.float16,
        attn_implementation="eager",
        output_loading_info=True,
    )
    model.eval()
    assert info["missing_keys"] == set()
    assert info["unexpected_keys"] == set()

    state = model.state_dict()
    reference = oracle.state_dict()
    for runtime_key, released_key in _pairs(family, state, reference):
        assert torch.equal(state[runtime_key], reference[released_key]), (runtime_key, released_key)

    ids = torch.tensor([[3, 7, 8, 11, 5, 13, 9, 2]])
    with torch.inference_mode():
        torch.testing.assert_close(
            model(ids, use_cache=False).logits,
            oracle(ids, use_cache=False).logits,
            rtol=0.01,
            atol=0.002,
        )
