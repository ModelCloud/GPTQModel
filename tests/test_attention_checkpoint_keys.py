# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-boundary coverage for attention containers and projection leaves."""

import pytest

from gptqmodel_torch.attention_keys import canonicalize_attn_key
from gptqmodel_torch.checkpoint_keys import canonicalize_container_key


SELF_ATTN_SPELLINGS = (
    "self_attn",
    "self_attention",
    "self_att",
    "attention",
    "attn",
    "multi_head_attention",
)
CROSS_ATTN_SPELLINGS = (
    "cross_attn",
    "cross_attention",
    "crossattention",
    "encoder_attn",
    "encoder_attention",
)


@pytest.mark.parametrize("spelling", SELF_ATTN_SPELLINGS)
def test_self_attention_container_spellings_collapse_to_self_attn(spelling):
    key = f"model.layers.0.{spelling}.q.weight"
    assert canonicalize_container_key(key) == "model.layers.0.self_attn.q.weight"


@pytest.mark.parametrize("spelling", CROSS_ATTN_SPELLINGS)
def test_cross_attention_container_spellings_collapse_to_cross_attn(spelling):
    key = f"model.layers.0.{spelling}.q.weight"
    assert canonicalize_container_key(key) == "model.layers.0.cross_attn.q.weight"


def test_nested_family_wrapper_uses_attn():
    key = "transformer.h.0.attn.attention.q.weight"
    assert canonicalize_container_key(key) == "transformer.h.0.self_attn.attn.q.weight"


def test_nested_attn_attention_resolves_registered_names():
    key = "transformer.h.0.attn.attention.q_proj.weight"

    def exists(path):
        return path in {"transformer.h.0.self_attn", "transformer.h.0.self_attn.attn"}

    container = canonicalize_container_key(key, exists=exists)
    assert container == "transformer.h.0.self_attn.attn.q_proj.weight"
    assert canonicalize_attn_key(container) == "transformer.h.0.self_attn.attn.q.weight"


def test_bert_attention_container_survives_when_runtime_keeps_it():
    key = "encoder.layer.0.attention.self.query.weight"

    def exists(path):
        return path == "encoder.layer.0.attention"

    assert canonicalize_container_key(key, exists=exists) == key


def test_bert_attention_container_is_not_forced_onto_self_attn():
    # Without a matching runtime module the alias stays a candidate only; the
    # loader always passes ``exists`` so a BERT encoder keeps ``attention``.
    key = "encoder.layer.0.attention.self.query.weight"
    assert canonicalize_attn_key(canonicalize_container_key(key, exists=lambda path: False)) == (
        "encoder.layer.0.attention.self.q.weight"
    )


def test_released_attention_q_proj_becomes_canonical_self_attn_q():
    assert canonicalize_attn_key(
        canonicalize_container_key("model.layers.0.attention.q_proj.weight")
    ) == "model.layers.0.self_attn.q.weight"


@pytest.mark.parametrize("spelling", ("encoder_attn", "encoder_attention"))
def test_encoder_attention_k_proj_becomes_canonical_cross_attn_k(spelling):
    key = f"model.layers.0.{spelling}.k_proj.weight"
    assert canonicalize_attn_key(canonicalize_container_key(key)) == "model.layers.0.cross_attn.k.weight"


def test_bert_attention_self_query_is_preserved_and_leaf_canonicalized():
    key = "encoder.layer.0.attention.self.query.weight"

    def exists(path):
        return path == "encoder.layer.0.attention"

    assert canonicalize_container_key(key, exists=exists) == key
    assert canonicalize_attn_key(canonicalize_container_key(key, exists=exists)) == (
        "encoder.layer.0.attention.self.q.weight"
    )


@pytest.mark.parametrize(
    ("key", "expected"),
    (
        ("model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.q.weight"),
        ("model.layers.0.self_attn.query.weight", "model.layers.0.self_attn.q.weight"),
        ("model.layers.0.self_attn.k_proj.weight", "model.layers.0.self_attn.k.weight"),
        ("model.layers.0.mixer.v_proj.weight", "model.layers.0.mixer.v_proj.weight"),
        ("model.layers.0.cross_attn.v_proj.weight", "model.layers.0.cross_attn.v.weight"),
        ("model.local_encoder.cross_attn_layers.0.q_proj.weight", "model.local_encoder.cross_attn_layers.0.q.weight"),
        ("model.local_decoder.cross_attn_layers.0.o_proj.weight", "model.local_decoder.cross_attn_layers.0.out.weight"),
        ("model.layers.0.attention.self.query.weight", "model.layers.0.attention.self.q.weight"),
        ("model.layers.0.mixer.o_proj.weight", "model.layers.0.mixer.o_proj.weight"),
        ("model.layers.1.self_attn.o_proj.weight", "model.layers.1.self_attn.out.weight"),
        ("audio.encoders.0.self_attn.linear_out.bias", "audio.encoders.0.self_attn.out.bias"),
        ("audio.encoders.0.mlp.linear_out.weight", "audio.encoders.0.mlp.linear_out.weight"),
        ("model.layers.0.self_attn.qkv.weight", "model.layers.0.self_attn.fused_qkv.weight"),
    ),
)
def test_attention_projection_leaves_canonicalize_below_any_container(key, expected):
    assert canonicalize_attn_key(key) == expected


@pytest.mark.parametrize(
    "key",
    (
        "model.layers.0.mixer.q.weight",
        "model.layers.0.attention.self.q.weight",
        "model.layers.0.cross_attn.k.weight",
        "model.layers.0.linear_attn.q.weight",
    ),
)
def test_attention_leaf_canonicalization_is_idempotent(key):
    assert canonicalize_attn_key(key) == key


def test_attention_container_table_covers_checkpoint_spellings():
    from gptqmodel_torch import attention_keys

    assert set(SELF_ATTN_SPELLINGS) | set(CROSS_ATTN_SPELLINGS) <= attention_keys._ATTN_CONTAINERS


def test_projection_role_scopes_attention_gate_by_container():
    from gptqmodel_torch.attention_keys import resolve_projection_role

    assert resolve_projection_role("self_attn.gate") == "attention_gate"
    assert resolve_projection_role("self_attn.gate_proj") == "attention_gate"
    assert resolve_projection_role("cross_attn.gate") == "attention_gate"
    assert resolve_projection_role("mlp.gate") == "gate"
    assert resolve_projection_role("mlp.gate_proj") == "gate"
    assert resolve_projection_role("mlp.experts.0.gate") == "gate"
    assert resolve_projection_role("self_attn.out") == "out"
    assert resolve_projection_role("self_attn.q_norm") is None


def test_cross_attn_layers_projection_round_trip():
    from gptqmodel_torch.attention_keys import (
        attn_checkpoint_key_candidates,
        default_checkpoint_attn_key,
    )

    for runtime, published in (("q", "q_proj"), ("k", "k_proj"), ("v", "v_proj"), ("out", "o_proj")):
        runtime_key = f"model.local_encoder.cross_attn_layers.0.{runtime}.weight"
        published_key = f"model.local_encoder.cross_attn_layers.0.{published}.weight"
        assert published_key in attn_checkpoint_key_candidates(runtime_key)
        assert default_checkpoint_attn_key(runtime_key) == published_key
        assert canonicalize_attn_key(published_key) == runtime_key


@pytest.mark.parametrize("wrapper", ["self_attn.attention", "attn.attention", "attention.self_attention", "self_att.self_attention"])
def test_nested_attn_load_and_lazy_candidates(wrapper):
    from gptqmodel_torch.checkpoint_keys import checkpoint_container_candidates

    published = f"model.layers.0.{wrapper}.q.weight"
    runtime = "model.layers.0.self_attn.attn.q.weight"
    assert canonicalize_container_key(published) == runtime
    assert canonicalize_container_key(runtime) == runtime
    assert published in checkpoint_container_candidates(runtime)


def test_post_attn_layernorm_resolves_native_and_external_owners():
    from types import SimpleNamespace

    from gptqmodel_torch.attention_keys import resolve_post_attn_layernorm

    native, external = object(), object()
    layer = SimpleNamespace(post_attention_layernorm=external)
    assert resolve_post_attn_layernorm(layer) is external
    assert not hasattr(layer, "post_attn_layernorm")
    layer.post_attn_layernorm = native
    assert resolve_post_attn_layernorm(layer) is native
    del layer.post_attention_layernorm
    assert resolve_post_attn_layernorm(layer) is native
