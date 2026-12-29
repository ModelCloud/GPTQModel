# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint leaf and container normalization through the shared key chain."""

import pytest
import torch

from gptqmodel_torch.checkpoint_keys import (
    canonicalize_checkpoint_key,
    canonicalize_checkpoint_leaf,
    default_checkpoint_leaf,
)


@pytest.mark.parametrize(
    ("key", "expected"),
    (
        ("transformer.h.0.attn.c_attn.weight", "transformer.h.0.self_attn.fused_qkv.weight"),
        ("transformer.h.0.attn.c_proj.weight", "transformer.h.0.self_attn.out.weight"),
        ("transformer.h.0.mlp.c_fc.weight", "transformer.h.0.mlp.up.weight"),
        ("transformer.h.0.mlp.c_proj.weight", "transformer.h.0.mlp.down.weight"),
        (
            "transformer.h.0.attn.attention.q_proj.weight",
            "transformer.h.0.self_attn.attention.q.weight",
        ),
        (
            "transformer.h.0.attn.attention.out_proj.weight",
            "transformer.h.0.self_attn.attention.out.weight",
        ),
        ("model.layers.0.attention.q_proj.weight", "model.layers.0.self_attn.q.weight"),
        ("model.layers.0.encoder_attn.k_proj.weight", "model.layers.0.cross_attn.k.weight"),
        ("model.layers.0.encoder_attention.k_proj.weight", "model.layers.0.cross_attn.k.weight"),
        ("model.layers.3.self_attention.gate_proj.weight", "model.layers.3.self_attn.gate.weight"),
        ("model.layers.3.mlp.gate_proj.weight", "model.layers.3.mlp.gate.weight"),
    ),
)
def test_checkpoint_key_chain_normalizes_released_names(key, expected):
    assert canonicalize_checkpoint_key(key) == expected


def test_bert_attention_container_is_preserved_against_the_runtime_tree():
    from gptqmodel_torch.attention_keys import canonicalize_attention_key
    from gptqmodel_torch.checkpoint_keys import canonicalize_container_key

    # The BERT encoder block keeps a distinct ``attention`` container whose
    # child is ``self``. The runtime-tree validation must leave it alone.
    key = "encoder.layer.0.attention.self.query.weight"
    exists = lambda path: path == "encoder.layer.0.attention"  # noqa: E731
    container = canonicalize_container_key(key, exists=exists)
    assert container == key
    assert canonicalize_attention_key(container) == "encoder.layer.0.attention.self.q.weight"


def test_dense_gate_is_not_renamed_without_ffn_context():
    assert canonicalize_checkpoint_leaf("model.layers.0.gate_proj.weight") == "model.layers.0.gate_proj.weight"
    assert canonicalize_checkpoint_leaf("model.layers.0.mlp.gate_proj.weight") == "model.layers.0.mlp.gate.weight"


@pytest.mark.parametrize(
    "key",
    (
        "model.layers.1.self_attn.q.weight",
        "model.layers.1.self_attn.fused_qkv.weight",
        "model.layers.1.self_attn.attention.out.weight",
        "model.layers.1.mlp.router.weight",
        "model.layers.1.mlp.down.weight",
        "model.layers.1.cross_attn.k.weight",
    ),
)
def test_checkpoint_key_chain_is_idempotent_on_canonical_names(key):
    assert canonicalize_checkpoint_key(key) == key


class _Definition:
    @staticmethod
    def resolve_checkpoint_map(target_model):
        return None


def _model_with_parameters(names):
    model = torch.nn.Module()
    for name in names:
        module = model
        parts = name.split(".")
        for part in parts[:-1]:
            child = getattr(module, part, None)
            if child is None:
                child = torch.nn.Module()
                setattr(module, part, child)
            module = child
        setattr(module, parts[-1], torch.nn.Parameter(torch.zeros(1)))
    return model


def test_loader_converter_validates_renames_and_is_idempotent():
    from gptqmodel.models.loader import _checkpoint_key_converter

    runtime = (
        "model.layers.1.self_attn.q.weight",
        "model.layers.1.self_attn.qkv.weight",
        "model.layers.1.self_attn.attention.out.weight",
        "model.layers.3.mlp.gate.weight",
        "model.layers.3.mlp.down.weight",
        "model.layers.1.cross_attn.k.weight",
    )
    model = _model_with_parameters(runtime)
    converter = _checkpoint_key_converter(_Definition, model, to_runtime=True)

    for key in runtime:
        assert converter(key) == key

    assert converter("model.layers.1.attention.q_proj.weight") == "model.layers.1.self_attn.q.weight"
    assert converter("model.layers.1.cross_attention.k_proj.weight") == "model.layers.1.cross_attn.k.weight"
    assert converter("model.layers.1.encoder_attention.k_proj.weight") == "model.layers.1.cross_attn.k.weight"
    assert converter("model.layers.3.mlp.down_proj.weight") == "model.layers.3.mlp.down.weight"


def test_loader_converter_preserves_bert_attention_container():
    from gptqmodel.models.loader import _checkpoint_key_converter

    runtime = (
        "encoder.layer.0.attention.self.q.weight",
        "encoder.layer.0.attention.output.out.weight",
    )
    model = _model_with_parameters(runtime)
    converter = _checkpoint_key_converter(_Definition, model, to_runtime=True)

    for key in runtime:
        assert converter(key) == key

    assert converter("encoder.layer.0.attention.self.query.weight") == "encoder.layer.0.attention.self.q.weight"
    assert converter("encoder.layer.0.attention.output.dense.weight") == "encoder.layer.0.attention.output.out.weight"


def test_loader_and_standalone_preserve_leaf_under_renamed_moe_router():
    from gptqmodel.models.loader import _checkpoint_key_converter
    from gptqmodel_torch.checkpoint import runtime_checkpoint_key_map
    from gptqmodel_torch.checkpoint_keys import native_checkpoint_key_mapping

    runtime = (
        "model.layers.0.mlp.router.down.weight",
        "model.layers.0.mlp.router.router_mlp.fc1.weight",
        "model.layers.0.mlp.router.router_mlp.fc1.bias",
        "model.layers.0.mlp.router.router_mlp.fc2.weight",
        "model.layers.0.mlp.router.router_mlp.fc2.bias",
        "model.layers.0.mlp.router.router_mlp.out_proj.weight",
    )
    checkpoint = tuple(key.replace(".mlp.router.", ".mlp.gate.") for key in runtime)
    model = _model_with_parameters(runtime)

    converter = _checkpoint_key_converter(_Definition, model, to_runtime=True)
    for source, target in zip(checkpoint, runtime, strict=True):
        assert converter(source) == target
        assert converter(target) == target

    native = native_checkpoint_key_mapping(runtime, checkpoint)
    assert native == dict(zip(checkpoint, runtime, strict=True))

    standalone = runtime_checkpoint_key_map(model, checkpoint)
    assert standalone == dict(zip(checkpoint, runtime, strict=True))


def test_native_checkpoint_key_mapping_rewrites_released_moe_container_to_mlp():
    from gptqmodel_torch.checkpoint_keys import native_checkpoint_key_mapping

    runtime = (
        "model.layers.0.mlp.experts.gate_up_proj",
        "model.layers.0.mlp.experts.down",
        "model.layers.0.mlp.router.weight",
    )
    released = (
        "model.layers.0.block_sparse_moe.experts.gate_up_proj",
        "model.layers.0.block_sparse_moe.experts.down_proj",
        "model.layers.0.block_sparse_moe.router.weight",
    )
    assert native_checkpoint_key_mapping(runtime, released) == dict(zip(released, runtime, strict=True))

    # A family that still registers the released MoE container keeps its own name.
    kept = ("model.layers.0.block_sparse_moe.experts.0.gate.weight",)
    assert native_checkpoint_key_mapping(kept, kept) == {}


def test_dense_export_gate_up_fusion_orders_and_validates_sources():
    from gptqmodel_torch.checkpoint_keys import dense_export_gate_up_fusions

    parent_filter = lambda parent: parent.endswith(".mlp")  # noqa: E731
    fusions = dense_export_gate_up_fusions(
        {
            "model.layers.0.mlp.gate.qweight",
            "model.layers.0.mlp.up.qweight",
        },
        parent_filter=parent_filter,
    )
    assert len(fusions) == 1
    assert fusions[0].target == "model.layers.0.mlp.fused_gate_up.weight"
    assert fusions[0].source_keys == (
        "model.layers.0.mlp.gate.weight",
        "model.layers.0.mlp.up.weight",
    )

    # An already-fused checkpoint is a no-op control.
    assert dense_export_gate_up_fusions(
        {"model.layers.0.mlp.gate_up_proj.weight"},
        parent_filter=parent_filter,
    ) == ()

    with pytest.raises(ValueError, match="Incomplete gate/up"):
        dense_export_gate_up_fusions(
            {"model.layers.0.mlp.gate.weight"},
            parent_filter=parent_filter,
        )


def test_dense_export_expert_bank_fusion_orders_and_validates_sources():
    from gptqmodel_torch.checkpoint_keys import dense_export_expert_bank_fusions

    sources = {
        f"model.layers.0.mlp.experts.{expert}.{projection}.qweight"
        for expert in reversed(range(11))
        for projection in ("down", "up", "gate")
    }
    fusions = {
        fusion.target: fusion
        for fusion in dense_export_expert_bank_fusions(sources, num_experts=11)
    }
    assert set(fusions) == {
        "model.layers.0.mlp.experts.fused_gate_up",
        "model.layers.0.mlp.experts.down",
    }
    assert fusions["model.layers.0.mlp.experts.fused_gate_up"].source_groups == tuple(
        (
            f"model.layers.0.mlp.experts.{expert}.gate.weight",
            f"model.layers.0.mlp.experts.{expert}.up.weight",
        )
        for expert in range(11)
    )
    assert fusions["model.layers.0.mlp.experts.down"].source_groups == tuple(
        (f"model.layers.0.mlp.experts.{expert}.down.weight",)
        for expert in range(11)
    )

    # An already-fused checkpoint is a no-op control.
    assert dense_export_expert_bank_fusions(
        {
            "model.layers.0.mlp.experts.gate_up_proj",
            "model.layers.0.mlp.experts.down_proj",
        }
    ) == ()

    with pytest.raises(ValueError, match="Incomplete expert projections"):
        dense_export_expert_bank_fusions({"model.layers.0.mlp.experts.0.gate.weight"})

    two_experts = {
        f"model.layers.0.mlp.experts.{expert}.{projection}.weight"
        for expert in range(2)
        for projection in ("gate", "up", "down")
    }
    with pytest.raises(ValueError, match="Expected 3 experts"):
        dense_export_expert_bank_fusions(two_experts, num_experts=3)


@pytest.mark.parametrize("position", ["pre", "post"])
@pytest.mark.parametrize("parameter", ["weight", "bias"])
def test_attention_norm_checkpoint_round_trip(position, parameter):
    published = f"model.layers.0.{position}_attention_layernorm.{parameter}"
    runtime = f"model.layers.0.{position}_attn_layernorm.{parameter}"
    assert canonicalize_checkpoint_key(published) == runtime
    assert canonicalize_checkpoint_key(runtime) == runtime
    assert default_checkpoint_leaf(runtime) == published


@pytest.mark.parametrize(
    ("released", "runtime"),
    [
        ("attention_norm.weight", "input_layernorm.weight"),
        ("attention_layernorm.weight", "input_layernorm.weight"),
        ("post_attention_residual", "post_attn_residual"),
        ("post_attention_residual_scale.hidden_states_scale", "post_attn_residual_scale.hidden_states_scale"),
        ("post_attention_residual_scale.residual_bias", "post_attn_residual_scale.residual_bias"),
    ],
)
def test_attention_aliases_resolve_across_loaders(released, runtime):
    from gptqmodel.models.loader import _checkpoint_key_converter
    from gptqmodel_torch.checkpoint import CheckpointIndexView, _model_index
    from gptqmodel_torch.checkpoint_keys import checkpoint_leaf_candidates, native_checkpoint_key_mapping

    released = f"model.layers.0.{released}"
    runtime = f"model.layers.0.{runtime}"
    model = _model_with_parameters([runtime])
    convert = _checkpoint_key_converter(_Definition, model, to_runtime=True)
    assert convert(released) == convert(runtime) == runtime
    assert native_checkpoint_key_mapping(model.state_dict(), [released]) == {released: runtime}
    assert released in checkpoint_leaf_candidates(runtime, model)
    tensor = torch.tensor([3.5])
    index = _model_index(CheckpointIndexView({released: tensor}), model)
    assert index.refs[runtime] is tensor
    model.load_state_dict(index.refs, strict=True)
    torch.testing.assert_close(model.state_dict()[runtime], tensor)
    with pytest.raises(ValueError, match="Conflicting"):
        _model_index(CheckpointIndexView({released: tensor, runtime: tensor}), model)


def test_doge_residual_alias_preserves_ergo_scale():
    key = "model.layers.0.post_attention_residual.scale"
    assert canonicalize_checkpoint_key(key) == key


@pytest.mark.parametrize("parameter", ["weight", "bias"])
def test_aliased_parent_with_nested_dense_child_round_trips(parameter):
    from gptqmodel_torch.checkpoint import CheckpointIndexView, _model_index, runtime_checkpoint_key_map
    from gptqmodel_torch.checkpoint_keys import checkpoint_leaf_candidates, native_checkpoint_key_mapping

    published = f"model.dit.layers.0.post_attention_layernorm.dense.{parameter}"
    runtime = f"model.dit.layers.0.post_attn_layernorm.dense.{parameter}"
    assert canonicalize_checkpoint_leaf(published) == runtime
    assert canonicalize_checkpoint_key(published) == runtime
    assert canonicalize_checkpoint_key(runtime) == runtime
    assert default_checkpoint_leaf(runtime) == published
    assert published in checkpoint_leaf_candidates(runtime)

    model = _model_with_parameters([runtime])
    assert default_checkpoint_leaf(runtime, model) == published
    assert published in checkpoint_leaf_candidates(runtime, model)
    assert native_checkpoint_key_mapping(model.state_dict(), [published]) == {published: runtime}
    assert runtime_checkpoint_key_map(model, [published]) == {published: runtime}
    tensor = torch.tensor([1.5])
    index = _model_index(CheckpointIndexView({published: tensor}), model)
    assert index.refs[runtime] is tensor

    attn_norm_pub = "model.dit.layers.0.attention_norm.dense.weight"
    attn_norm_rt = "model.dit.layers.0.input_layernorm.dense.weight"
    assert canonicalize_checkpoint_key(attn_norm_pub) == attn_norm_rt
    assert canonicalize_checkpoint_key(attn_norm_rt) == attn_norm_rt
    assert attn_norm_pub in checkpoint_leaf_candidates(attn_norm_rt)


def test_ffn_dense_leaves_remain_canonicalized():
    from gptqmodel_torch.checkpoint_keys import checkpoint_leaf_candidates

    assert (
        canonicalize_checkpoint_leaf("model.layers.0.intermediate.dense.weight")
        == "model.layers.0.intermediate.up.weight"
    )
    assert (
        canonicalize_checkpoint_leaf("model.layers.0.mlp.dense.dense.weight")
        == "model.layers.0.mlp.dense.up.weight"
    )
    assert (
        canonicalize_checkpoint_leaf("model.layers.0.feed_forward.dense.dense.weight")
        == "model.layers.0.feed_forward.dense.up.weight"
    )
    assert (
        canonicalize_checkpoint_leaf("model.layers.0.output.dense.weight")
        == "model.layers.0.output.down.weight"
    )
    assert (
        canonicalize_checkpoint_leaf("encoder.layer.0.attention.output.dense.weight")
        == "encoder.layer.0.attention.output.dense.weight"
    )
    assert (
        default_checkpoint_leaf("model.layers.0.intermediate.dense.weight")
        == "model.layers.0.intermediate.dense.weight"
    )
    assert checkpoint_leaf_candidates("model.layers.0.intermediate.dense.weight") == ()
