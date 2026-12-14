# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Real ChatGLM state_dict checkpoint ownership, aliases and layout variants."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from awq_neutrality import _capture, _quantized_features, _wrapper, assert_awq_folds_neutral
from test_awq_scaling_groups import _foldable_groups
from torch import nn

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.chatglm import ChatGLMQModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.chatglm.modeling_chatglm import ChatGLMForConditionalGeneration
from gptqmodel.quantization.awq.utils.module import get_op_name
from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key
from tests.test_chatglm_local_port import _config, _model


def _released_key(name):
    """Map a canonical ChatGLM runtime key to its released checkpoint spelling."""

    for canonical, released in (
        ("transformer.embedding.token_embedding", "transformer.embedding.word_embeddings"),
        (".self_attn.fused_qkv.", ".self_attention.query_key_value."),
        (".self_attn.out.", ".self_attention.dense."),
        (".mlp.fused_gate_up.", ".mlp.dense_h_to_4h."),
        (".mlp.down.", ".mlp.dense_4h_to_h."),
    ):
        name = name.replace(canonical, released)
    return name


@pytest.mark.parametrize("checkpoint", ["THUDM/chatglm2-6b", "THUDM/chatglm3-6b", "THUDM/glm-4-9b-chat"])
def test_chatglm_pinned_checkpoint_exact_weight_contract(checkpoint):
    from gptqmodel.models.ports.chatglm.configuration_chatglm import ChatGLMConfig
    contracts = json.loads((Path(__file__).parents[1] / "fixtures/ports/chatglm/checkpoint_contracts.json").read_text())
    reference = contracts[checkpoint]
    config = ChatGLMConfig.from_dict(reference["config"])
    with torch.device("meta"):
        model = ChatGLMQModel.loader.from_config(config)
    # Digest of the sorted released safetensors key inventory at the pinned
    # revision. The runtime registers canonical slots, so map each key back to
    # its published spelling and verify the rename is lossless.
    released = sorted(_released_key(name) for name in model.state_dict())
    assert len(released) == reference["key_count"]
    assert hashlib.sha256("\n".join(released).encode()).hexdigest() == reference["keys_sha256"]
    canonical = {canonicalize_checkpoint_key(ChatGLMQModel.checkpoint_key_for_load(name)) for name in released}
    assert canonical == set(model.state_dict())
    plan = ModulePlan.from_tree(ChatGLMQModel.module_tree)
    declared = {name for group in ChatGLMQModel.simple_layer_modules(config, SimpleNamespace(dynamic=None))
                for name in group}
    for name in released:
        canonical_name = canonicalize_checkpoint_key(ChatGLMQModel.checkpoint_key_for_load(name))
        if not canonical_name.startswith("transformer.encoder.layers."):
            continue
        relative = ".".join(canonical_name.split(".")[4:-1])
        owner = plan.find(relative)
        assert owner is not None, (checkpoint, name)
        if isinstance(model.get_submodule(".".join(canonical_name.split(".")[:-1])), torch.nn.Linear):
            assert relative in declared
        else:
            assert set(owner.flags) & {"!", "?"}


@pytest.mark.parametrize("rope_ratio", [None, 500])
@pytest.mark.parametrize("mqa", [False, True])
@pytest.mark.parametrize("rmsnorm", [False, True])
@pytest.mark.parametrize("bias", [False, True])
def test_chatglm_real_state_dict_and_live_plan(rope_ratio, mqa, rmsnorm, bias):
    config = _config(rope_ratio=rope_ratio, multi_query_attention=mqa, rmsnorm=rmsnorm,
                     add_bias_linear=bias, add_qkv_bias=bias)
    with torch.device("meta"):
        model = ChatGLMForConditionalGeneration(config)
    _convert_model_with_defuser(ChatGLMQModel, model, cleanup_original=False)
    wrapper = ChatGLMQModel.__new__(ChatGLMQModel)
    nn.Module.__init__(wrapper)
    wrapper.__dict__["model"] = model
    plan = ModulePlan.from_tree(wrapper.module_tree)
    linears = {"self_attn.fused_qkv", "self_attn.out",
               "mlp.fused_gate_up", "mlp.down"}
    declared = {name for block in wrapper.simple_layer_modules(config, SimpleNamespace(dynamic=None)) for name in block}
    assert declared == linears
    # Independently audited against THUDM/chatglm3-6b's original
    # pytorch_model.bin.index.json @ e9e0406d062cdb887444fe5bd546833920abd4ac.
    expected = {name + ".weight" for name in linears} | {
        "input_layernorm.weight", "post_attention_layernorm.weight",
    }
    if bias:
        expected |= {name + ".bias" for name in linears}
    if not rmsnorm:
        expected |= {"input_layernorm.bias", "post_attention_layernorm.bias"}
    global_keys = {"transformer.embedding.token_embedding.weight", "transformer.output_layer.weight",
                   "transformer.rotary_pos_emb.inv_freq", "transformer.encoder.final_layernorm.weight"}
    if not rmsnorm:
        global_keys.add("transformer.encoder.final_layernorm.bias")
    all_keys = set(global_keys)
    for index, layer in enumerate(model.transformer.encoder.layers):
        assert set(layer.state_dict()) == expected
        all_keys |= {f"transformer.encoder.layers.{index}." + key for key in expected}
        for key in layer.state_dict():
            owner = key.rsplit(".", 1)[0]
            spec = plan.find(owner)
            assert spec is not None, key
            assert spec.quantize == (owner in linears)
            if not spec.quantize:
                assert set(spec.flags) & {"!", "?"}
        for name in declared:
            assert isinstance(layer.get_submodule(name), nn.Linear)
            assert plan.find(name + ".undeclared") is None
        qkv = layer.self_attn.fused_qkv
        assert qkv.out_features == config.kv_channels * (
            config.num_attention_heads + 2 * config.num_key_value_heads
        )
    assert set(model.state_dict()) == all_keys
    assert model.max_sequence_length == config.seq_length
    assert isinstance(model.all_tied_weights_keys, dict)


@pytest.mark.parametrize("rope_ratio", [None, 500])
@pytest.mark.parametrize("mqa", [False, True])
@pytest.mark.parametrize("rmsnorm", [False, True])
def test_chatglm_awq_scale_folds_preserve_layer_output(rope_ratio, mqa, rmsnorm):
    # `rope_ratio` selects the sequence-first GLM2/3 or batch-first GLM4 core.
    model = _model(rope_ratio=rope_ratio, multi_query_attention=mqa, rmsnorm=rmsnorm, add_bias_linear=True)
    ids = torch.tensor([[4, 5, 6, 7, 8, 9]])

    def forward():
        return model(input_ids=ids, use_cache=False).logits

    for layer in model.transformer.encoder.layers:
        checked = assert_awq_folds_neutral(ChatGLMQModel, model, layer, forward)
        # The packed QKV output and the packed SwiGLU input are wider than
        # `dense` / `dense_4h_to_h`, so only the two pre-norms fold.
        assert [(source, targets) for source, targets, _consumers in checked] == [
            ("input_layernorm", ["self_attn.fused_qkv"]),
            ("post_attention_layernorm", ["mlp.fused_gate_up"]),
        ]
        _reference, features = _capture(layer, forward)
        features = _quantized_features(layer, features, ChatGLMQModel.module_tree)
        wrapper = _wrapper(ChatGLMQModel, model, ChatGLMQModel.module_tree)
        inspected = {get_op_name(layer, node["prev_op"]): node.get("module2inspect")
                     for node in wrapper.awq_get_modules_for_scaling(layer, features, {})}
        # The attention block is not replayable on packed rows; QKV is scored.
        assert inspected["input_layernorm"] is None
        assert inspected["post_attention_layernorm"] is layer.mlp


@pytest.mark.parametrize("rope_ratio", [None, 500])
def test_chatglm_post_layernorm_residual_keeps_norms_unscaled(rope_ratio):
    model = _model(rope_ratio=rope_ratio, apply_residual_connection_post_layernorm=True)
    ids = torch.tensor([[4, 5, 6, 7, 8, 9]])

    def forward():
        return model(input_ids=ids, use_cache=False).logits

    wrapper = _wrapper(ChatGLMQModel, model, ChatGLMQModel.module_tree)
    for layer in model.transformer.encoder.layers:
        _reference, features = _capture(layer, forward)
        features = _quantized_features(layer, features, ChatGLMQModel.module_tree)
        nodes = wrapper.awq_get_modules_for_scaling(layer, features, {})
        # Both norm outputs are the residual stream in this mode; folding into
        # either changed the block output by ~25%. The declarations therefore
        # plan no folds at all (the tracker's QKV/dense groups were width-dropped).
        assert nodes == []
        # Neither packed linear source matches its consumer's width, so the
        # processor quantizes this layer plainly.
        assert _foldable_groups(layer, nodes) == []


def test_chatglm_registry_alias_inventory_and_unchanged_plan():
    assert {name for name, definition in MODEL_MAP.items() if definition is ChatGLMQModel} == {"chatglm"}
    inventory = json.loads((Path(__file__).parent / "fixtures/registered_module_plans.json").read_text())
    assert inventory["models"]["chatglm"] == "ChatGLMQModel"
    assert inventory["cases"]["ChatGLMQModel/gptq"] == {
        "layers": ["transformer.encoder.layers"],
        "blocks": [["input_layernorm:!"], ["self_attn.fused_qkv"],
                   ["self_attn.out"], ["post_attention_layernorm:!"],
                   ["mlp.fused_gate_up"], ["mlp.down"]],
    }
