# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch
from safetensors.torch import save_file
from transformers import AriaTextConfig as ReferenceConfig
from transformers.models.aria.modeling_aria import AriaTextForCausalLM as ReferenceModel

from gptqmodel.models.ports.aria_text import AriaTextConfig as LocalConfig
from gptqmodel.models.ports.aria_text import AriaTextForCausalLM as LocalModel


def _config_kwargs(**overrides):
    kwargs = {
        "hidden_size": 16,
        "intermediate_size": 24,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 64,
        "moe_num_experts": 4,
        "moe_topk": 2,
        "moe_num_shared_experts": 1,
        "hidden_act": "silu",
        "pad_token_id": 0,
        "max_position_embeddings": 32,
    }
    kwargs.update(overrides)
    return kwargs


def _copy_weights(local, reference):
    local_state = local.state_dict()
    source_prefix = "model.layers.0."
    target_prefix = "model.layers.0."
    mapping = {
        "model.embed_tokens.weight": local_state["model.token_embedding.weight"],
        target_prefix + "self_attn.q_proj.weight": local_state[source_prefix + "self_attn.q.weight"],
        target_prefix + "self_attn.k_proj.weight": local_state[source_prefix + "self_attn.k.weight"],
        target_prefix + "self_attn.v_proj.weight": local_state[source_prefix + "self_attn.v.weight"],
        target_prefix + "self_attn.o_proj.weight": local_state[source_prefix + "self_attn.out.weight"],
        target_prefix + "mlp.router.weight": local_state[source_prefix + "mlp.router.weight"],
        target_prefix + "mlp.experts.gate_up_proj": local_state[source_prefix + "mlp.experts.fused_gate_up"],
        target_prefix + "mlp.experts.down_proj": local_state[source_prefix + "mlp.experts.down"],
        target_prefix + "mlp.shared_experts.gate_proj.weight": local_state[source_prefix + "mlp.shared_experts.gate.weight"],
        target_prefix + "mlp.shared_experts.up_proj.weight": local_state[source_prefix + "mlp.shared_experts.up.weight"],
        target_prefix + "mlp.shared_experts.down_proj.weight": local_state[source_prefix + "mlp.shared_experts.down.weight"],
        target_prefix + "input_layernorm.weight": local_state[source_prefix + "input_layernorm.weight"],
        target_prefix + "post_attention_layernorm.weight": local_state[source_prefix + "post_attn_layernorm.weight"],
        "model.norm.weight": local_state["model.norm.weight"],
        "lm_head.weight": local_state["lm_head.weight"],
    }
    for short, full in (("q", "q_proj"), ("k", "k_proj"), ("v", "v_proj")):
        key = source_prefix + f"self_attn.{short}.bias"
        if key in local_state:
            mapping[target_prefix + f"self_attn.{full}.bias"] = local_state[key]
    out_bias = source_prefix + "self_attn.out.bias"
    if out_bias in local_state:
        mapping[target_prefix + "self_attn.o_proj.bias"] = local_state[out_bias]
    for name in ("gate", "up", "down"):
        key = source_prefix + f"mlp.shared_experts.{name}.bias"
        if key in local_state:
            mapping[target_prefix + f"mlp.shared_experts.{name}_proj.bias"] = local_state[key]
    missing, unexpected = reference.load_state_dict(mapping, strict=False)
    assert not missing, missing
    assert not unexpected, unexpected


def _paired_models(dtype, **overrides):
    kwargs = _config_kwargs(**overrides)
    with torch.random.fork_rng():
        torch.manual_seed(7)
        local = LocalModel(LocalConfig(**kwargs)).to(dtype).eval()
        reference = ReferenceModel(ReferenceConfig(**kwargs)).to(dtype).eval()
        with torch.no_grad():
            for parameter in local.parameters():
                parameter.normal_(0, 0.1)
    _copy_weights(local, reference)
    return local, reference


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_routed_experts_always_use_silu(dtype):
    local, reference = _paired_models(dtype, hidden_act="gelu")
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    with torch.inference_mode():
        actual = local(input_ids=input_ids).logits
        expected = reference(input_ids=input_ids).logits
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_shared_experts_honor_mlp_bias(dtype):
    local, reference = _paired_models(dtype, mlp_bias=True)
    layer = local.model.layers[0].mlp
    assert layer.shared_experts.gate.bias is not None
    assert layer.shared_experts.up.bias is not None
    assert layer.shared_experts.down.bias is not None
    assert "model.layers.0.mlp.experts.fused_gate_up.bias" not in local.state_dict()
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    with torch.inference_mode():
        actual = local(input_ids=input_ids).logits
        expected = reference(input_ids=input_ids).logits
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_standalone_aria_honors_shared_activation_and_bias(tmp_path):
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.activations import GELUActivation
    from gptqmodel_torch.checkpoint import quantize_checkpoint

    kwargs = _config_kwargs(
        intermediate_size=32,
        hidden_act="gelu",
        mlp_bias=True,
    )
    with torch.random.fork_rng():
        torch.manual_seed(7)
        reference = ReferenceModel(ReferenceConfig(**kwargs)).eval()
        with torch.no_grad():
            for parameter in reference.parameters():
                parameter.normal_(0, 0.1)

    source = tmp_path / "source"
    source.mkdir()
    config = reference.config.to_dict()
    config["architectures"] = ["AriaTextForCausalLM"]
    (source / "config.json").write_text(json.dumps(config), encoding="utf-8")
    save_file({name: tensor.detach().cpu().contiguous() for name, tensor in reference.state_dict().items()}, source / "model.safetensors")

    packed = quantize_checkpoint(source, tmp_path / "packed", group_size=16)
    local = load_checkpoint(packed, device="cpu")
    layer = local.model.layers[0].mlp
    assert isinstance(layer.shared_experts.act_fn, GELUActivation)
    assert layer.experts[0].activation.__name__ == "silu"
    assert layer.shared_experts.gate.bias is not None
    assert layer.shared_experts.up.bias is not None
    assert layer.shared_experts.down.bias is not None
    assert layer.experts[0].gate.bias is None
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    with torch.inference_mode():
        logits = local(input_ids).logits
    assert torch.isfinite(logits).all()
