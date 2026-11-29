# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for the native Kimi K3 checkpoint definitions."""
import importlib
import json
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from gptqmodel.models import auto
from gptqmodel.models.definitions.kimi_k3 import KimiK3QModel, KimiLinearQModel
from gptqmodel.models.definitions.kimi_linear import KimiLinearNativeQModel


@pytest.fixture(scope="module")
def reference():
    return importlib.import_module("gptqmodel.models.ports.kimi_k3.modeling_kimi_linear")


@pytest.mark.parametrize("model_type,definition", [
    # A bare `kimi_linear` config has no AttnRes fields, so it selects the
    # native Transformers tree. AttnRes dispatch is covered in
    # tests/module_tree/test_kimi_linear_native_tree.py.
    ("kimi_k3", KimiK3QModel), ("kimi_linear", KimiLinearNativeQModel),
])
def test_registry_selects_kimi_backbone(monkeypatch, tmp_path, model_type, definition):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    monkeypatch.setattr(auto, "resolve_trust_remote_code", lambda *a, **kw: True)
    monkeypatch.setattr(auto, "load_model_config", lambda *a, **kw:
                        SimpleNamespace(model_type=model_type))
    assert auto.check_and_get_model_definition(tmp_path, trust_remote_code=True) is definition


@pytest.mark.parametrize("definition,nested", [(KimiK3QModel, True), (KimiLinearQModel, False)])
def test_only_native_routed_projections_are_quantizable(definition, nested):
    text = SimpleNamespace(num_experts=4)
    config = SimpleNamespace(text_config=text) if nested else text
    modules = {name for group in definition.simple_layer_modules(
        config, SimpleNamespace(dynamic=None)) for name in group}
    expected = {f"block_sparse_moe.experts.{expert}.{projection}"
                for expert in range(4) for projection in ("w1", "w3", "w2")}
    assert modules == expected
    assert definition.extract_layers_node() == [
        "language_model.model.layers" if nested else "model.layers"
    ]
    if nested:
        assert definition.out_of_model_tensors == {"prefixes": ["vision_tower.", "mm_projector."]}


def test_ordinary_looper_fails_before_calibration_or_allocations():
    with pytest.raises(NotImplementedError, match="prefix_sum and block_residual"):
        KimiK3QModel.quantize(SimpleNamespace())
    with pytest.raises(NotImplementedError, match="AttnRes"):
        KimiK3QModel.pre_quantize(SimpleNamespace(), SimpleNamespace(use_attn_residuals=True))


def _tiny_config(reference, *, first_dense=0):
    return reference.KimiLinearConfig(
        hidden_size=8, intermediate_size=12, num_hidden_layers=4,
        num_attention_heads=2, num_key_value_heads=2, mla_use_nope=True,
        num_experts=4, num_experts_per_token=2, num_shared_experts=1,
        moe_intermediate_size=6, routed_expert_hidden_size=4,
        latent_moe_use_norm=True, hidden_act="situ", activation_situ_beta=4.0,
        activation_situ_linear_beta=25.0, attn_res_block_size=2,
        first_k_dense_replace=first_dense, routed_scaling_factor=1.7,
        num_expert_group=2, topk_group=1,
    )


def _linear64(x, module, dtype):
    return F.linear(x.double(), module.weight.double()).to(dtype)


def _mlp_oracle(x, mlp, dtype):
    gate = _linear64(x, mlp.w1 if hasattr(mlp, "w1") else mlp.gate_proj, dtype)
    up = _linear64(x, mlp.w3 if hasattr(mlp, "w3") else mlp.up_proj, dtype)
    activated = (4.0 * torch.tanh(gate.double() / 4.0) * torch.sigmoid(gate.double())
                 * (25.0 * torch.tanh(up.double() / 25.0))).to(dtype)
    return _linear64(activated, mlp.w2 if hasattr(mlp, "w2") else mlp.down_proj, dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_latent_moe_router_weighting_and_output_normalization_match_oracle(reference, dtype):
    torch.manual_seed(1927)
    moe = reference.KimiSparseMoeBlock(_tiny_config(reference)).to(dtype).eval()
    moe.gate.e_score_correction_bias.data.copy_(torch.tensor([.4, -.3, .2, -.1]))
    inputs = torch.randn(2, 3, 8).to(dtype)
    native_ids, native_weights = moe.gate(inputs)
    logits = F.linear(inputs.reshape(-1, 8).double(), moe.gate.weight.double()).float()
    scores = torch.sigmoid(logits)
    choices = scores + moe.gate.e_score_correction_bias.float()
    # K3's selected group uses the sum of its best two corrected scores.
    chosen_group = choices.reshape(-1, 2, 2).sum(-1).argmax(-1)
    mask = torch.arange(4).div(2, rounding_mode="floor")[None] == chosen_group[:, None]
    ids = choices.masked_fill(~mask, -torch.inf).topk(2, sorted=False).indices
    weights = scores.gather(1, ids)
    weights = weights / (weights.sum(-1, keepdim=True) + 1e-20) * 1.7
    assert torch.equal(ids, native_ids)
    torch.testing.assert_close(weights, native_weights, rtol=1e-6, atol=1e-6)
    latent = _linear64(inputs.reshape(-1, 8), moe.routed_expert_down_proj, dtype)
    routed = torch.stack([
        sum((_mlp_oracle(latent[token:token + 1], moe.experts[int(ids[token, rank])], dtype)[0]
             .float() * weights[token, rank]) for rank in range(2))
        for token in range(latent.shape[0])
    ]).to(dtype)
    # Norm is applied AFTER the weighted routed reduction and BEFORE up_proj.
    normed = (routed.double() * torch.rsqrt(routed.double().square().mean(-1, keepdim=True)
              + moe.routed_expert_norm.variance_epsilon)).to(dtype) * moe.routed_expert_norm.weight
    expected = _linear64(normed, moe.routed_expert_up_proj, dtype).reshape_as(inputs)
    expected = expected + _mlp_oracle(inputs, moe.shared_experts, dtype)
    actual = moe(inputs)
    if dtype is torch.float32:
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    else:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
