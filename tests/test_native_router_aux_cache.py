# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch.nn import functional as F

from gptqmodel.models.ports.native.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
from gptqmodel.models.ports.native.qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM


@torch.inference_mode()
def test_qwen3_moe_router_loss_uses_current_tokens_and_handles_empty_masks():
    config = Qwen3MoeConfig(vocab_size=31, hidden_size=16, num_hidden_layers=2, num_attention_heads=4,
                            num_key_value_heads=2, head_dim=4, intermediate_size=32, moe_intermediate_size=16,
                            num_experts=4, num_experts_per_tok=2, pad_token_id=0, output_router_logits=True)
    torch.manual_seed(121)
    model = Qwen3MoeForCausalLM(config).eval()
    ids = torch.tensor([[0, 5, 7, 9, 4], [3, 8, 4, 6, 2]])
    mask = ids.ne(0).long()
    prefix = model(ids[:, :3], attention_mask=mask[:, :3], use_cache=True)
    assert torch.isfinite(prefix.aux_loss)
    cached_mask = mask.clone()
    cached_mask[0, 3] = 0
    result = model(ids[:, 3:], attention_mask=cached_mask, cache=prefix.cache, use_cache=True)
    active = cached_mask[:, 3:].flatten().bool().repeat(len(result.router_logits))
    probabilities = torch.cat(result.router_logits)[active].softmax(-1)
    selections = F.one_hot(probabilities.topk(2).indices, 4).float()
    expected = (selections.mean(0) * probabilities.mean(0)).sum() * 4
    torch.testing.assert_close(result.aux_loss, expected)

    assert model(ids, attention_mask=torch.zeros_like(mask), use_cache=False).aux_loss.item() == 0
    generated = model.generate(ids, attention_mask=mask, max_new_tokens=2, do_sample=False)
    recomputed = model.generate(ids, attention_mask=mask, max_new_tokens=2, do_sample=False, use_cache=False)
    assert torch.equal(generated, recomputed)


def test_router_loss_cached_mask_and_gradients():
    from gptqmodel.models.ports.native.granitemoe import modeling_granitemoe
    from gptqmodel.models.ports.native.mixtral import modeling_mixtral
    from gptqmodel_torch import router_loss

    mask = torch.tensor([[1, 1, 0, 1], [0, 1, 1, 1]])
    for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        layers = tuple(torch.randn(4, 8, device=device, requires_grad=True) for _ in range(2))
        for valid in (None, mask, mask.bool(), torch.zeros_like(mask)):
            logits = torch.cat(layers)
            if valid is not None:
                logits = logits[valid[:, -2:].flatten().bool().repeat(2).to(device)]
            probabilities = logits.softmax(-1)
            choices = F.one_hot(probabilities.topk(3).indices, 8).float()
            expected = (choices.sum(0) * probabilities.sum(0)).sum() * 8 / max(len(logits), 1) ** 2
            gradients = torch.autograd.grad(expected, layers)
            for loss in (modeling_granitemoe.load_balancing_loss_func, modeling_mixtral.load_balancing_loss_func,
                         router_loss.load_balancing_loss_func, router_loss.masked_load_balancing_loss):
                actual = loss(layers, 8, 3, valid)
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(torch.autograd.grad(actual, layers), gradients)


def _laguna_model():
    from gptqmodel.models.ports.native.laguna.configuration_laguna import LagunaConfig
    from gptqmodel.models.ports.native.laguna.modeling_laguna import LagunaForCausalLM

    config = LagunaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, head_dim=8, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=8,
        shared_expert_intermediate_size=8, mlp_layer_types=["sparse", "sparse"], moe_routed_scaling_factor=2.5,
        moe_router_logit_softcapping=1.3, output_router_logits=True, pad_token_id=0,
    )
    return LagunaForCausalLM(config).eval()


@torch.inference_mode()
def test_laguna_bf16_router_projection_and_post_reduction_scale():
    for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        torch.manual_seed(1447)
        mlp = _laguna_model().model.layers[0].mlp.to(device, torch.bfloat16)
        rows = torch.randn(32, 16, device=device, dtype=torch.bfloat16)
        mlp.router.e_score_correction_bias[0] = 0.25
        logits = (F.linear(rows, mlp.router.weight).float() / 1.3).tanh() * 1.3
        scores = logits.sigmoid()
        selected = (scores + mlp.router.e_score_correction_bias).argsort(descending=True, stable=True)[:, :2]
        weights = scores.gather(1, selected)
        weights = weights / weights.sum(-1, keepdim=True)
        routed = mlp.experts(rows, selected, weights.bfloat16()) * 2.5
        early = mlp.experts(rows, selected, (weights * 2.5).bfloat16())
        assert not torch.equal(routed, early)
        torch.testing.assert_close(mlp.router(rows), (logits, weights.bfloat16(), selected), atol=0, rtol=0)
        torch.testing.assert_close(mlp(rows), routed + mlp.shared_experts(rows), atol=0, rtol=0)


@torch.inference_mode()
def test_laguna_cached_router_loss_excludes_padding():
    model = _laguna_model()
    ids = torch.tensor([[0, 2, 3, 0, 5], [1, 2, 3, 4, 5]])
    mask = ids.ne(0).long()
    prefix = model(ids[:, :3], attention_mask=mask[:, :3], use_cache=True)
    result = model(ids[:, 3:], attention_mask=mask, cache=prefix.cache, use_cache=True)
    valid = mask[:, 3:].flatten().bool().repeat(len(result.router_logits))
    scores = torch.cat(result.router_logits)[valid].softmax(-1)
    routes = F.one_hot(scores.topk(2).indices, 4).float()
    torch.testing.assert_close(result.aux_loss, (routes.mean(0) * scores.mean(0)).sum() * 4)
    assert model(ids, attention_mask=torch.zeros_like(mask), use_cache=False).aux_loss.item() == 0
