# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch


def _inkling_config():
    from gptqmodel.models.ports.native.inkling.configuration_inkling import InklingTextConfig

    return InklingTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_shared_experts=2,
        shared_expert_sink=True,
        mlp_layer_types=["dense", "sparse"],
        layer_types=["full_attention", "full_attention"],
    )


@pytest.fixture(
    params=["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU unavailable"))],
)
def device(request):
    return request.param


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_inkling_topk_router_casts_routing_and_shared_weights_to_activation_dtype(dtype, device):
    from gptqmodel.models.ports.native.inkling.modeling_inkling import InklingMoE

    torch.manual_seed(0)
    cfg = _inkling_config()
    moe = InklingMoE(cfg).to(device=device, dtype=dtype).eval()
    with torch.no_grad():
        for name, param in moe.named_parameters():
            if not name.endswith("global_scale"):
                param.normal_(std=0.02)

    x = torch.randn(2, 4, cfg.hidden_size, device=device, dtype=dtype)
    with torch.inference_mode():
        _, topk_weights, _, shared_weights = moe.router(x)
        assert topk_weights.dtype == dtype
        assert shared_weights.dtype == dtype
        out = moe(x)
        assert out.shape == x.shape
        assert out.dtype == dtype
        assert torch.isfinite(out).all()


def test_inkling_router_keeps_nearby_scores_distinct_under_autocast(device):
    from gptqmodel.models.ports.native.inkling.modeling_inkling import InklingTopkRouter

    cfg = _inkling_config()
    cfg.num_experts_per_tok = 1
    router = InklingTopkRouter(cfg).to(device=device, dtype=torch.bfloat16).eval()
    x = torch.zeros(1, cfg.hidden_size, device=device, dtype=torch.bfloat16)
    x[:, :2] = 1
    with torch.inference_mode():
        router.weight.zero_()
        router.weight[:2, 0] = 1
        # Both inputs are representable in BF16, but their sum rounds to 1.
        router.weight[1, 1] = 2**-10
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            logits, _, indices, _ = router(x)

    expected = torch.tensor([[1.0, 1.0 + 2**-10, 0.0, 0.0]], device=device, dtype=torch.float32)
    torch.testing.assert_close(logits.float(), expected, rtol=0, atol=0)
    assert logits.dtype == torch.float32
    assert indices.item() == 1
