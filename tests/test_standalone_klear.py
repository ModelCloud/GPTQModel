# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Check Klear's separate routing and mixing gates and its standalone packed route."""

import pytest
import torch
from torch import nn

from tests.test_standalone_llama import _worker
from tests.test_standalone_mixtral import check_packed_moe


@pytest.mark.parametrize("normalize", [False, True])
@torch.inference_mode()
def test_klear_correction_ranks_but_does_not_reweight(normalize):
    from gptqmodel_torch.klear import _KlearExperts

    config = {
        "hidden_size": 4, "intermediate_size": 4, "num_local_experts": 4, "num_experts_per_tok": 2,
        "n_shared_experts": 1,
    }
    moe = _KlearExperts(config, None, renormalize=normalize).to(dtype=torch.bfloat16)
    # The checkpoint correction remains FP32 even for reduced-precision activation.
    moe.expert_bias = torch.tensor([0.9, -0.25, 0.0, -0.8])
    logits = torch.tensor([0.2, 1.5, -0.7, 2.0], dtype=torch.bfloat16)
    moe.gate.weight.zero_()
    moe.gate.weight[:, 0] = logits
    for index in range(4):
        moe.experts[index] = nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        moe.experts[index].weight.copy_(torch.eye(4) * (index + 1))
    moe.shared_experts = nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
    moe.shared_experts.weight.copy_(torch.eye(4) * 3)
    moe.coefficient.weight.zero_()
    moe.coefficient.bias.copy_(torch.tensor([0.23, -0.61]))
    hidden = torch.ones((1, 3, 4), dtype=torch.bfloat16)
    raw = moe.router_logits(hidden.flatten(0, 1))
    assert raw.dtype == torch.float32
    assert raw[0].topk(2).indices.tolist() == [3, 1]
    weights, chosen = moe.route(raw)
    assert chosen.tolist() == [[0, 1]] * 3
    expected = logits[:2].float().sigmoid()
    if normalize:
        expected = expected / expected.sum()
    torch.testing.assert_close(weights, expected.expand_as(weights), rtol=0, atol=0)
    routed = expected[0].bfloat16() * hidden + expected[1].bfloat16() * (2 * hidden)
    mixture = moe.coefficient.bias.softmax(0)
    torch.testing.assert_close(moe(hidden), routed * mixture[0] + (3 * hidden) * mixture[1], atol=0, rtol=0)


@pytest.fixture(scope="module", params=[False, True], ids=["full", "sliding"])
def packed_klear(request, tmp_path_factory):
    from gptqmodel.models.ports.klear.modeling_klear import KlearMoeForCausalLM
    from tests.test_klear_local_port import tiny_config
    from tests.test_llama_local_port import save_tokenizer

    root = tmp_path_factory.mktemp("klear")
    source, packed = root / "dense", root / "packed"
    sliding = request.param
    config = tiny_config(
        vocab_size=96, hidden_size=64, intermediate_size=128, moe_intermediate_size=32,
        n_shared_experts=1, mlp_only_layers=[0], attention_bias=sliding, use_sliding_window=sliding,
        sliding_window=4 if sliding else None, norm_topk_prob=not sliding,
        rope_scaling={"type": "linear", "factor": 2.0} if sliding else None,
    )
    torch.manual_seed(245)
    model = KlearMoeForCausalLM(config).eval()
    with torch.no_grad():
        model.model.layers[1].mlp.expert_bias.copy_(torch.tensor([0.17, -0.32, 0.14]))
        model.model.layers[1].mlp.coefficient.bias.copy_(torch.tensor([0.51, -0.92]))
    model.save_pretrained(source, save_original_format=False)
    save_tokenizer(source)
    _worker("convert", source, "cpu", packed)
    return packed


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_klear_packed_matches_local_reference(packed_klear, tmp_path, device):
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import checkpoint_tensors

    model = load_checkpoint(packed_klear, device=device, dtype=torch.float16)
    moe = model.model.layers[1].mlp
    assert model.family == "klear"
    assert moe.expert_bias.dtype == torch.float32
    assert moe.coefficient.weight.dtype == moe.coefficient.bias.dtype == torch.float16
    source = dict(checkpoint_tensors(packed_klear.parent / "dense"))
    for name, value in (("expert_bias", moe.expert_bias), ("coefficient.bias", moe.coefficient.bias)):
        torch.testing.assert_close(value.cpu(), source["model.layers.1.mlp." + name].to(value.dtype), rtol=0, atol=0)
    check_packed_moe(packed_klear, tmp_path, device, 23)
