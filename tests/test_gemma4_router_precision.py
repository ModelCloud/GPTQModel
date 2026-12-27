# SPDX-License-Identifier: Apache-2.0
# GPU=-1

"""Gemma 4 routing and expert accumulation match the Transformers oracle."""

import pytest
import torch
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextExperts as ReferenceExperts
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRouter as ReferenceRouter

from gptqmodel.models.ports.native.gemma4.configuration_gemma4 import Gemma4TextConfig as PortConfig
from gptqmodel.models.ports.native.gemma4.modeling_gemma4 import Gemma4TextExperts, Gemma4TextRouter


CONFIG = {"hidden_size": 64, "num_experts": 32, "top_k_experts": 4, "moe_intermediate_size": 16}


@torch.no_grad()
def test_bf16_router_preserves_a_probability_gap_at_the_selection_boundary():
    config = PortConfig(hidden_size=1, num_experts=2, top_k_experts=1, moe_intermediate_size=1)
    router = Gemma4TextRouter(config).to(torch.bfloat16)
    router.proj.weight.copy_(torch.tensor([[0.0], [0.001]]))

    probabilities, weights, indices = router(torch.ones(1, 1, dtype=torch.bfloat16))

    # The two scores are distinct in BF16, but their probabilities both round
    # to 0.5 there. The higher-scoring expert must win before that rounding.
    assert probabilities[0, 1] > probabilities[0, 0]
    assert torch.equal(indices, torch.tensor([[1]]))
    assert torch.equal(weights, torch.ones(1, 1))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32], ids=["bf16", "fp16", "fp32"])
@torch.no_grad()
def test_router_matches_transformers(dtype):
    torch.manual_seed(0)
    reference = ReferenceRouter(Gemma4TextConfig(**CONFIG)).to(dtype)
    port = Gemma4TextRouter(PortConfig(**CONFIG)).to(dtype)
    reference.per_expert_scale.copy_(torch.linspace(0.5, 1.5, CONFIG["num_experts"]))
    port.load_state_dict(reference.state_dict())
    hidden = torch.randn(512, CONFIG["hidden_size"], dtype=dtype)

    expected_probabilities, expected_weights, expected_indices = reference(hidden)
    probabilities, weights, indices = port(hidden)

    # Membership must agree before comparing the probabilities: rounding can
    # create ties across the top-k boundary and route tokens to another expert.
    assert torch.equal(indices, expected_indices)
    assert probabilities.dtype == weights.dtype == torch.float32
    assert torch.equal(probabilities, expected_probabilities)
    assert torch.equal(weights, expected_weights)
    torch.testing.assert_close(
        (weights / port.per_expert_scale[indices]).sum(-1), torch.ones(hidden.shape[0]), rtol=1e-6, atol=1e-6
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32], ids=["bf16", "fp16", "fp32"])
@torch.no_grad()
def test_experts_weight_before_rounding_to_the_model_dtype(dtype):
    torch.manual_seed(1)
    reference = ReferenceExperts(Gemma4TextConfig(**CONFIG)).to(dtype)
    port = Gemma4TextExperts(PortConfig(**CONFIG)).to(dtype)
    reference.gate_up_proj.normal_(std=0.1)
    reference.down_proj.normal_(std=0.1)
    port.load_state_dict({"gate_up_proj": reference.gate_up_proj, "down": reference.down_proj})
    hidden = torch.randn(16, CONFIG["hidden_size"], dtype=dtype)
    indices = torch.tensor([[0, 3, 7, 15]]).expand(hidden.shape[0], -1)
    weights = torch.tensor([[0.12345, 0.23456, 0.34567, 0.29632]]).expand_as(indices)

    expected = reference(hidden, indices, weights)
    actual = port(hidden, indices, weights)

    assert actual.dtype == hidden.dtype
    assert torch.equal(actual, expected)
    if dtype == torch.bfloat16:
        # Casting routing weights before multiplication discards precision too early.
        assert not torch.equal(expected, reference(hidden, indices, weights.to(dtype)))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.skipif(not torch.distributed.is_available(), reason="Requires torch.distributed")
def test_all_to_all_preserves_expert_dtype_after_fp32_routing(monkeypatch, dtype):
    from types import SimpleNamespace

    from gptqmodel.models.ports.runtime import distributed_parallel as parallel

    # A single rank returns its own rows. Exercise the real slot restoration and reduction.
    mesh = SimpleNamespace(get_group=lambda: None, size=lambda: 1)
    dispatch = SimpleNamespace(ep_mesh=mesh, tp_mesh=mesh)
    monkeypatch.setattr(parallel, "all_to_all_single_autograd", lambda rows, *args: rows)
    weights = torch.tensor([[0.501, 0.499]])
    state = parallel._AllToAllState(weights, torch.tensor([1, 0]), [2], [2], 1)
    rows = torch.tensor([[-1.0], [1.0]], dtype=dtype)

    actual = parallel.AllToAllEP._combine_tokens(dispatch, rows, state)

    expected = (weights[:, :1] - weights[:, 1:]).to(dtype)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
