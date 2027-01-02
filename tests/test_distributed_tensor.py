# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Run standalone with torchrun --standalone --nproc-per-node=2 tests/test_distributed_tensor.py."""

import os
from types import SimpleNamespace

import pytest
import torch
from torch import distributed as dist

from gptqmodel.distributed.tensor import apply_tensor, validate_tensor
from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM
from gptqmodel.models.ports.native.qwen3.configuration_qwen3 import Qwen3Config
from gptqmodel.models.ports.native.qwen3.modeling_qwen3 import Qwen3ForCausalLM
from gptqmodel.models.ports.native.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
from gptqmodel.models.ports.native.qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM


def _model(config, head, kv, **options):
    return head(config(vocab_size=128, num_hidden_layers=2, hidden_size=64, intermediate_size=128,
                       num_attention_heads=8, num_key_value_heads=kv, head_dim=8, **options)).eval()


def _context(rank, size):
    return SimpleNamespace(topology=SimpleNamespace(tp_rank=rank, tp_size=size), tp_group=dist.group.WORLD)


def test_preflight_and_replicated_kv():
    model = _model(LlamaConfig, LlamaForCausalLM, 2)
    attn = model.model.layers[0].self_attn
    k = attn.k.weight.detach().clone()
    with pytest.raises(ValueError, match="whole query"):
        validate_tensor(model, _context(0, 3))
    assert attn.q.weight.shape == (64, 64)
    apply_tensor(model, _context(3, 4))
    assert model.local_kv_heads == {0: 1, 1: 1}
    assert attn.kv_groups == 2
    torch.testing.assert_close(k[8:], attn.k.weight)
    assert attn.k.weight.untyped_storage().nbytes() == k.nbytes // 2
    with pytest.raises(ValueError, match="already"):
        apply_tensor(model, _context(3, 4))


@torch.inference_mode()
def _compare():
    context = _context(dist.get_rank(), dist.get_world_size())
    ids = torch.arange(16, device="cuda").view(2, 8)
    for config, head, kv, options in (
        (LlamaConfig, LlamaForCausalLM, 4, {"attention_bias": True, "mlp_bias": True}),
        (Qwen3Config, Qwen3ForCausalLM, 1, {}),
        (Qwen3MoeConfig, Qwen3MoeForCausalLM, 2, {"num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 64}),
    ):
        torch.manual_seed(123)
        model = _model(config, head, kv, **options).cuda()
        for name, param in model.named_parameters():
            if name.endswith(".bias"):
                param.fill_(0.01)
        expected = model(ids, use_cache=False).logits
        apply_tensor(model, context)
        prefix = model(ids[:, :-1], use_cache=True)
        last = model(ids[:, -1:], cache=prefix.cache, use_cache=True)
        actual = torch.cat([prefix.logits, last.logits], 1)
        print(head.__name__, "max absolute error", (actual - expected).abs().max().item(), flush=True)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-5)


if __name__ == "__main__":
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        _compare()
    finally:
        dist.destroy_process_group()


def test_reject_invalid_late_layer_before_mutating_weights():
    model = _model(LlamaConfig, LlamaForCausalLM, 2)
    model.model.parallel_plan.tp["layers.1.mlp.up"] = "rowwise"
    first = model.model.layers[0].self_attn.q.weight
    with pytest.raises(ValueError, match="requires colwise"):
        apply_tensor(model, _context(0, 2))
    assert model.model.layers[0].self_attn.q.weight is first
