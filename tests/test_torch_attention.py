# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Check the tensor-only eager attention contract in an isolated interpreter."""

import subprocess
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from tests.test_standalone_llama import _block_model_dependencies


def _check_eager(device):
    from gptqmodel_torch.attention import eager_gqa, repeat_kv, split_heads

    for groups in (1, 2, 4):
        head_ids = torch.arange(4, device=device) // groups
        for dtype in (torch.float32, torch.bfloat16):
            projected = torch.randn(2, 3, 64, device=device, dtype=dtype)[..., ::2]
            query = split_heads(projected, 8).transpose(1, 2)
            torch.testing.assert_close(query.transpose(1, 2).flatten(2), projected)
            key, value = torch.randn(2, 2, 4 // groups, 5, 8, device=device, dtype=dtype).unbind()
            if groups == 1:
                assert repeat_kv(key, groups) is key
            mask = torch.zeros(2, 1, 3, 5, device=device, dtype=dtype)
            mask[:, :, :, -1] = -torch.inf
            for training, bias in ((True, mask), (False, None)):
                expanded_key = key.index_select(1, head_ids)
                scores = (query @ expanded_key.transpose(-2, -1)) * 0.25
                if bias is not None:
                    scores += bias
                torch.manual_seed(123)
                weights = F.dropout(scores.float().softmax(-1).to(dtype), 0.25, training)
                expected = (weights @ value.index_select(1, head_ids)).transpose(1, 2)
                torch.manual_seed(123)
                actual, actual_weights = eager_gqa(query, key, value, bias, 0.25, groups, 0.25, training)
                assert actual.is_contiguous()
                torch.testing.assert_close(actual_weights, weights, rtol=0, atol=0)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_torch_only_eager_gqa():
    subprocess.run(
        [sys.executable, "-m", "tests.test_torch_attention"],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        timeout=90,
    )


def test_native_projection_cache_and_attention_hooks(monkeypatch):
    from gptqmodel.models.ports.native.llama import modeling_llama as llama

    config = llama.LlamaConfig(hidden_size=32, num_attention_heads=4, num_key_value_heads=2, head_dim=8)
    attention = llama.LlamaAttention(config, layer_idx=1)
    attention.attention_dropout = 0.25
    events = []
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        getattr(attention, name).register_forward_hook(lambda *args, name=name: events.append(name))

    class Cache:
        def update(self, key, value, layer_idx):
            events.append("cache")
            assert layer_idx == 1 and key.shape == value.shape == (1, 2, 3, 8)
            return torch.cat((key, key), dim=2), torch.cat((value, value), dim=2)

    eager = llama.eager_attention_forward
    mask = torch.zeros(1, 1, 3, 6)

    def attention_interface(module, query, key, value, attention_mask, *, scaling, dropout, **kwargs):
        events.append("attention")
        assert attention_mask is mask and kwargs == {"test_argument": 7}
        assert key.shape == value.shape == (1, 2, 6, 8)
        assert scaling == 8 ** -0.5 and dropout == 0.25
        return eager(module, query, key, value, attention_mask, scaling, dropout)

    def select_interface(implementation, fallback):
        assert fallback is eager
        return attention_interface

    monkeypatch.setattr(llama.ALL_ATTENTION_FUNCTIONS, "get_interface", select_interface)
    rotations = torch.ones(1, 3, 8), torch.zeros(1, 3, 8)
    context, weights = attention(torch.randn(1, 3, 32), rotations, mask, Cache(), test_argument=7)
    assert events == ["q_proj", "k_proj", "v_proj", "cache", "attention", "o_proj"]
    assert context.shape == (1, 3, 32) and weights.shape == (1, 4, 3, 6)


def test_standalone_projection_names_follow_checkpoint_slot_replacement():
    from gptqmodel_torch.llama import _Attention

    class SplitAttention(_Attention):
        query_projection_name = "query_checkpoint_name"

    class FusedAttention(_Attention):
        fused_qkv = True
        fused_projection_name = "query_key_value"

    config = {"hidden_size": 16, "model_type": "llama"}
    hidden = torch.randn(1, 3, 16)

    split = SplitAttention(config, 0, 2, 1, 8, None)
    split.query_checkpoint_name = torch.nn.Linear(16, 16, bias=False)
    assert split.q is split.query_checkpoint_name
    assert split.k is split.k_proj and split.v is split.v_proj
    q, k, v = split.project_qkv(hidden)
    torch.testing.assert_close(q, split.query_checkpoint_name(hidden))
    torch.testing.assert_close(k, split.k_proj(hidden))
    torch.testing.assert_close(v, split.v_proj(hidden))
    assert list(split.state_dict()) == [
        "query_checkpoint_name.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight",
    ]

    fused = FusedAttention(config, 0, 2, 1, 8, None)
    fused.query_key_value = torch.nn.Linear(16, 32, bias=False)
    assert fused.qkv is fused.query_key_value
    torch.testing.assert_close(torch.cat(fused.project_qkv(hidden), dim=-1), fused.query_key_value(hidden))
    assert list(fused.state_dict()) == ["query_key_value.weight", "o_proj.weight"]


if __name__ == "__main__":
    _block_model_dependencies()
    _check_eager("cpu")
    if torch.cuda.is_available():
        _check_eager("cuda")
