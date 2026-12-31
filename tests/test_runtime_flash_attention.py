# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned FlashAttention bridge."""

import sys
import types

import pytest
import torch
from torch import nn

from gptqmodel.models.ports.runtime import attention as runtime_attention
from gptqmodel.models.ports.runtime import flash_attention


@pytest.fixture(autouse=True)
def _reset_kernel_cache():
    flash_attention._LOADED_IMPLEMENTATION = None
    flash_attention._KERNEL_FUNCTIONS = None
    yield
    flash_attention._LOADED_IMPLEMENTATION = None
    flash_attention._KERNEL_FUNCTIONS = None


class _Config:
    _attn_implementation = "flash_attention_2"


class _Attn(nn.Module):
    def __init__(self, *, is_causal=True):
        super().__init__()
        self.config = _Config()
        self.is_causal = is_causal
        self.proj = nn.Linear(4, 4, bias=False)


def _install_fake_flash_attn(monkeypatch):
    module = types.ModuleType("flash_attn")
    calls = {}

    def flash_attn_func(
        q,
        k,
        v,
        dropout_p=0.0,
        softmax_scale=None,
        causal=False,
        window_size=(-1, -1),
        softcap=0.0,
        deterministic=False,
        s_aux=None,
        **kwargs,
    ):
        kwargs.update(
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            deterministic=deterministic,
            s_aux=s_aux,
        )
        calls["func"] = (q, k, v, kwargs)
        return q

    def flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        max_seqlen_q=None,
        max_seqlen_k=None,
        dropout_p=0.0,
        softmax_scale=None,
        causal=False,
        **kwargs,
    ):
        kwargs.update(
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
        )
        calls["varlen"] = (q, k, v, kwargs)
        return q

    def flash_attn_with_kvcache(q, k_cache, v_cache, k, v, cache_seqlens=None, **kwargs):
        kwargs["cache_seqlens"] = cache_seqlens
        calls["kvcache"] = (q, k_cache, v_cache, k, v, kwargs)
        return q

    module.flash_attn_func = flash_attn_func
    module.flash_attn_varlen_func = flash_attn_varlen_func
    module.flash_attn_with_kvcache = flash_attn_with_kvcache
    monkeypatch.setitem(sys.modules, "flash_attn", module)
    return calls


def _qkv(seq=3, heads=2, head_dim=4, batch=1):
    q = torch.randn(batch, heads, seq, head_dim)
    k = torch.randn(batch, heads, seq, head_dim)
    v = torch.randn(batch, heads, seq, head_dim)
    return q, k, v


def test_attention_registry_uses_package_flash_function():
    assert runtime_attention.flash_attn_forward is flash_attention.flash_attn_forward


def test_flash_attention_direct_path(monkeypatch):
    calls = _install_fake_flash_attn(monkeypatch)
    module = _Attn()
    q, k, v = _qkv()
    out, weights = flash_attention.flash_attn_forward(
        module,
        q,
        k,
        v,
        None,
        dropout=0.1,
        scaling=0.5,
        sliding_window=2,
        softcap=10.0,
        s_aux=torch.ones(2),
    )
    assert weights is None
    assert out.shape == (1, 3, 2, 4)
    passed_q, passed_k, passed_v, kwargs = calls["func"]
    assert passed_q.shape == (1, 3, 2, 4)
    assert kwargs["dropout_p"] == 0.1
    assert kwargs["softmax_scale"] == 0.5
    assert kwargs["causal"] is True
    assert kwargs["window_size"] == (1, 1)
    assert kwargs["softcap"] == 10.0
    assert torch.equal(kwargs["s_aux"], torch.ones(2))


def test_flash_attention_casts_fp32_to_module_dtype(monkeypatch):
    calls = _install_fake_flash_attn(monkeypatch)
    module = _Attn().to(torch.float16)
    q, k, v = _qkv()
    flash_attention.flash_attn_forward(module, q, k, v, None)
    passed_q = calls["func"][0]
    assert passed_q.dtype == torch.float16


def test_flash_attention_pads_and_crops_value_head_dim(monkeypatch):
    calls = _install_fake_flash_attn(monkeypatch)
    module = _Attn()
    q = torch.randn(1, 2, 3, 6)
    k = torch.randn(1, 2, 3, 6)
    v = torch.randn(1, 2, 3, 2)
    out, _ = flash_attention.flash_attn_forward(module, q, k, v, None)
    assert calls["func"][2].shape == (1, 3, 2, 6)
    assert out.shape == (1, 3, 2, 2)


def test_flash_attention_unpads_and_repads_padded_tokens(monkeypatch):
    calls = _install_fake_flash_attn(monkeypatch)
    module = _Attn()
    q, k, v = _qkv(seq=3)
    mask = torch.tensor([[True, True, False]])
    out, _ = flash_attention.flash_attn_forward(module, q, k, v, mask)
    passed_q, _, _, kwargs = calls["varlen"]
    assert passed_q.shape == (2, 2, 4)
    assert torch.equal(kwargs["cu_seqlens_q"], torch.tensor([0, 2], dtype=torch.int32))
    assert kwargs["max_seqlen_q"] == 2
    assert out.shape == (1, 3, 2, 4)
    assert torch.equal(out[:, 2], torch.zeros_like(out[:, 2]))


def test_flash_attention_packed_position_ids(monkeypatch):
    calls = _install_fake_flash_attn(monkeypatch)
    module = _Attn()
    q, k, v = _qkv(seq=4)
    position_ids = torch.tensor([[0, 1, 0, 1]])
    out, _ = flash_attention.flash_attn_forward(
        module, q, k, v, None, position_ids=position_ids
    )
    _, _, _, kwargs = calls["varlen"]
    assert torch.equal(kwargs["cu_seqlens_q"], torch.tensor([0, 2, 4], dtype=torch.int32))
    assert kwargs["max_seqlen_q"] == 2
    assert out.shape == (1, 4, 2, 4)


def test_flash_attention_paged_path(monkeypatch):
    calls = _install_fake_flash_attn(monkeypatch)
    module = _Attn()
    q, k, v = _qkv(seq=1)
    k_cache = torch.randn(1, 1, 4, 4)
    v_cache = torch.randn(1, 1, 4, 4)
    out, _ = flash_attention.flash_attn_forward(
        module,
        q,
        k,
        v,
        None,
        block_table=torch.tensor([[0]]),
        cu_seq_lens_k=torch.tensor([0, 2], dtype=torch.int32),
        k_cache=k_cache,
        v_cache=v_cache,
    )
    assert out.shape == (1, 1, 2, 4)
    assert "kvcache" in calls
    _, _, _, _, _, kwargs = calls["kvcache"]
    assert kwargs["cache_seqlens"].tolist() == [1]


def test_flash_attention_warns_for_output_attentions(monkeypatch, caplog):
    _install_fake_flash_attn(monkeypatch)
    module = _Attn()
    q, k, v = _qkv()
    with caplog.at_level("WARNING"):
        flash_attention.flash_attn_forward(module, q, k, v, None, output_attentions=True)
    assert "output_attentions" in caplog.text


def test_flash_attention_rejects_zero_dimension(monkeypatch):
    _install_fake_flash_attn(monkeypatch)
    module = _Attn()
    q = torch.empty(1, 2, 0, 4)
    k = torch.empty(1, 2, 0, 4)
    v = torch.empty(1, 2, 0, 4)
    with pytest.raises(ValueError, match="zero dimension"):
        flash_attention.flash_attn_forward(module, q, k, v, None)


def test_flash_attention_missing_kernel_raises(monkeypatch):
    monkeypatch.setattr(flash_attention, "_import_kernel_module", lambda name: (_ for _ in ()).throw(ImportError(name)))
    monkeypatch.setattr(
        flash_attention,
        "_import_hub_kernel",
        lambda name: (_ for _ in ()).throw(ImportError(f"no hub kernel for {name}")),
    )
    monkeypatch.setattr(flash_attention, "is_flash_attn_2_available", lambda: False)
    module = _Attn()
    q, k, v = _qkv()
    with pytest.raises(ImportError, match="flash_attention_2"):
        flash_attention.flash_attn_forward(module, q, k, v, None)


@pytest.mark.parametrize("version", (2, 3, 4))
def test_requested_flash_generation_reaches_kernel_resolver(monkeypatch, version):
    requested = f"flash_attention_{version}"
    calls = []

    def resolve(implementation):
        calls.append(implementation)
        return (lambda q, k, v, **kwargs: q), None, None

    monkeypatch.setattr(flash_attention, "_import_kernel_module", resolve)
    module = _Attn()
    module.config._attn_implementation = requested
    forward = runtime_attention.ALL_ATTN_FUNCTIONS.get_interface(requested, None)
    forward(module, *_qkv(), None)
    assert calls == [requested]
