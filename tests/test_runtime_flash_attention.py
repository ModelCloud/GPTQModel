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
from gptqmodel.models.ports.runtime.masking import flash_attn_mask
from tests.accelerator_gates import requires_nvidia_cuda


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


@pytest.mark.parametrize("query_length,is_causal", [(4, True), (2, True), (2, False), (1, True)])
def test_compiled_flash_attention_repads_padded_tokens(monkeypatch, query_length, is_causal):
    calls = _install_fake_flash_attn(monkeypatch)
    module = _Attn(is_causal=is_causal)
    q, _, _ = _qkv(seq=query_length, batch=2)
    _, k, v = _qkv(seq=6, batch=2)
    mask = torch.tensor([[False, True, False, True], [False, False, True, True]])

    def forward(query, key, value, attention_mask):
        return flash_attention.flash_attn_forward(module, query, key, value, attention_mask)[0]

    compiled = torch.compile(forward, backend="eager", fullgraph=True)
    for attention_mask in (mask, torch.ones_like(mask)):
        expected = q.transpose(1, 2)
        if query_length == 4 or (query_length > 1 and is_causal):
            expected = torch.where(attention_mask[:, -query_length:, None, None], expected, 0)
        torch.testing.assert_close(forward(q, k, v, attention_mask), expected, rtol=0, atol=0)
        torch.testing.assert_close(compiled(q, k, v, attention_mask), expected, rtol=0, atol=0)
        packed_q, packed_k, _, kwargs = calls["varlen"]
        assert kwargs["cu_seqlens_q"][-1].item() == packed_q.shape[0]
        assert kwargs["cu_seqlens_k"][-1].item() == packed_k.shape[0]


def test_compiled_flash_attention_keeps_padding_out_of_backward(monkeypatch):
    calls = _install_fake_flash_attn(monkeypatch)
    module = _Attn()
    q, k, v = _qkv(seq=3)
    mask = torch.tensor([[False, True, True]])
    q.requires_grad_()

    def forward(query, key, value):
        return flash_attention.flash_attn_forward(module, query, key, value, mask)[0]

    expected = forward(q, k, v)
    compiled = torch.compile(forward, backend="eager")
    actual = compiled(q, k, v)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.sum().backward()
    assert calls["varlen"][0].shape[0] == 2
    torch.testing.assert_close(q.grad, mask[:, None, :, None].expand_as(q).to(q.dtype), rtol=0, atol=0)


def test_compiled_flash_attention_bounds_fixed_shape_workspace(monkeypatch):
    calls = _install_fake_flash_attn(monkeypatch)
    module = _Attn()

    def forward(query, key, value, attention_mask):
        return flash_attention.flash_attn_forward(module, query, key, value, attention_mask)[0]

    compiled = torch.compile(forward, backend="eager")
    q, _, _ = _qkv(seq=1, batch=2)
    for key_length, expected_keys in ((4096, 8192), (4097, 4)):
        _, k, v = _qkv(seq=key_length, batch=2)
        mask = torch.arange(key_length).expand(2, -1) < 2
        expected = forward(q, k, v, mask)
        torch.testing.assert_close(compiled(q, k, v, mask), expected, rtol=0, atol=0)
        assert calls["varlen"][1].shape[0] == expected_keys


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("query_length,is_causal", [(4, True), (2, True), (2, False), (1, True)])
def test_compiled_flash_attention_matches_dense_reference(query_length, is_causal, dtype):
    pytest.importorskip("flash_attn")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires FlashAttention-2 support")
    torch.compiler.reset()
    module = _Attn(is_causal=is_causal)
    q = torch.randn(2, 4, query_length, 64, device="cuda", dtype=dtype) * 0.5
    k = torch.randn(2, 2, 6, 64, device="cuda", dtype=dtype) * 0.5
    v = torch.randn_like(k) * 0.25
    mask = torch.tensor([[False, True, False, True], [False, False, True, True]], device="cuda")

    def forward(query, key, value, attention_mask):
        return flash_attention.flash_attn_forward(module, query, key, value, attention_mask)[0]

    with torch.inference_mode():
        forward(q, k, v, mask)
        compiled = torch.compile(forward, fullgraph=True)
        for attention_mask in (mask, torch.ones_like(mask), torch.zeros_like(mask)):
            expected = torch.zeros_like(q.transpose(1, 2))
            for row, keep in enumerate(attention_mask):
                key_indices = keep.nonzero().flatten()
                query_indices = torch.arange(query_length, device=q.device)
                if query_length == keep.numel() or (query_length > 1 and is_causal):
                    query_indices = query_indices[keep[-query_length:]]
                oracle_q = q[row, :, query_indices].float()
                oracle_k = k[row, :, key_indices].float().repeat_interleave(2, dim=0)
                oracle_v = v[row, :, key_indices].float().repeat_interleave(2, dim=0)
                scores = (oracle_q @ oracle_k.mT) / 8
                if is_causal:
                    causal = key_indices[None, :] <= query_indices[:, None] + keep.numel() - query_length
                    scores = scores.masked_fill(~causal, -torch.inf)
                expected[row, query_indices] = (scores.softmax(dim=-1) @ oracle_v).transpose(0, 1).to(dtype)
            torch.testing.assert_close(compiled(q, k, v, attention_mask), expected, rtol=2e-3, atol=2e-3)


def test_flash_attention_unpadding_traces_without_graph_breaks():
    batch, seq, heads, head_dim = 2, 4, 2, 3
    q = torch.randn(batch, seq, heads, head_dim)
    k = torch.randn(batch, seq, heads, head_dim)
    v = torch.randn(batch, seq, heads, head_dim)
    mask = torch.tensor(
        [
            [False, False, True, True],
            [False, True, True, True],
        ]
    )

    eager = flash_attention._unpad_query_key_value(
        q, k, v, mask, query_length=seq, is_causal=True
    )
    compiled_fn = torch.compile(
        lambda query, key, value, attention_mask: flash_attention._unpad_query_key_value(
            query,
            key,
            value,
            attention_mask,
            query_length=seq,
            is_causal=True,
        ),
        backend="eager",
        fullgraph=True,
    )
    compiled = compiled_fn(q, k, v, mask)

    eager_q, eager_k, eager_v, _, eager_cu_q, eager_cu_k, _, _, _ = eager
    compiled_q, compiled_k, compiled_v, _, compiled_cu_q, compiled_cu_k, _, _, _ = compiled
    valid_tokens = eager_q.shape[0]
    assert compiled_q.shape[0] == batch * seq
    assert torch.equal(compiled_q[:valid_tokens], eager_q)
    assert torch.equal(compiled_k[:valid_tokens], eager_k)
    assert torch.equal(compiled_v[:valid_tokens], eager_v)
    assert compiled_cu_q.tolist() == [0, 2, 5, 7, 8]
    assert compiled_cu_k.tolist() == [0, 2, 5, 7, 8]
    assert torch.equal(compiled_cu_q[: batch + 1], eager_cu_q)
    assert torch.equal(compiled_cu_k[: batch + 1], eager_cu_k)


def test_flash_attention_mask_traces_with_static_cache_mask():
    mask = torch.tensor(
        [
            [False, False, True, True],
            [False, True, True, True],
        ]
    )
    compiled_fn = torch.compile(
        lambda attention_mask: flash_attn_mask(
            2, 1, 4, attention_mask=attention_mask, allow_is_causal_skip=False
        ),
        backend="eager",
        fullgraph=True,
    )
    assert torch.equal(compiled_fn(mask), mask)
    all_valid = torch.ones_like(mask)
    assert torch.equal(compiled_fn(all_valid), all_valid)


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


def test_compiled_flash_attention_keeps_packed_position_boundaries(monkeypatch):
    calls = _install_fake_flash_attn(monkeypatch)
    module = _Attn()
    position_ids = torch.tensor([[0, 1, 0, 1]])

    def forward(q, k, v, attention_mask):
        mask = flash_attn_mask(1, 4, 4, attention_mask=attention_mask)
        return flash_attention.flash_attn_forward(module, q, k, v, mask, position_ids=position_ids)[0]

    compiled = torch.compile(forward, backend="eager")
    inputs = _qkv(seq=4, heads=4, batch=1)
    attention_mask = torch.ones_like(position_ids, dtype=torch.bool)
    expected = forward(*inputs, attention_mask)
    torch.testing.assert_close(compiled(*inputs, attention_mask), expected, rtol=0, atol=0)
    assert calls["varlen"][3]["cu_seqlens_q"].tolist() == [0, 2, 4]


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
