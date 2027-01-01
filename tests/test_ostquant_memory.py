# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Peak-memory bounds and parity checks for OSTQuant training and fusion."""

from __future__ import annotations

import weakref
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization.config import GPTQConfig, OstQuantConfig
from gptqmodel.quantization.ost import apply as ost_apply
from gptqmodel.quantization.ost import fake_quant as fake_quant_mod
from gptqmodel.quantization.ost import optim as ost_optim
from gptqmodel.quantization.ost import stage as ost_stage
from gptqmodel.quantization.ost import state as ost_state
from gptqmodel.quantization.ost import train as ost_train
from gptqmodel.quantization.ost.fake_quant import fake_quantize_weight
from gptqmodel.quantization.ost.state import (
    _layer_weight_tensors,
    build_ost_state,
    effective_outer_parameters,
    fuse_state,
)
from gptqmodel.quantization.quantizer import FitLimits, Quantizer


_MIB = 1 << 20
_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator unavailable"),
    ),
]


def _cpu_peak(fn):
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        result = fn()
    events = [event for event in prof.events() if event.self_cpu_memory_usage != 0]
    events.sort(key=lambda event: (event.time_range.start, event.time_range.end))
    live = 0
    peak = 0
    for event in events:
        live += event.self_cpu_memory_usage
        peak = max(peak, live)
    return peak, result


def _cuda_peak(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    result = fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - before, result


def _peak(device, fn):
    if str(device).startswith("cuda"):
        return _cuda_peak(fn)
    return _cpu_peak(fn)


class _LiveStorageProbe(TorchDispatchMode):
    """Peak live storage bytes of tensors created by one measured call."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }
        self.peak = 0

    def _clean(self):
        for pointer in [key for key, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[pointer]

    def _track(self, result):
        if isinstance(result, torch.Tensor):
            items = [result]
        elif isinstance(result, (tuple, list)):
            items = [item for item in result if isinstance(item, torch.Tensor)]
        else:
            items = []
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            pointer = storage.data_ptr()
            if pointer in self._refs or pointer in self._ignore:
                continue
            self._refs[pointer] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, sum(size for _, size in self._refs.values()))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _live_peak(fn, ignore=()):
    probe = _LiveStorageProbe(ignore)
    with probe:
        result = fn()
    peak = probe.peak
    del result
    return peak


class _Owner:
    lm_head = "lm_head"
    pre_lm_head_norm_module = "model.norm"

    def __init__(self, model, device="cpu"):
        self.model = model
        self._device = torch.device(device)

    def extract_layers_node(self):
        return ["model.layers"]

    def get_input_embeddings_name(self):
        return "model.embed_tokens"

    def get_output_embeddings_name(self):
        return "lm_head"

    def _pre_quantize_device(self):
        return self._device


def _llama_model(vocab_size=64, **config_overrides):
    from transformers import LlamaConfig, LlamaForCausalLM

    config_kwargs = {
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_hidden_layers": 2,
        "tie_word_embeddings": False,
        "attention_bias": True,
        "mlp_bias": True,
    }
    config_kwargs.update(config_overrides)
    config = LlamaConfig(vocab_size=vocab_size, **config_kwargs)
    torch.manual_seed(0)
    model = LlamaForCausalLM(config).float().eval()
    for layer in model.model.layers:
        # The OST state builder uses the ported post-attention norm name.
        proxy = torch.nn.Module()
        proxy.weight = layer.post_attention_layernorm.weight
        layer.post_attn_layernorm = proxy
    return model


def _state(model, *, womi=False):
    device = torch.device(next(model.parameters()).device)
    return build_ost_state(
        _Owner(model, device),
        device=device,
        dtype=next(model.parameters()).dtype,
        seed=1,
        womi=womi,
        bits=4,
        group_size=16,
        sym=True,
        lm_head=False,
    )


def _layer_fixture(
    device,
    *,
    hidden=1024,
    inter=4096,
    heads=8,
    kv_heads=4,
    head_dim=128,
    dtype=torch.float16,
    seed=0,
):
    torch.manual_seed(seed)

    def linear(in_features, out_features):
        return nn.Linear(in_features, out_features, bias=False).to(device=device, dtype=dtype)

    q = linear(hidden, hidden)
    k = linear(hidden, kv_heads * head_dim)
    v = linear(hidden, kv_heads * head_dim)
    o = linear(hidden, hidden)
    gate = linear(hidden, inter)
    up = linear(hidden, inter)
    down = linear(inter, hidden)
    return SimpleNamespace(
        q_proj=q,
        k_proj=k,
        v_proj=v,
        o_proj=o,
        gate_proj=gate,
        up_proj=up,
        down_proj=down,
        hidden_size=hidden,
        intermediate_size=inter,
        attn_heads=heads,
        kv_heads=kv_heads,
        kv_groups=heads // kv_heads,
        head_dim=head_dim,
        w_in=torch.rand(hidden, device=device, dtype=torch.float32) + 0.5,
        w_post=torch.rand(hidden, device=device, dtype=torch.float32) + 0.5,
        r_ov=torch.eye(head_dim, device=device, dtype=torch.float32).repeat(kv_heads, 1, 1),
        s_norm_qkv=torch.rand(hidden, device=device, dtype=torch.float32) + 0.5,
        s_norm_upgate=torch.rand(hidden, device=device, dtype=torch.float32) + 0.5,
        s_qk=torch.rand(kv_heads * (head_dim // 2), device=device, dtype=torch.float32) + 0.5,
        s_ov=torch.rand(kv_heads * head_dim, device=device, dtype=torch.float32) + 0.5,
        s_up_down=torch.rand(inter, device=device) + 0.5,
    )


def _outer_state(device, *, vocab, hidden, dtype):
    torch.manual_seed(0)
    embedding = nn.Embedding(vocab, hidden).to(device=device, dtype=dtype)
    head = nn.Linear(hidden, vocab, bias=False).to(device=device, dtype=dtype)
    model = nn.Module()
    model.embed_tokens = embedding
    model.lm_head = head
    torch.manual_seed(1)
    r_res = torch.randn(hidden, hidden, device=device, dtype=torch.float32) * 0.02
    w_final = torch.rand(hidden, device=device, dtype=torch.float32) + 0.5
    return SimpleNamespace(
        model=model,
        embedding_name="embed_tokens",
        head_name="lm_head",
        embedding_weight_name="embed_tokens.weight",
        head_weight_name="lm_head.weight",
        final_norm_weight_name="norm.weight",
        hidden_size=hidden,
        dtype=dtype,
        device=torch.device(device),
        r_res=r_res,
        w_final=w_final,
        bits=4,
        group_size=-1,
        sym=True,
        mse=0.0,
        grid_budget=None,
    )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("group_size", "mse"),
    [(-1, 0.0), (128, 2.4)],
    ids=["plain", "mse"],
)
def test_fake_quant_scratch_is_bounded(device, group_size, mse):
    weight = torch.randn(4096, 4096, dtype=torch.float16, device=device)
    peak, _ = _peak(
        device,
        lambda: fake_quantize_weight(
            weight, bits=4, group_size=group_size, sym=True, mse=mse
        ),
    )
    assert peak <= 160 * _MIB, f"fake-quant scratch {peak / _MIB:.1f} MiB exceeded 160 MiB"


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("mse", [0.0, 2.4])
def test_fake_quant_chunking_matches_group_reference(device, mse, monkeypatch):
    if hasattr(fake_quant_mod, "_FAKE_QUANT_CHUNK_ELEMENTS"):
        monkeypatch.setattr(fake_quant_mod, "_FAKE_QUANT_CHUNK_ELEMENTS", 256)
    if hasattr(fake_quant_mod, "_FAKE_QUANT_MSE_BUDGET_BYTES"):
        monkeypatch.setattr(fake_quant_mod, "_FAKE_QUANT_MSE_BUDGET_BYTES", 1 << 20)
    torch.manual_seed(3)
    weight = torch.randn(8, 64, dtype=torch.float16, device=device)
    weight[:, ::8] *= 6

    qcfg = GPTQConfig(bits=4, group_size=16, sym=True, mse=mse)
    quantizer = Quantizer(qcfg)
    quantizer.configure(perchannel=True)
    expected_groups = []
    for chunk in weight.split(16, dim=1):
        work = chunk.float()
        quantizer.fit_weight(work, FitLimits.for_dtype(weight.dtype))
        expected_groups.append(quantizer.quantize(work).to(weight.dtype))
    expected = torch.cat(expected_groups, dim=1)

    actual = fake_quantize_weight(weight, bits=4, group_size=16, sym=True, mse=mse)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("group_size", [-1, 16])
def test_fake_quant_mse_budget_cap_matches_explicit_budgets(device, group_size):
    torch.manual_seed(4)
    weight = torch.randn(8, 64, dtype=torch.float16, device=device)
    weight[:, ::8] *= 6
    expected = fake_quantize_weight(
        weight,
        bits=4,
        group_size=group_size,
        sym=True,
        mse=2.4,
        grid_budget=256 * _MIB,
    )
    for budget in (None, 0, 1 << 20, 16 << 20):
        actual = fake_quantize_weight(
            weight,
            bits=4,
            group_size=group_size,
            sym=True,
            mse=2.4,
            grid_budget=budget,
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("fake_quant", "bound_mib"),
    [(False, 75), (True, 130)],
    ids=["plain", "fake-quant"],
)
def test_layer_weight_scratch_is_bounded(device, fake_quant, bound_mib):
    layer = _layer_fixture(device)
    r_res = torch.eye(layer.hidden_size, device=device, dtype=torch.float32)
    peak, _ = _peak(
        device,
        lambda: _layer_weight_tensors(
            layer,
            r_res,
            layer.s_norm_qkv,
            layer.s_norm_upgate,
            layer.s_qk,
            layer.s_ov,
            layer.s_up_down,
            layer.r_ov,
            fake_quant=fake_quant,
            bits=4,
            group_size=128,
            sym=True,
            mse=0.0,
            grid_budget=None,
        ),
    )
    assert peak <= bound_mib * _MIB, f"layer weight scratch {peak / _MIB:.1f} MiB exceeded {bound_mib} MiB"


@pytest.mark.parametrize("device", _DEVICES)
def test_fake_quant_ste_scratch_is_bounded(device):
    """The straight-through residual must not allocate a full weight plane."""

    weight = torch.randn(4096, 11008, dtype=torch.float16, device=device)
    peak = _live_peak(
        lambda: fake_quantize_weight(
            weight, bits=4, group_size=-1, sym=True
        ),
        ignore=[weight],
    )
    assert peak <= 140 * _MIB, (
        f"fake-quant straight-through scratch {peak / _MIB:.1f} MiB exceeded 140 MiB"
    )


@pytest.mark.parametrize(
    ("device", "hidden", "inter", "heads", "kv_heads", "plain_bound", "fake_bound"),
    [
        ("cpu", 1024, 4096, 8, 4, 52, 67),
        pytest.param(
            "cuda",
            4096,
            11008,
            32,
            8,
            400,
            450,
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="accelerator unavailable"
            ),
        ),
    ],
)
def test_layer_weight_ordered_tiling_scratch_is_bounded(
    device, hidden, inter, heads, kv_heads, plain_bound, fake_bound
):
    """Projection preallocation and large-first ordering bound layer scratch."""

    layer = _layer_fixture(
        device,
        hidden=hidden,
        inter=inter,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=128,
        dtype=torch.float16,
    )
    r_res = torch.eye(hidden, device=device, dtype=torch.float32)
    ignore = [
        layer.q_proj.weight,
        layer.k_proj.weight,
        layer.v_proj.weight,
        layer.o_proj.weight,
        layer.gate_proj.weight,
        layer.up_proj.weight,
        layer.down_proj.weight,
        layer.w_in,
        layer.w_post,
        layer.r_ov,
        layer.s_norm_qkv,
        layer.s_norm_upgate,
        layer.s_qk,
        layer.s_ov,
        layer.s_up_down,
        r_res,
    ]
    for fake_quant, bound_mib in ((False, plain_bound), (True, fake_bound)):
        peak = _live_peak(
            lambda: _layer_weight_tensors(
                layer,
                r_res,
                layer.s_norm_qkv,
                layer.s_norm_upgate,
                layer.s_qk,
                layer.s_ov,
                layer.s_up_down,
                layer.r_ov,
                fake_quant=fake_quant,
                bits=4,
                group_size=128,
                sym=True,
                mse=0.0,
                grid_budget=None,
            ),
            ignore=ignore,
        )
        assert peak <= bound_mib * _MIB, (
            f"layer weight scratch {peak / _MIB:.1f} MiB exceeded "
            f"{bound_mib} MiB (fake_quant={fake_quant})"
        )


@pytest.mark.parametrize("device", _DEVICES)
def test_fake_quant_ste_chunking_matches_reference_and_gradient(
    device, monkeypatch
):
    torch.manual_seed(7)
    dense = torch.randn(24, 40, dtype=torch.float16, device=device)
    strided_source = torch.randn(48, 80, dtype=torch.float16, device=device)
    strided = strided_source[::2, ::2]
    expected = [
        fake_quantize_weight(value, bits=4, group_size=8, sym=True)
        for value in (dense, strided)
    ]
    monkeypatch.setattr(fake_quant_mod, "_FAKE_QUANT_CHUNK_ELEMENTS", 40)

    for weight, reference in zip((dense, strided), expected, strict=True):
        control = fake_quantize_weight(weight, bits=4, group_size=8, sym=True)
        assert not control.requires_grad
        torch.testing.assert_close(control, reference, rtol=0, atol=0)

    dense_leaf = dense.detach().clone().requires_grad_(True)
    actual = fake_quantize_weight(dense_leaf, bits=4, group_size=8, sym=True)
    torch.testing.assert_close(actual.detach(), expected[0], rtol=0, atol=0)
    grad_out = torch.randn_like(actual)
    actual.backward(grad_out)
    torch.testing.assert_close(dense_leaf.grad, grad_out, rtol=0, atol=0)

    strided_leaf = strided_source.detach().clone().requires_grad_(True)
    actual = fake_quantize_weight(
        strided_leaf[::2, ::2], bits=4, group_size=8, sym=True
    )
    torch.testing.assert_close(actual.detach(), expected[1], rtol=0, atol=0)
    grad_out = torch.randn_like(actual)
    actual.backward(grad_out)
    expected_grad = torch.zeros_like(strided_leaf)
    expected_grad[::2, ::2] = grad_out
    torch.testing.assert_close(strided_leaf.grad, expected_grad, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("device", "bound_mib"),
    [
        ("cpu", 140),
        pytest.param(
            "cuda",
            72,
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="accelerator unavailable"
            ),
        ),
    ],
)
def test_fuse_state_does_not_retain_all_layer_projections(device, bound_mib):
    model = _llama_model(
        vocab_size=512,
        hidden_size=2048,
        intermediate_size=4096,
        num_attention_heads=16,
        num_key_value_heads=8,
        num_hidden_layers=1,
        attention_bias=False,
        mlp_bias=False,
    )
    model.to(device=device, dtype=torch.float16)
    state = _state(model)

    rollback = []

    def fuse():
        rollback.append(fuse_state(state, model))

    peak, _ = _peak(device, fuse)
    rollback[0]()
    assert peak <= bound_mib * _MIB, (
        f"fuse_state scratch {peak / _MIB:.1f} MiB exceeded {bound_mib} MiB"
    )


@pytest.mark.parametrize(
    ("device", "bound_mib"),
    [
        ("cpu", 60),
        pytest.param(
            "cuda",
            64,
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="accelerator unavailable"
            ),
        ),
    ],
)
def test_apply_verification_scratch_is_bounded(device, bound_mib):
    model = _llama_model(
        vocab_size=32768,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=1,
        tie_word_embeddings=False,
        attention_bias=False,
        mlp_bias=False,
    )
    model.to(device=device, dtype=torch.float16)
    owner = _Owner(model, device)
    owner.quantize_config = OstQuantConfig(
        group_size=-1,
        ost_steps=0,
        ost_womi=False,
        ost_stage_fused_checkpoint=False,
        ost_micro_batch_size=1,
    )
    tokens = torch.arange(1, 257, device=device).unsqueeze(0)
    batch = {"input_ids": tokens, "attention_mask": torch.ones_like(tokens)}

    peak, stats = _peak(device, lambda: ost_apply.apply_ostquant(owner, [batch]))
    assert stats["neutrality_relative_error"] < 1e-2
    assert peak <= bound_mib * _MIB, (
        f"apply_ostquant scratch {peak / _MIB:.1f} MiB exceeded {bound_mib} MiB"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator unavailable")
def test_womi_covariance_scratch_is_bounded():
    width, rows = 2048, 4096
    torch.manual_seed(0)
    projections = [torch.randn(rows, width, dtype=torch.float16, device="cuda")]
    generator = torch.Generator().manual_seed(1)
    peak, _ = _peak(
        "cuda",
        lambda: ost_state._womi_matrix(
            projections,
            width=width,
            generator=generator,
            device=torch.device("cuda"),
            dtype=torch.float32,
        ),
    )
    assert peak <= 115 * _MIB, f"WOMI scratch {peak / _MIB:.1f} MiB exceeded 115 MiB"


def _layer_reference(layer, r_res, *, work=torch.float64):
    r = r_res.to(work)
    w_in = layer.w_in.to(work)
    w_post = layer.w_post.to(work)
    s_norm_qkv = layer.s_norm_qkv.to(work)
    s_norm_upgate = layer.s_norm_upgate.to(work)
    s_qk = layer.s_qk.to(work)
    half = s_qk.reshape(layer.kv_heads, layer.head_dim // 2)
    s_qk = torch.cat((half, half), dim=-1).reshape(-1)
    s_ov = layer.s_ov.to(work)
    s_up_down = layer.s_up_down.to(work)
    r_ov = layer.r_ov.to(work)

    def expand_kv(vector):
        return (
            vector.reshape(layer.kv_heads, 1, layer.head_dim)
            .expand(layer.kv_heads, layer.kv_groups, layer.head_dim)
            .reshape(-1)
        )

    s_qk_expanded = expand_kv(s_qk)
    s_ov_expanded = expand_kv(s_ov)
    q_weight = ((layer.q_proj.weight.to(work) * w_in) / s_qk_expanded.view(-1, 1)) @ r
    q_weight = q_weight * s_norm_qkv
    k_weight = ((layer.k_proj.weight.to(work) * w_in) * s_qk.view(-1, 1)) @ r
    k_weight = k_weight * s_norm_qkv
    v_weight = ((layer.v_proj.weight.to(work) * w_in) / s_ov.view(-1, 1)) @ r
    v_weight = v_weight * s_norm_qkv
    v_weight = v_weight.reshape(layer.kv_heads, layer.head_dim, layer.hidden_size)
    v_weight = torch.matmul(r_ov.transpose(-1, -2), v_weight).reshape(-1, layer.hidden_size)
    o_weight = layer.o_proj.weight.to(work) * s_ov_expanded.view(1, -1)
    o_weight = o_weight.reshape(
        layer.hidden_size,
        layer.kv_heads,
        layer.kv_groups,
        layer.head_dim,
    )
    o_weight = torch.einsum("hkgi,kij->hkgj", o_weight, r_ov)
    o_weight = o_weight.reshape(layer.hidden_size, -1)
    o_weight = r.transpose(0, 1) @ o_weight
    gate_weight = ((layer.gate_proj.weight.to(work) * w_post) @ r) * s_norm_upgate
    up_weight = ((layer.up_proj.weight.to(work) * w_post) / s_up_down.view(-1, 1)) @ r
    up_weight = up_weight * s_norm_upgate
    down_weight = r.transpose(0, 1) @ (layer.down_proj.weight.to(work) * s_up_down.view(1, -1))
    return q_weight, k_weight, v_weight, o_weight, gate_weight, up_weight, down_weight


@pytest.mark.parametrize("device", _DEVICES)
def test_layer_weight_tensors_match_fp64_oracle(device):
    layer = _layer_fixture(
        device,
        hidden=8,
        inter=16,
        heads=2,
        kv_heads=1,
        head_dim=4,
        dtype=torch.float32,
        seed=7,
    )
    torch.manual_seed(9)
    r_res = torch.randn(8, 8, device=device, dtype=torch.float32)
    actual = _layer_weight_tensors(
        layer,
        r_res,
        layer.s_norm_qkv,
        layer.s_norm_upgate,
        layer.s_qk,
        layer.s_ov,
        layer.s_up_down,
        layer.r_ov,
        fake_quant=False,
        bits=4,
        group_size=16,
        sym=True,
    )
    expected = _layer_reference(layer, r_res)
    for value, reference in zip(actual, expected):
        torch.testing.assert_close(value.double(), reference, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_layer_weight_chunked_matches_full_width(device, dtype, monkeypatch):
    """Small tiles must reproduce the full-width effective layer bitwise."""

    layer = _layer_fixture(
        device,
        hidden=16,
        inter=32,
        heads=4,
        kv_heads=2,
        head_dim=4,
        dtype=dtype,
        seed=7,
    )
    torch.manual_seed(9)
    r_res = torch.randn(16, 16, device=device, dtype=torch.float32)
    kwargs = {"fake_quant": False, "bits": 4, "group_size": 8, "sym": True}

    full = _layer_weight_tensors(
        layer,
        r_res,
        layer.s_norm_qkv,
        layer.s_norm_upgate,
        layer.s_qk,
        layer.s_ov,
        layer.s_up_down,
        layer.r_ov,
        **kwargs,
    )
    if hasattr(ost_state, "_LAYER_CHUNK_ELEMENTS"):
        monkeypatch.setattr(ost_state, "_LAYER_CHUNK_ELEMENTS", 16)
    chunked = _layer_weight_tensors(
        layer,
        r_res,
        layer.s_norm_qkv,
        layer.s_norm_upgate,
        layer.s_qk,
        layer.s_ov,
        layer.s_up_down,
        layer.r_ov,
        **kwargs,
    )
    for value, reference in zip(chunked, full):
        # Different row-tile GEMM shapes can round the last bit differently.
        torch.testing.assert_close(value, reference, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", _DEVICES)
def test_fuse_state_matches_layer_effective_weights(device):
    """In-place destination fusion must equal the non-fused effective layer."""

    model = _llama_model()
    model.to(device)
    state = _state(model)
    expected = {
        "q": _layer_weight_tensors(
            state.layers[0],
            state.r_res,
            state.layers[0].s_norm_qkv,
            state.layers[0].s_norm_upgate,
            state.layers[0].s_qk,
            state.layers[0].s_ov,
            state.layers[0].s_up_down,
            state.layers[0].r_ov,
            fake_quant=False,
            bits=state.bits,
            group_size=state.group_size,
            sym=state.sym,
        )
    }
    rollback = fuse_state(state, model)
    try:
        layer = state.layers[0]
        actual = (
            layer.q_proj.weight,
            layer.k_proj.weight,
            layer.v_proj.weight,
            layer.o_proj.weight,
            layer.gate_proj.weight,
            layer.up_proj.weight,
            layer.down_proj.weight,
        )
        for value, reference in zip(actual, expected["q"]):
            torch.testing.assert_close(value, reference, rtol=0, atol=0)
    finally:
        rollback()


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("mse", [0.0, 2.4])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_layer_weight_fake_quant_matches_reference(device, mse, dtype):
    layer = _layer_fixture(
        device,
        hidden=8,
        inter=16,
        heads=2,
        kv_heads=1,
        head_dim=4,
        dtype=dtype,
        seed=7,
    )
    torch.manual_seed(9)
    r_res = torch.randn(8, 8, device=device, dtype=torch.float32)
    actual = _layer_weight_tensors(
        layer,
        r_res,
        layer.s_norm_qkv,
        layer.s_norm_upgate,
        layer.s_qk,
        layer.s_ov,
        layer.s_up_down,
        layer.r_ov,
        fake_quant=True,
        bits=4,
        group_size=4,
        sym=True,
        mse=mse,
    )
    references = _layer_reference(layer, r_res, work=torch.float32)
    expected = tuple(
        fake_quantize_weight(
            reference.to(layer.q_proj.weight.dtype),
            bits=4,
            group_size=4,
            sym=True,
            mse=mse,
        )
        for reference in references
    )
    for value, reference in zip(actual, expected):
        torch.testing.assert_close(value, reference, rtol=0, atol=0)


@pytest.mark.parametrize("device", _DEVICES)
def test_outer_transform_scratch_is_bounded(device):
    state = _outer_state(device, vocab=32768, hidden=512, dtype=torch.float16)
    peak, _ = _peak(
        device,
        lambda: effective_outer_parameters(state, fake_quant=False, include_head=False),
    )
    assert peak <= 145 * _MIB, f"outer transform scratch {peak / _MIB:.1f} MiB exceeded 145 MiB"


@pytest.mark.parametrize("device", _DEVICES)
def test_outer_transform_matches_fp64_oracle(device, monkeypatch):
    if hasattr(ost_state, "_OUTER_CHUNK_ELEMENTS"):
        monkeypatch.setattr(ost_state, "_OUTER_CHUNK_ELEMENTS", 1024)
    state = _outer_state(device, vocab=128, hidden=64, dtype=torch.float32)
    actual = effective_outer_parameters(state, fake_quant=False, include_head=False)
    embedding = state.model.get_submodule("embed_tokens").weight
    head = state.model.get_submodule("lm_head").weight
    r_res = state.r_res.double()
    expected_embedding = (embedding.double() @ r_res).float()
    expected_head = ((head.double() * state.w_final.double()) @ r_res).float()
    torch.testing.assert_close(actual["embed_tokens.weight"], expected_embedding, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(actual["lm_head.weight"], expected_head, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", _DEVICES)
def test_outer_transform_uses_state_storage_dtype(device):
    state = _outer_state(device, vocab=128, hidden=64, dtype=torch.float32)
    embedding = state.model.get_submodule("embed_tokens")
    head = state.model.get_submodule("lm_head")
    embedding.weight = torch.nn.Parameter(
        embedding.weight.detach().to(torch.float16), requires_grad=False
    )
    head.weight = torch.nn.Parameter(
        head.weight.detach().to(torch.float16), requires_grad=False
    )
    actual = effective_outer_parameters(state, fake_quant=False, include_head=False)
    r_res = state.r_res.double()
    expected_embedding = (
        embedding.weight.detach().double() @ r_res
    ).to(state.dtype)
    expected_head = (
        (head.weight.detach().double() * state.w_final.double()) @ r_res
    ).to(state.dtype)
    for name, expected in (
        ("embed_tokens.weight", expected_embedding),
        ("lm_head.weight", expected_head),
    ):
        actual_value = actual[name]
        assert actual_value.dtype == state.dtype
        torch.testing.assert_close(
            actual_value.double(), expected.double(), rtol=1e-5, atol=1e-5
        )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("group_size", [-1, 16])
def test_outer_fake_quant_chunking_matches_full_transform(device, group_size, monkeypatch):
    state = _outer_state(device, vocab=64, hidden=32, dtype=torch.float32)
    state.group_size = group_size
    full_plain = effective_outer_parameters(state, fake_quant=False, include_head=True)
    full_quant = effective_outer_parameters(state, fake_quant=True, include_head=True)
    expected_head = fake_quantize_weight(
        full_plain["lm_head.weight"],
        bits=state.bits,
        group_size=group_size,
        sym=state.sym,
        mse=state.mse,
    )
    torch.testing.assert_close(
        full_quant["lm_head.weight"], expected_head, rtol=0, atol=0
    )
    if hasattr(ost_state, "_OUTER_CHUNK_ELEMENTS"):
        monkeypatch.setattr(ost_state, "_OUTER_CHUNK_ELEMENTS", 64)
    chunked_plain = effective_outer_parameters(state, fake_quant=False, include_head=True)
    chunked_quant = effective_outer_parameters(state, fake_quant=True, include_head=True)
    for name in ("embed_tokens.weight", "lm_head.weight"):
        torch.testing.assert_close(
            chunked_plain[name], full_plain[name], rtol=1e-5, atol=1e-5
        )
    expected_chunked_head = fake_quantize_weight(
        chunked_plain["lm_head.weight"],
        bits=state.bits,
        group_size=group_size,
        sym=state.sym,
        mse=state.mse,
    )
    torch.testing.assert_close(
        chunked_quant["lm_head.weight"], expected_chunked_head, rtol=0, atol=0
    )


@pytest.mark.parametrize("device", _DEVICES)
def test_fuse_state_outer_rotation_matches_fp64_oracle(device):
    model = _llama_model()
    model.to(device)
    state = _state(model)
    embedding = model.get_submodule("model.embed_tokens")
    head = model.get_submodule("lm_head")
    embedding_before = embedding.weight.detach().double().clone()
    head_before = head.weight.detach().double().clone()
    r_res = state.r_res.detach().double()
    expected_embedding = (embedding_before @ r_res).to(embedding.weight.dtype)
    expected_head = (
        (head_before * state.w_final.double()) @ r_res
    ).to(head.weight.dtype)
    rollback = fuse_state(state, model)
    try:
        torch.testing.assert_close(
            embedding.weight.double(), expected_embedding.double(), rtol=1e-5, atol=1e-5
        )
        torch.testing.assert_close(
            head.weight.double(), expected_head.double(), rtol=1e-5, atol=1e-5
        )
    finally:
        rollback()


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator unavailable"),
        ),
    ],
)
def test_project_stiefel_scratch_is_bounded_and_matches_reference(device):
    torch.manual_seed(0)
    param = torch.randn(2048, 2048, device=device)
    gradient = torch.randn(2048, 2048, device=device)
    peak, actual = _peak(device, lambda: ost_optim.project_stiefel(gradient, param))
    assert peak <= 44 * _MIB, f"project_stiefel scratch {peak / _MIB:.1f} MiB exceeded 44 MiB"
    normal = torch.matmul(param.transpose(-1, -2), gradient)
    symmetric = 0.5 * (normal + normal.transpose(-1, -2))
    expected = gradient - torch.matmul(param, symmetric)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _reference_optimizer_step(param, moment, variance, gradient, *, step, lr, beta1, beta2, eps):
    param_work = param.to(torch.float32)
    normal = torch.matmul(param_work.transpose(-1, -2), gradient)
    symmetric = 0.5 * (normal + normal.transpose(-1, -2))
    tangent = gradient - torch.matmul(param_work, symmetric)
    moment.mul_(beta1).add_(tangent, alpha=1.0 - beta1)
    norm_sq = tangent.square().sum(dim=(-2, -1), keepdim=True)
    variance.mul_(beta2).add_(norm_sq, alpha=1.0 - beta2)
    bias1 = 1.0 - beta1**step
    bias2 = 1.0 - beta2**step
    update = (moment / bias1) / ((variance / bias2).sqrt_().add_(eps))
    retracted = ost_optim.retract_qr(param_work, -lr * update)
    param.copy_(retracted.to(param.dtype))
    moment.copy_(ost_optim.project_stiefel(moment, retracted))
    return retracted


def test_optimizer_step_matches_reference_algorithm():
    torch.manual_seed(0)
    size = 8
    heads = 2
    q, _ = torch.linalg.qr(torch.randn(heads, size, size))
    rotation = torch.nn.Parameter(q.clone())
    scaling = torch.nn.Parameter(torch.rand(heads, size) + 0.5)
    gradient = torch.randn_like(rotation)
    scaling_gradient = torch.randn_like(scaling)
    initial_scaling = scaling.detach().clone()

    rotation.grad = gradient.clone()
    scaling.grad = scaling_gradient.clone()
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    rotation_lr = 0.02
    scaling_lr = 0.002
    optimizer = ost_optim.OstOptimizer(
        [("r", rotation)],
        [("s", scaling)],
        rotation_learning_rate=rotation_lr,
        scaling_learning_rate=scaling_lr,
        betas=(beta1, beta2),
        eps=eps,
    )
    optimizer.step(3)

    reference_rotation = q.clone()
    moment = torch.zeros_like(reference_rotation)
    variance = torch.zeros(heads, 1, 1)
    expected_rotation = _reference_optimizer_step(
        reference_rotation,
        moment,
        variance,
        gradient,
        step=1,
        lr=rotation_lr,
        beta1=beta1,
        beta2=beta2,
        eps=eps,
    )
    torch.testing.assert_close(rotation.detach(), expected_rotation, rtol=1e-6, atol=1e-7)
    assert optimizer.orthogonality_error() < 1e-5

    reference_scaling = initial_scaling.clone()
    scaling_moment = torch.zeros_like(reference_scaling)
    scaling_variance = torch.zeros_like(reference_scaling)
    scaling_moment.mul_(beta1).add_(scaling_gradient, alpha=1.0 - beta1)
    scaling_variance.mul_(beta2).addcmul_(scaling_gradient, scaling_gradient, value=1.0 - beta2)
    update = (scaling_moment / (1.0 - beta1**1)) / ((scaling_variance / (1.0 - beta2**1)).sqrt_().add_(eps))
    reference_scaling.add_(-scaling_lr * update.to(reference_scaling.dtype))
    reference_scaling.clamp_(min=1e-3)
    torch.testing.assert_close(scaling.detach(), reference_scaling, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize(
    ("device", "bound_mib"),
    [
        ("cpu", 20),
        pytest.param(
            "cuda",
            32,
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="accelerator unavailable"
            ),
        ),
    ],
)
def test_optimizer_step_scratch_is_bounded(device, bound_mib):
    torch.manual_seed(0)
    size = 1024
    orthogonal, _ = torch.linalg.qr(
        torch.randn(size, size, device=device, dtype=torch.float32)
    )
    rotation = torch.nn.Parameter(orthogonal)
    gradient = torch.randn_like(rotation)
    optimizer = ost_optim.OstOptimizer(
        [("rotation", rotation)],
        [],
        rotation_learning_rate=0.02,
        scaling_learning_rate=0.0,
    )

    def step():
        rotation.grad = gradient.clone()
        optimizer._step = 0
        optimizer.step(2)

    peak, _ = _peak(device, step)
    assert peak <= bound_mib * _MIB, (
        f"optimizer step scratch {peak / _MIB:.1f} MiB exceeded {bound_mib} MiB"
    )


@pytest.mark.parametrize("device", _DEVICES)
def test_large_retraction_matches_householder_oracle(device):
    torch.manual_seed(0)
    size = 256
    param, _ = torch.linalg.qr(
        torch.randn(size, size, device=device, dtype=torch.float32)
    )
    step = 0.01 * torch.randn_like(param)
    expected_q, expected_r = torch.linalg.qr(param + step, mode="reduced")
    signs = torch.where(
        torch.diagonal(expected_r) < 0,
        -torch.ones(size, device=device),
        torch.ones(size, device=device),
    )
    expected = expected_q * signs.unsqueeze(0)
    actual = ost_optim.retract_qr(param, step)
    dots = (expected.transpose(0, 1) @ actual).diagonal()
    actual = actual * torch.where(
        dots < 0, -torch.ones_like(dots), torch.ones_like(dots)
    ).unsqueeze(0)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    identity = torch.eye(size, device=device)
    torch.testing.assert_close(
        actual.transpose(0, 1) @ actual,
        identity,
        rtol=1e-5,
        atol=1e-5,
    )


@pytest.mark.parametrize("device", _DEVICES)
def test_retraction_falls_back_for_ill_conditioned_matrix(device):
    size = 256
    param = torch.ones(size, size, device=device, dtype=torch.float32)
    step = torch.ones_like(param)
    actual = ost_optim.retract_qr(param, step)
    identity = torch.eye(size, device=device)
    torch.testing.assert_close(
        actual.transpose(0, 1) @ actual,
        identity,
        rtol=1e-4,
        atol=1e-4,
    )


@pytest.mark.parametrize("device", _DEVICES)
def test_teacher_topk_bundle_and_cached_loss_match_independent_oracle(device):
    torch.manual_seed(5)
    teacher = torch.randn(2, 9, 37, device=device)
    # A top-k boundary tie and masked padding exercise the stable tie rule.
    teacher[0, 2, 10] = teacher[0, 2, 20]
    student = torch.randn(2, 9, 37, device=device, requires_grad=True)
    mask = torch.ones(2, 9, dtype=torch.bool, device=device)
    mask[0, 1:4] = False
    mask[1, -2:] = False
    valid_tokens = int(mask.sum().item())
    top_k = 7

    values, indices = ost_train._teacher_topk_bundle(
        teacher, mask, valid_tokens, top_k
    )
    assert values.shape == (valid_tokens, top_k)
    assert indices.shape == (valid_tokens, top_k)
    teacher_rows = teacher.reshape(-1, teacher.shape[-1])[mask.reshape(-1)]
    expected_indices = teacher_rows.argsort(dim=-1, descending=True, stable=True)[:, :top_k]
    expected_values = teacher_rows.gather(-1, expected_indices)
    torch.testing.assert_close(values, expected_values, rtol=0, atol=0)
    assert torch.equal(indices, expected_indices)

    loss = ost_train._kl_top_cached_loss(student, mask, (values, indices))
    reference_loss = ost_train.kl_top_loss(student, teacher, mask, top_k=top_k)
    torch.testing.assert_close(loss, reference_loss, rtol=0, atol=0)
    loss.backward()

    reference_student = student.detach().clone().requires_grad_(True)
    gathered = reference_student.reshape(-1, reference_student.shape[-1])[
        mask.reshape(-1)
    ].gather(-1, expected_indices)
    expected_loss = torch.nn.functional.kl_div(
        torch.log_softmax(gathered.float(), dim=-1),
        torch.softmax(expected_values.float(), dim=-1),
        reduction="sum",
    ) / valid_tokens
    expected_loss.backward()
    torch.testing.assert_close(student.grad, reference_student.grad, rtol=1e-5, atol=1e-6)


def test_teacher_topk_bundle_ignores_padding_only_rows():
    teacher = torch.randn(1, 2, 8)
    student = torch.randn(1, 2, 8, requires_grad=True)
    mask = torch.zeros(1, 2, dtype=torch.bool)
    values, indices = ost_train._teacher_topk_bundle(teacher, mask, 0, 4)
    assert values.shape == (0, 4)
    assert indices.shape == (0, 4)
    loss = ost_train._kl_top_cached_loss(student, mask, (values, indices))
    assert loss.item() == 0.0
    loss.backward()
    assert torch.equal(student.grad, torch.zeros_like(student))


def _training_case(device, *, vocab_size=64, sequence_length=32):
    model = _llama_model(vocab_size=vocab_size)
    model.to(device)
    state = build_ost_state(
        _Owner(model, device),
        device=torch.device(device),
        dtype=next(model.parameters()).dtype,
        seed=1,
        womi=True,
        bits=2,
        group_size=-1,
        sym=True,
        lm_head=False,
    )
    tokens = torch.arange(1, sequence_length + 1).unsqueeze(0) % min(vocab_size, 60)
    batch = {
        "input_ids": tokens,
        "attention_mask": torch.ones_like(tokens),
    }
    return model, state, [batch]


def _train(model, state, batches, device, *, teacher_cache):
    return ost_train.train_ost_transforms(
        state,
        model,
        batches,
        steps=1,
        learning_rate=0.01,
        scaling_learning_rate=0.01,
        top_k=8,
        seed=7,
        device=torch.device(device),
        batch_size=1,
        micro_batch_size=1,
        padding_side="right",
        pad_token_id=0,
        teacher_cache=teacher_cache,
        teacher_cache_max_mb=2048,
    )


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator unavailable"),
        ),
    ],
)
def test_training_releases_full_teacher_logits_before_student_forward(monkeypatch, device):
    model, state, batches = _training_case(device)
    references = []
    original_extract = ost_train._extract_logits

    def record_extract(outputs):
        logits = original_extract(outputs)
        references.append(weakref.ref(logits))
        return logits

    student_started_with_teacher_alive = []

    def check_student_forward(module, args, kwargs):
        if references:
            student_started_with_teacher_alive.append(references[0]() is not None)

    handle = model.register_forward_pre_hook(check_student_forward, with_kwargs=True)
    monkeypatch.setattr(ost_train, "_extract_logits", record_extract)
    try:
        _train(model, state, batches, device, teacher_cache="none")
    finally:
        handle.remove()

    assert len(references) == 2
    assert student_started_with_teacher_alive == [False]


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator unavailable"),
        ),
    ],
)
def test_uncached_training_does_not_hold_full_teacher_logits(device):
    vocab_size = 131072
    sequence_length = 32

    model_none, state_none, batches_none = _training_case(
        device, vocab_size=vocab_size, sequence_length=sequence_length
    )
    model_auto, state_auto, batches_auto = _training_case(
        device, vocab_size=vocab_size, sequence_length=sequence_length
    )
    peak_none, _ = _peak(device, lambda: _train(model_none, state_none, batches_none, device, teacher_cache="none"))
    peak_auto, _ = _peak(device, lambda: _train(model_auto, state_auto, batches_auto, device, teacher_cache="auto"))

    assert peak_none <= peak_auto + 4 * _MIB, (
        f"uncached training peak {peak_none / _MIB:.1f} MiB exceeded cached "
        f"peak {peak_auto / _MIB:.1f} MiB by more than 4 MiB"
    )
    for (name, none_value), (auto_name, auto_value) in zip(state_none.parameters(), state_auto.parameters()):
        assert name == auto_name
        torch.testing.assert_close(none_value, auto_value, rtol=0, atol=0)


def test_apply_releases_verification_logits_before_staging(monkeypatch):
    model = _llama_model()
    owner = _Owner(model, torch.device("cpu"))
    owner.quantize_config = OstQuantConfig(
        group_size=-1,
        ost_steps=0,
        ost_womi=False,
        ost_stage_fused_checkpoint=True,
    )
    batch = {"input_ids": torch.arange(1, 9).unsqueeze(0), "use_cache": False}

    references = []
    original_extract = ost_apply._extract_logits

    def record_extract(outputs):
        logits = original_extract(outputs)
        references.append(weakref.ref(logits))
        return logits

    observed = {}

    def stage(owner_, model_, logger=None):
        observed["alive"] = [reference() is not None for reference in references]
        return True

    monkeypatch.setattr(ost_apply, "_extract_logits", record_extract)
    monkeypatch.setattr(ost_stage, "stage_fused_model", stage)
    stats = ost_apply.apply_ostquant(owner, [batch])

    assert stats["staged_fused_checkpoint"] is True
    assert len(references) == 2
    assert observed["alive"] == [False, False]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator unavailable")
def test_apply_parks_pre_fusion_logits_on_host(monkeypatch):
    """The device reference logits must not overlap fusion and the fused forward."""

    model = _llama_model(
        vocab_size=32768, hidden_size=64, intermediate_size=128, num_hidden_layers=1
    )
    model.to(device="cuda", dtype=torch.float16)
    owner = _Owner(model, torch.device("cuda"))
    owner.quantize_config = OstQuantConfig(
        group_size=-1, ost_steps=0, ost_womi=False, ost_micro_batch_size=1
    )
    tokens = torch.arange(1, 257).unsqueeze(0).cuda()
    batch = {"input_ids": tokens, "attention_mask": torch.ones_like(tokens)}

    original_extract = ost_apply._extract_logits
    original_fuse = ost_apply.fuse_state
    devices = []
    references = []
    observed = {}

    def record_extract(outputs):
        logits = original_extract(outputs)
        devices.append(logits.device.type)
        references.append(weakref.ref(logits))
        return logits

    def record_fuse(state, model_):
        observed["first_alive"] = references[0]() is not None
        return original_fuse(state, model_)

    monkeypatch.setattr(ost_apply, "_extract_logits", record_extract)
    monkeypatch.setattr(ost_apply, "fuse_state", record_fuse)
    ost_apply.apply_ostquant(owner, [batch])

    assert devices == ["cuda", "cuda"]
    assert observed["first_alive"] is False
