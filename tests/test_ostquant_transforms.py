# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Numerical checks for the OSTQuant effective weights, fusion and fake grid."""


import weakref
from dataclasses import fields

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization.config import GPTQConfig, OstQuantConfig
from gptqmodel.quantization.ost import apply as ost_apply
from gptqmodel.quantization.ost import state as ost_state
from gptqmodel.quantization.ost import train as ost_train
from gptqmodel.quantization.ost.fake_quant import fake_quantize_weight
from gptqmodel.quantization.ost.state import (
    build_ost_state,
    effective_outer_parameters,
    effective_parameters,
    fuse_state,
    layer_effective_weights,
    streamed_layer_parameters,
)
from gptqmodel.quantization.quantizer import FitLimits, Quantizer
from gptqmodel.utils.tied_weights import snapshot_tied_weights_keys, tied_weights_keys


class _Owner:
    """The subset of ``BaseQModel`` the state builder reads."""

    lm_head = "lm_head"
    pre_lm_head_norm_module = "model.norm"

    def __init__(self, model):
        self.model = model

    def extract_layers_node(self):
        return ["model.layers"]

    def get_input_embeddings_name(self):
        return "model.embed_tokens"

    def get_output_embeddings_name(self):
        return "lm_head"

    def _pre_quantize_device(self):
        return torch.device("cpu")


def _llama_model(**config_overrides):
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        vocab_size=64,
        tie_word_embeddings=False,
        attention_bias=True,
        mlp_bias=True,
        **config_overrides,
    )
    torch.manual_seed(0)
    model = LlamaForCausalLM(config).float().eval()
    for layer in model.model.layers:
        proxy = torch.nn.Module()
        proxy.weight = layer.post_attention_layernorm.weight
        layer.post_attn_layernorm = proxy
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("norm.weight") or "layernorm.weight" in name:
                parameter.normal_(0.5, 0.5)
    return model


def _qwen2_model():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    config = Qwen2Config(
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        vocab_size=64,
        tie_word_embeddings=True,
    )
    torch.manual_seed(1)
    model = Qwen2ForCausalLM(config).float().eval()
    for layer in model.model.layers:
        proxy = torch.nn.Module()
        proxy.weight = layer.post_attention_layernorm.weight
        layer.post_attn_layernorm = proxy
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("norm.weight") or "layernorm.weight" in name:
                parameter.normal_(0.5, 0.5)
    return model


def _state(model, *, seed=1, lm_head=False, mse=0.0, grid_budget=None):
    return build_ost_state(
        _Owner(model),
        device=torch.device("cpu"),
        dtype=next(model.parameters()).dtype,
        seed=seed,
        womi=True,
        bits=4,
        group_size=16,
        sym=True,
        mse=mse,
        grid_budget=grid_budget,
        lm_head=lm_head,
    )


def test_ost_state_accepts_the_original_positional_lm_head_argument():
    state = _state(_llama_model())
    required_args = [
        getattr(state, field.name)
        for field in fields(state)
        if field.name not in {"lm_head", "mse", "grid_budget"}
    ]
    restored = ost_state.OstState(*required_args, True)
    assert restored.lm_head is True
    assert restored.mse == 0.0


@pytest.mark.parametrize("factory", [_llama_model, _qwen2_model])
def test_effective_weights_reproduce_the_original_forward(factory):
    model = factory()
    if model.config.tie_word_embeddings:
        # The stage separates the tied pair before building the student graph.
        model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())
        model.config.tie_word_embeddings = False
    state = _state(model)
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6]])
    mask = torch.ones_like(tokens)
    with torch.no_grad():
        expected = model(input_ids=tokens, attention_mask=mask).logits
        parameters = effective_parameters(state, fake_quant=False, include_head=True)
        actual = torch.func.functional_call(
            model,
            parameters,
            args=(),
            kwargs={"input_ids": tokens, "attention_mask": mask},
        ).logits
    relative = (actual - expected).norm().item() / expected.norm().item()
    assert relative < 1e-5


@pytest.mark.parametrize("factory", [_llama_model, _qwen2_model])
@pytest.mark.parametrize("learned_qk", [False, True], ids=["initial_qk", "learned_qk"])
def test_fusion_is_neutral_and_rollback_restores_the_model(factory, learned_qk):
    model = factory()
    state = _state(model)
    if learned_qk:
        with torch.no_grad():
            for layer in state.layers:
                layer.q_proj.weight.mul_(20)
                layer.k_proj.weight.mul_(20)
                layer.s_qk.copy_(torch.linspace(0.5, 2.0, layer.s_qk.numel()))
    tokens = torch.tensor([[1, 2, 3, 4]])
    mask = torch.ones_like(tokens)
    tied = model.config.tie_word_embeddings
    with torch.no_grad():
        expected = model(input_ids=tokens, attention_mask=mask).logits.clone()

    rollback = fuse_state(state, model)
    with torch.no_grad():
        fused = model(input_ids=tokens, attention_mask=mask).logits
    relative = (fused - expected).norm().item() / expected.norm().item()
    assert relative < 1e-5
    assert (fused.argmax(-1) == expected.argmax(-1)).float().mean().item() == 1.0

    rollback()
    with torch.no_grad():
        restored = model(input_ids=tokens, attention_mask=mask).logits
    assert torch.equal(restored, expected)
    if tied:
        assert model.lm_head.weight is model.model.embed_tokens.weight
        assert model.config.tie_word_embeddings is True


def test_bf16_residual_is_the_storage_cast_not_the_transform():
    """The BF16 neutrality residual is the final storage cast.

    Fusing in FP32 is neutral below ``1e-5``. Casting that exact fused model
    to BF16 moves the logits by the storage epsilon, and the native BF16
    fusion lands at the same scale. A transform error would not track the
    pure cast.
    """

    tokens = torch.tensor([[1, 2, 3, 4]])
    mask = torch.ones_like(tokens)

    fp32_model = _llama_model()
    fp32_state = _state(fp32_model)
    with torch.no_grad():
        expected = fp32_model(input_ids=tokens, attention_mask=mask).logits.clone()
    fuse_state(fp32_state, fp32_model)
    with torch.no_grad():
        fused_fp32 = fp32_model(input_ids=tokens, attention_mask=mask).logits
    transform_error = (fused_fp32 - expected).norm().item() / expected.norm().item()
    assert transform_error < 1e-5

    # Round the exact fused FP32 weights once to BF16: the storage-cast floor.
    fp32_model.to(torch.bfloat16)
    with torch.no_grad():
        cast_logits = fp32_model(input_ids=tokens, attention_mask=mask).logits
    cast_error = (
        (cast_logits.double() - fused_fp32.double()).norm().item()
        / fused_fp32.norm().item()
    )
    assert cast_error > 1e-3

    # Native BF16 fusion: BF16 source weights, FP32 fusion, one BF16 cast.
    bf16_model = _llama_model().to(torch.bfloat16)
    bf16_state = _state(bf16_model)
    with torch.no_grad():
        bf16_expected = bf16_model(input_ids=tokens, attention_mask=mask).logits.clone()
    fuse_state(bf16_state, bf16_model)
    with torch.no_grad():
        bf16_fused = bf16_model(input_ids=tokens, attention_mask=mask).logits
    native_error = (
        (bf16_fused.double() - bf16_expected.double()).norm().item()
        / bf16_expected.norm().item()
    )
    assert native_error < 3.0 * cast_error


def test_neutrality_check_rolls_back_large_fp16_logits(monkeypatch):
    model = _llama_model().half()
    owner = _Owner(model)
    owner.quantize_config = OstQuantConfig(group_size=-1, ost_steps=0, ost_womi=False)
    batch = {"input_ids": torch.arange(1, 17).unsqueeze(0), "use_cache": False}
    with torch.no_grad():
        model.lm_head.weight.mul_(50_000)
        reference = model(**batch).logits
    assert torch.isfinite(reference).all()
    assert torch.isinf(reference.norm())
    before = {name: p.detach().clone() for name, p in model.named_parameters()}

    original_fuse = ost_apply.fuse_state

    def perturb_fused_head(state, model):
        rollback = original_fuse(state, model)
        with torch.no_grad():
            model.lm_head.weight.mul_(1.25)
            fused = model(**batch).logits
        assert torch.isfinite(fused).all()
        relative = (fused.double() - reference.double()).norm() / reference.double().norm()
        assert relative > 0.2
        return rollback

    monkeypatch.setattr(ost_apply, "fuse_state", perturb_fused_head)
    with pytest.raises(RuntimeError, match="changed the unquantized logits"):
        ost_apply.apply_ostquant(owner, [batch])
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
    with torch.no_grad():
        torch.testing.assert_close(model(**batch).logits, reference, rtol=0, atol=0)


def test_neutrality_tolerance_scales_for_bf16_only():
    config = OstQuantConfig()
    assert ost_apply._neutrality_tolerance(config, torch.float16) == config.ost_neutrality_tol
    assert ost_apply._neutrality_tolerance(config, torch.float32) == config.ost_neutrality_tol
    assert ost_apply._neutrality_tolerance(config, torch.bfloat16) == pytest.approx(
        8.0 * config.ost_neutrality_tol
    )


def _bf16_owner():
    model = _llama_model().to(torch.bfloat16)
    owner = _Owner(model)
    owner.quantize_config = OstQuantConfig(group_size=-1, ost_steps=0, ost_womi=False)
    return model, owner


def test_bf16_neutrality_accepts_a_cast_sized_drift(monkeypatch):
    """The bf16 budget accepts a drift that the fp16 budget rejected.

    The perturbation moves the logits by ~0.03 relative, above the configured
    1e-2 but inside the bf16 epsilon-scaled budget. This is the regression
    test for the fix: it raises on the previous code.
    """

    model, owner = _bf16_owner()
    batch = {"input_ids": torch.arange(1, 17).unsqueeze(0), "use_cache": False}
    with torch.no_grad():
        model.lm_head.weight.mul_(50_000)
        reference = model(**batch).logits
    assert torch.isfinite(reference).all()

    original_fuse = ost_apply.fuse_state

    def perturb_fused_head(state, model):
        rollback = original_fuse(state, model)
        with torch.no_grad():
            model.lm_head.weight.mul_(1.03)
        return rollback

    monkeypatch.setattr(ost_apply, "fuse_state", perturb_fused_head)
    stats = ost_apply.apply_ostquant(owner, [batch])
    assert stats["neutrality_relative_error"] > owner.quantize_config.ost_neutrality_tol, (
        "the drift must be above the configured fp16 budget to prove the bf16 "
        "scale is what accepted it"
    )
    assert stats["neutrality_relative_error"] < 8.0 * owner.quantize_config.ost_neutrality_tol, (
        "the drift must stay inside the bf16 budget"
    )


def test_neutrality_check_rolls_back_large_bf16_logits(monkeypatch):
    """A genuinely broken bf16 fusion is still rejected by the scaled budget."""

    model, owner = _bf16_owner()
    batch = {"input_ids": torch.arange(1, 17).unsqueeze(0), "use_cache": False}
    with torch.no_grad():
        model.lm_head.weight.mul_(50_000)
        reference = model(**batch).logits
    assert torch.isfinite(reference).all()
    before = {name: p.detach().clone() for name, p in model.named_parameters()}

    original_fuse = ost_apply.fuse_state

    def perturb_fused_head(state, model):
        rollback = original_fuse(state, model)
        with torch.no_grad():
            model.lm_head.weight.mul_(3.0)
            fused = model(**batch).logits
        assert torch.isfinite(fused).all()
        relative = (fused.double() - reference.double()).norm() / reference.double().norm()
        assert relative > 8.0 * owner.quantize_config.ost_neutrality_tol, (
            "the corruption must exceed the bf16 budget for the rejection to "
            "prove the check still fires"
        )
        return rollback

    monkeypatch.setattr(ost_apply, "fuse_state", perturb_fused_head)
    with pytest.raises(RuntimeError, match="changed the unquantized logits"):
        ost_apply.apply_ostquant(owner, [batch])
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
    with torch.no_grad():
        torch.testing.assert_close(model(**batch).logits, reference, rtol=0, atol=0)


@pytest.mark.parametrize("factory", [_llama_model, _qwen2_model])
def test_fusion_rolls_back_when_a_write_raises(factory, monkeypatch):
    model = factory()
    state = _state(model)
    tokens = torch.tensor([[1, 2, 3, 4]])
    mask = torch.ones_like(tokens)
    with torch.no_grad():
        expected = model(input_ids=tokens, attention_mask=mask).logits.clone()

    original = ost_state.layer_effective_weights
    calls = {"count": 0}

    def failing(layer, *args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 2:
            raise RuntimeError("injected fusion failure")
        return original(layer, *args, **kwargs)

    monkeypatch.setattr(ost_state, "layer_effective_weights", failing)
    with pytest.raises(RuntimeError, match="injected fusion failure"):
        fuse_state(state, model)
    monkeypatch.undo()

    with torch.no_grad():
        restored = model(input_ids=tokens, attention_mask=mask).logits
    assert torch.equal(restored, expected)
    if model.config.tie_word_embeddings:
        assert model.lm_head.weight is model.model.embed_tokens.weight


def test_fuse_state_refreshes_tied_weights_snapshot_and_rolls_it_back():
    model = _qwen2_model()
    snapshot_tied_weights_keys(model)
    tied_pair = {"lm_head.weight": "model.embed_tokens.weight"}
    assert tied_weights_keys(model) == tied_pair
    state = _state(model)

    rollback = fuse_state(state, model)
    assert model.config.tie_word_embeddings is False
    assert model.lm_head.weight is not model.model.embed_tokens.weight
    assert tied_weights_keys(model) == {}

    rollback()
    assert model.config.tie_word_embeddings is True
    assert model.lm_head.weight is model.model.embed_tokens.weight
    assert tied_weights_keys(model) == tied_pair


def test_ostquant_unties_head_and_refreshes_snapshot():
    model = _qwen2_model()
    snapshot_tied_weights_keys(model)
    owner = _Owner(model)
    owner.quantize_config = OstQuantConfig(group_size=-1, ost_steps=1, ost_kl_top=8)
    batch = {"input_ids": torch.arange(1, 9).unsqueeze(0)}

    ost_apply.apply_ostquant(owner, [batch])

    assert model.config.tie_word_embeddings is False
    assert model.lm_head.weight is not model.model.embed_tokens.weight
    assert tied_weights_keys(model) == {}


def test_ostquant_separates_distinct_parameters_sharing_head_storage():
    model = _qwen2_model()
    snapshot_tied_weights_keys(model)
    embedding_weight = model.model.embed_tokens.weight
    model.lm_head.weight = torch.nn.Parameter(
        embedding_weight.detach(), requires_grad=embedding_weight.requires_grad
    )
    model.config.tie_word_embeddings = False
    assert model.lm_head.weight is not embedding_weight
    assert (
        model.lm_head.weight.untyped_storage().data_ptr()
        == embedding_weight.untyped_storage().data_ptr()
    )
    owner = _Owner(model)
    owner.quantize_config = OstQuantConfig(group_size=-1, ost_steps=1, ost_kl_top=8)
    batch = {"input_ids": torch.arange(1, 9).unsqueeze(0)}

    ost_apply.apply_ostquant(owner, [batch])

    assert model.lm_head.weight is not model.model.embed_tokens.weight
    assert (
        model.lm_head.weight.untyped_storage().data_ptr()
        != model.model.embed_tokens.weight.untyped_storage().data_ptr()
    )
    assert tied_weights_keys(model) == {}


def test_failed_ostquant_preserves_teacher_state(monkeypatch):
    model = _qwen2_model().train()
    model.model.layers[0].eval()
    model.model.norm.weight.requires_grad_(False)
    owner = _Owner(model)
    owner.quantize_config = OstQuantConfig(group_size=-1, ost_steps=1, ost_kl_top=8)
    snapshot_tied_weights_keys(model)
    tied_pair = {"lm_head.weight": "model.embed_tokens.weight"}
    assert tied_weights_keys(model) == tied_pair
    tied_weight = model.model.embed_tokens.weight
    grad_flags = {name: p.requires_grad for name, p in model.named_parameters()}
    training_modes = {name: module.training for name, module in model.named_modules()}

    def fail_after_training(state, model):
        assert any((layer.s_norm_qkv != 1).any() for layer in state.layers)
        raise RuntimeError("injected post-training failure")

    monkeypatch.setattr(ost_apply, "fuse_state", fail_after_training)
    batch = {"input_ids": torch.arange(1, 9).unsqueeze(0)}
    with pytest.raises(RuntimeError, match="injected post-training failure"):
        ost_apply.apply_ostquant(owner, [batch])
    assert {name: p.requires_grad for name, p in model.named_parameters()} == grad_flags
    assert {name: module.training for name, module in model.named_modules()} == training_modes
    assert all(p.grad is None for p in model.parameters())
    assert model.model.embed_tokens.weight is model.lm_head.weight is tied_weight
    assert model.config.tie_word_embeddings is True
    assert tied_weights_keys(model) == tied_pair


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_apply_ostquant_keeps_the_fused_model_on_the_compute_device():
    model = _llama_model()
    owner = _Owner(model)
    owner.quantize_config = OstQuantConfig(group_size=-1, ost_steps=0, ost_womi=False)
    owner._pre_quantize_device = lambda: torch.device("cuda:0")
    batch = {"input_ids": torch.arange(1, 9).unsqueeze(0), "use_cache": False}

    stats = ost_apply.apply_ostquant(owner, [batch])

    assert stats["neutrality_relative_error"] < owner.quantize_config.ost_neutrality_tol
    # The GPTQ loop consumes the fused model on this device; copying it back
    # here would add a whole-model device-to-host transfer before the loop.
    assert {parameter.device for parameter in model.parameters()} == {torch.device("cuda:0")}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_failed_apply_ostquant_restores_the_original_device(monkeypatch):
    model = _llama_model()
    owner = _Owner(model)
    owner.quantize_config = OstQuantConfig(group_size=-1, ost_steps=0, ost_womi=False)
    owner._pre_quantize_device = lambda: torch.device("cuda:0")
    batch = {"input_ids": torch.arange(1, 9).unsqueeze(0), "use_cache": False}

    def fail_training(*args, **kwargs):
        raise RuntimeError("injected training failure")

    monkeypatch.setattr(ost_apply, "train_ost_transforms", fail_training)
    with pytest.raises(RuntimeError, match="injected training failure"):
        ost_apply.apply_ostquant(owner, [batch])

    # A failed stage must leave the caller's model where it started.
    assert {parameter.device for parameter in model.parameters()} == {torch.device("cpu")}


def test_fused_norms_are_the_inverse_scalings():
    model = _llama_model()
    state = _state(model)
    rollback = fuse_state(state, model)
    try:
        for layer, state_layer in zip(model.model.layers, state.layers):
            assert torch.allclose(
                layer.input_layernorm.weight,
                1.0 / state_layer.s_norm_qkv,
                atol=1e-6,
            )
            assert torch.allclose(
                layer.post_attn_layernorm.weight,
                1.0 / state_layer.s_norm_upgate,
                atol=1e-6,
            )
        assert torch.allclose(model.model.norm.weight, torch.ones_like(model.model.norm.weight))
    finally:
        rollback()


def test_effective_parameter_names_exist_in_the_model():
    model = _llama_model()
    state = _state(model)
    names = set(dict(model.named_parameters(remove_duplicate=False)))
    parameters = effective_parameters(state, fake_quant=False, include_head=True)
    missing = sorted(set(parameters) - names)
    assert missing == []


def test_effective_output_rotation_keeps_one_matrix_per_kv_head():
    model = _llama_model()
    state = _state(model)
    layer = state.layers[0]
    with torch.no_grad():
        layer.s_ov.copy_(torch.linspace(0.5, 1.5, layer.s_ov.numel()))
    chunks = layer.o_proj.weight.split(layer.head_dim, dim=1)
    rotated = []
    for head, chunk in enumerate(chunks):
        kv = head // layer.num_kv_groups
        scale = layer.s_ov.view(layer.num_kv_heads, -1)[kv]
        rotated.append((chunk * scale) @ layer.r_ov[kv])
    expected = state.r_res.T @ torch.cat(rotated, dim=1)

    # During training a per-output-row expansion of R_ov can exceed the
    # projection itself by a factor of head_dim, even with checkpointing.
    saved_sizes = []

    def record(tensor):
        saved_sizes.append(tensor.numel())
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(record, lambda tensor: tensor):
        actual = layer_effective_weights(
            layer, state.r_res, fake_quant=False, bits=4, group_size=16, sym=True
        )["o"]
    torch.testing.assert_close(actual, expected)
    upstream = torch.linspace(-1, 1, actual.numel()).reshape_as(actual)
    params = (layer.r_ov, layer.s_ov, state.r_res)
    torch.testing.assert_close(
        torch.autograd.grad(actual, params, upstream),
        torch.autograd.grad(expected, params, upstream),
    )
    assert max(saved_sizes) <= max(p.weight.numel() for p in (layer.o_proj, layer.up_proj, layer.down_proj))


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires a CUDA/ROCm device"
            ),
        ),
    ],
)
def test_fake_quant_matches_the_gptq_grid(device):
    torch.manual_seed(0)
    weight = torch.randn(8, 32, device=device)
    # GPTQ fits one grid per input group; the solver slices the weight before
    # calling `find_params`, so mirror that here instead of fitting the whole
    # row at once.
    qcfg = GPTQConfig(bits=4, group_size=16, sym=True, mse=0)
    quantizer = Quantizer(qcfg)
    quantizer.configure(perchannel=True)
    expected_groups = []
    for slice_ in weight.split(16, dim=1):
        quantizer.find_params(slice_, weight=True)
        expected_groups.append(quantizer.quantize(slice_))
    expected = torch.cat(expected_groups, dim=1)
    actual = fake_quantize_weight(weight, bits=4, group_size=16, sym=True)
    assert torch.equal(actual, expected)

    qcfg = GPTQConfig(bits=4, group_size=-1, sym=True, mse=0)
    quantizer = Quantizer(qcfg)
    quantizer.configure(perchannel=True)
    quantizer.find_params(weight, weight=True)
    expected = quantizer.quantize(weight)
    actual = fake_quantize_weight(weight, bits=4, group_size=-1, sym=True)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("group_size", [-1, 16])
@pytest.mark.parametrize("mse", [1.0, 2.4])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires a CUDA/ROCm device"
            ),
        ),
    ],
)
def test_fake_quant_matches_the_gptq_mse_grid(group_size, mse, device):
    torch.manual_seed(3)
    weight = torch.randn(8, 32, device=device)
    # Outlier columns make the shrink search select a clipped candidate, so
    # ignoring `mse` cannot pass by returning the plain grid.
    weight[:, ::8] *= 6

    qcfg = GPTQConfig(bits=4, group_size=group_size, sym=True, mse=mse)
    quantizer = Quantizer(qcfg)
    quantizer.configure(perchannel=True)
    width = weight.size(1) if group_size == -1 else group_size
    expected_groups = []
    for chunk in weight.split(width, dim=1):
        quantizer.find_params(chunk, weight=True)
        expected_groups.append(quantizer.quantize(chunk))
    expected = torch.cat(expected_groups, dim=1)

    actual = fake_quantize_weight(
        weight, bits=4, group_size=group_size, sym=True, mse=mse
    )
    assert torch.equal(actual, expected)
    plain = fake_quantize_weight(weight, bits=4, group_size=group_size, sym=True)
    assert not torch.equal(actual, plain)


def test_fake_quant_mse_fits_the_short_group_at_its_actual_width():
    # Several L1 scores for the last five columns are nearly tied in FP32.
    # Extending their reduction to eight columns changes the selected scale.
    weight = torch.tensor(
        [[1.0, -1.0, 0.5, -0.25, 0.125, -0.0625, 0.375, -0.75, 0.125, 0.6875, 0.0, -0.1875, 0.9375]]
    )
    group_size = 8
    quantizer = Quantizer(GPTQConfig(bits=4, group_size=group_size, mse=1.0))
    quantizer.configure(perchannel=True)
    expected_groups = []
    for group in weight.split(group_size, dim=1):
        quantizer.fit_weight(group, FitLimits.for_dtype(weight.dtype))
        expected_groups.append(quantizer.quantize(group))

    actual = fake_quantize_weight(weight, bits=4, group_size=group_size, mse=1.0)
    torch.testing.assert_close(actual, torch.cat(expected_groups, dim=1), rtol=0, atol=0)


def test_fake_quant_mse_workspace_can_fit_fewer_groups_than_the_projection():
    workspaces = []

    class RecordWorkspace(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if func == torch.ops.aten.empty.memory_format and len(args[0]) == 3:
                workspaces.append(result.numel() * result.element_size())
            return result

    group_size = 128
    weight = torch.randn(4, 5 * group_size, generator=torch.Generator().manual_seed(52))
    budget = 2 * weight.shape[0] * group_size * weight.element_size()
    quantizer = Quantizer(GPTQConfig(bits=4, group_size=group_size, mse=2.4))
    quantizer.configure(perchannel=True)
    expected_groups = []
    for group in weight.split(group_size, dim=1):
        quantizer.fit_weight(group, FitLimits.for_dtype(weight.dtype))
        expected_groups.append(quantizer.quantize(group))

    with RecordWorkspace():
        actual = fake_quantize_weight(weight, bits=4, group_size=group_size, mse=2.4, grid_budget=budget)
    assert workspaces
    assert max(workspaces) <= budget
    torch.testing.assert_close(actual, torch.cat(expected_groups, dim=1), rtol=0, atol=0)


def test_effective_parameters_fake_quant_use_the_configured_mse_grid():
    model = _llama_model()
    state = _state(model, mse=2.4, grid_budget=0)
    assert state.mse == pytest.approx(2.4)
    layer = state.layers[0]
    with torch.no_grad():
        plain = layer_effective_weights(
            layer,
            state.r_res,
            fake_quant=False,
            bits=state.bits,
            group_size=state.group_size,
            sym=state.sym,
        )["q"]
        parameters = effective_parameters(state, fake_quant=True, include_head=False)

    qcfg = GPTQConfig(
        bits=state.bits,
        group_size=state.group_size,
        sym=state.sym,
        mse=state.mse,
    )
    quantizer = Quantizer(qcfg)
    quantizer.configure(perchannel=True)
    expected_groups = []
    for chunk in plain.split(state.group_size, dim=1):
        quantizer.find_params(chunk, weight=True)
        expected_groups.append(quantizer.quantize(chunk))
    expected = torch.cat(expected_groups, dim=1)

    assert torch.equal(parameters[layer.q_weight_name], expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("group_size", [-1, 16])
@pytest.mark.parametrize("mse", [0.0, 2.4])
def test_fake_quant_matches_the_gptq_grid_at_dtype_boundaries(dtype, group_size, mse):
    half = torch.tensor(0.5, dtype=dtype)
    below = torch.nextafter(half, torch.zeros_like(half)).item()
    above = torch.nextafter(half, torch.ones_like(half)).item()
    maximum = torch.finfo(dtype).max
    weight = torch.tensor([
        [7.5, -7.5, below, 0.5, above, -below, -0.5, -above] + [0.0] * 8 + [1.5, -1.5, 0.0],
        [maximum, -maximum, maximum / 2] + [0.0] * 16,
        [0.0] * 19,
    ], dtype=dtype)
    qcfg = GPTQConfig(bits=4, group_size=group_size, sym=True, mse=mse)
    quantizer = Quantizer(qcfg)
    quantizer.configure(perchannel=True)
    width = weight.size(1) if group_size == -1 else group_size
    expected_groups = []
    for chunk in weight.split(width, dim=1):
        work = chunk.float()
        quantizer.fit_weight(work, FitLimits.for_dtype(dtype))
        expected_groups.append(quantizer.quantize(work).to(dtype))
    expected = torch.cat(expected_groups, dim=1)

    if mse == 0.0:
        # With a unit grid, rounding to even maps exactly 0.5 to 0 and the
        # next representable input to 1. The positive endpoint clips at 7.
        torch.testing.assert_close(
            expected[0, :8], weight.new_tensor([7, -8, 0, 0, 1, 0, 0, -1]), rtol=0, atol=0,
        )
    assert torch.isfinite(expected).all()
    actual = fake_quantize_weight(weight, bits=4, group_size=group_size, sym=True, mse=mse)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("mse", [0.0, 2.4])
def test_fake_quant_uses_a_straight_through_gradient(mse):
    torch.manual_seed(0)
    weight = torch.randn(8, 16, requires_grad=True)
    quantized = fake_quantize_weight(weight, bits=4, group_size=8, sym=True, mse=mse, grid_budget=0)
    assert not torch.equal(quantized.detach(), weight.detach())
    quantized.sum().backward()
    assert torch.equal(weight.grad, torch.ones_like(weight))


def test_womi_transforms_are_orthogonal():
    model = _llama_model()
    state = _state(model)
    for parameter in [state.r_res] + [layer.r_ov for layer in state.layers]:
        value = parameter.float()
        identity = torch.eye(value.shape[-1], dtype=value.dtype)
        product = torch.matmul(value.transpose(-1, -2), value)
        assert (product - identity).abs().max().item() < 1e-5


def test_womi_does_not_retain_widened_source_projections():
    generator = torch.Generator().manual_seed(12)
    rows = [torch.randn(16, 8, generator=generator).bfloat16() for _ in range(12)]
    device = torch.device("cpu")

    def womi(inputs):
        return ost_state._womi_matrix(
            inputs, width=8, generator=generator.manual_seed(13), device=device, dtype=torch.float32,
        )

    expected = womi([row.float() for row in rows])
    live = []
    peak = 0

    class TrackWidenedRows(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            nonlocal peak
            result = func(*args, **(kwargs or {}))
            if func == torch.ops.aten._to_copy.default and args[0].dtype == torch.bfloat16:
                live[:] = [ref for ref in live if ref() is not None]
                live.append(weakref.ref(result))
                peak = max(peak, len(live))
            return result

    with TrackWidenedRows():
        actual = womi(iter(rows))
    torch.testing.assert_close(actual, expected)
    assert peak <= 2


def test_r_ov_womi_reads_the_o_proj_input_columns(monkeypatch):
    model = _llama_model()
    recorded = []
    original = ost_state._womi_matrix

    def spy(rows, *, width, generator, device, dtype):
        rows = list(rows)
        recorded.append((width, rows[0].clone()))
        return original(rows, width=width, generator=generator, device=device, dtype=dtype)

    monkeypatch.setattr(ost_state, "_womi_matrix", spy)
    state = _state(model)
    layer = state.layers[0]
    head_dim = layer.head_dim
    expected = (
        layer.o_proj.weight.detach()
        .reshape(
            layer.hidden_size,
            layer.num_kv_heads,
            layer.num_kv_groups,
            head_dim,
        )[:, 0, :, :]
        .reshape(-1, head_dim)
        .to(torch.float32)
    )
    r_ov_calls = [rows for width, rows in recorded if width == head_dim]
    assert len(r_ov_calls) == len(state.layers) * layer.num_kv_heads
    assert torch.equal(r_ov_calls[0], expected)


def test_layer_effective_weights_shapes_and_biases():
    model = _llama_model()
    state = _state(model)
    layer = state.layers[0]
    weights = layer_effective_weights(
        layer,
        state.r_res,
        fake_quant=False,
        bits=4,
        group_size=16,
        sym=True,
    )
    assert weights["q"].shape == layer.q_proj.weight.shape
    assert weights["k"].shape == layer.k_proj.weight.shape
    assert weights["v"].shape == layer.v_proj.weight.shape
    assert weights["o"].shape == layer.o_proj.weight.shape
    assert weights["up"].shape == layer.up_proj.weight.shape
    assert weights["gate"].shape == layer.gate_proj.weight.shape
    assert weights["down"].shape == layer.down_proj.weight.shape
    assert weights["q_bias"].shape == layer.q_proj.bias.shape
    assert weights["k_bias"].shape == layer.k_proj.bias.shape
    assert weights["v_bias"].shape == layer.v_proj.bias.shape
    assert weights["o_bias"].shape == layer.o_proj.bias.shape


def test_checkpointed_effective_weights_match_direct_gradients(monkeypatch):
    model = _llama_model()
    state = _state(model)

    def direct_loss():
        parameters = effective_parameters(state, fake_quant=False, include_head=False)
        return sum(value.float().sum() for value in parameters.values() if value is not None)

    # Direct evaluation: replace the checkpoint helper with a plain call.
    monkeypatch.setattr(
        ost_state,
        "checkpoint",
        lambda function, *args, **kwargs: function(
            *args, **{key: value for key, value in kwargs.items() if key != "use_reentrant"}
        ),
    )
    direct_loss().backward()
    direct = {
        name: parameter.grad.detach().clone()
        for name, parameter in state.parameters()
        if parameter.grad is not None
    }
    for _, parameter in state.parameters():
        parameter.grad = None

    # Checkpointed evaluation recomputes the same chain during backward.
    monkeypatch.undo()
    direct_loss().backward()
    checkpointed = {
        name: parameter.grad.detach().clone()
        for name, parameter in state.parameters()
        if parameter.grad is not None
    }

    assert set(direct) == set(checkpointed)
    for name, gradient in direct.items():
        assert torch.allclose(gradient, checkpointed[name], atol=1e-6, rtol=1e-5), name


def test_rollback_snapshot_is_host_backed():
    """Fusion backups must not occupy accelerator memory."""

    parameter = torch.nn.Parameter(torch.arange(8, dtype=torch.float32))
    snapshot = ost_state._rollback_snapshot(parameter)
    assert snapshot.device.type == "cpu"
    torch.testing.assert_close(snapshot, parameter.detach())

    if torch.cuda.is_available():
        parameter = torch.nn.Parameter(torch.arange(8, dtype=torch.float32, device="cuda"))
        snapshot = ost_state._rollback_snapshot(parameter)
        assert snapshot.device.type == "cpu"
        torch.testing.assert_close(snapshot, parameter.detach().cpu())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an accelerator to prove host snapshots")
def test_fuse_state_keeps_rollback_snapshots_on_the_host(monkeypatch):
    """Every fusion backup is copied to the host, and rollback still restores."""

    model = _llama_model().to("cuda")
    state = build_ost_state(
        _Owner(model),
        device=torch.device("cuda"),
        dtype=torch.float32,
        seed=1,
        womi=True,
        bits=4,
        group_size=16,
        sym=True,
        lm_head=False,
    )
    tokens = torch.tensor([[1, 2, 3, 4]], device="cuda")
    with torch.no_grad():
        expected = model(input_ids=tokens).logits.clone()

    devices = []
    original = ost_state._rollback_snapshot

    def record(parameter):
        snapshot = original(parameter)
        devices.append(snapshot.device.type)
        return snapshot

    monkeypatch.setattr(ost_state, "_rollback_snapshot", record)
    rollback = fuse_state(state, model)
    try:
        assert devices
        assert set(devices) == {"cpu"}
    finally:
        rollback()

    with torch.no_grad():
        restored = model(input_ids=tokens).logits
    assert torch.equal(restored, expected)


@pytest.mark.parametrize("factory", [_llama_model, _qwen2_model])
def test_streamed_layer_parameters_match_the_full_override(factory):
    """Per-layer injection must reproduce the full override forward exactly."""

    model = factory()
    if model.config.tie_word_embeddings:
        model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())
        model.config.tie_word_embeddings = False
    state = _state(model)
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6]])
    mask = torch.ones_like(tokens)
    with torch.no_grad():
        full = torch.func.functional_call(
            model,
            effective_parameters(state, fake_quant=True, include_head=True),
            args=(),
            kwargs={"input_ids": tokens, "attention_mask": mask},
        ).logits
        with streamed_layer_parameters(state, fake_quant=True):
            streamed = torch.func.functional_call(
                model,
                effective_outer_parameters(state, fake_quant=True, include_head=True),
                args=(),
                kwargs={"input_ids": tokens, "attention_mask": mask},
            ).logits
    torch.testing.assert_close(streamed, full, rtol=0, atol=0)


def test_streamed_layer_parameters_match_full_gradients():
    """Checkpointed per-layer injection must keep the transform gradients."""

    model = _llama_model()
    state = _state(model)
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6]])

    def gradients(streamed):
        for _, parameter in state.parameters():
            parameter.grad = None
        if streamed:
            with torch.enable_grad(), streamed_layer_parameters(state, fake_quant=True):
                logits = torch.func.functional_call(
                    model,
                    effective_outer_parameters(state, fake_quant=True, include_head=False),
                    args=(),
                    kwargs={"input_ids": tokens},
                ).logits
        else:
            with torch.enable_grad():
                logits = torch.func.functional_call(
                    model,
                    effective_parameters(state, fake_quant=True, include_head=False),
                    args=(),
                    kwargs={"input_ids": tokens},
                ).logits
        logits.float().pow(2).sum().backward()
        return {
            name: parameter.grad.detach().clone()
            for name, parameter in state.parameters()
            if parameter.grad is not None
        }

    full = gradients(False)
    streamed = gradients(True)
    assert set(full) == set(streamed)
    for name, gradient in full.items():
        torch.testing.assert_close(streamed[name], gradient, rtol=1e-6, atol=1e-7)


def test_streamed_layer_parameters_keep_one_layer_alive(monkeypatch):
    """The streaming path must not retain every layer's effective weights."""

    model = _llama_model()
    state = _state(model)
    live = []
    peak = [0]
    original = ost_state._layer_weight_tensors

    def spy(*args, **kwargs):
        alive = sum(1 for reference in live if reference() is not None)
        peak[0] = max(peak[0], alive)
        weights = original(*args, **kwargs)
        live.extend(weakref.ref(weight) for weight in weights)
        return weights

    monkeypatch.setattr(ost_state, "_layer_weight_tensors", spy)
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6]])
    with torch.enable_grad(), streamed_layer_parameters(state, fake_quant=True):
        logits = torch.func.functional_call(
            model,
            effective_outer_parameters(state, fake_quant=True, include_head=False),
            args=(),
            kwargs={"input_ids": tokens},
        ).logits
        logits.float().pow(2).sum().backward()

    # Forward plus the checkpointed recompute visited every layer, but the
    # next layer always started after the previous layer's weights were freed.
    assert len(live) >= 7 * len(state.layers)
    assert peak[0] <= 7


def _accumulation_model(**config_overrides):
    model = _llama_model(**config_overrides)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "proj" in name and name.endswith("weight"):
                parameter.mul_(4.0)
    return model


def _accumulation_state(model):
    return build_ost_state(
        _Owner(model),
        device=next(model.parameters()).device,
        dtype=next(model.parameters()).dtype,
        seed=1,
        womi=True,
        bits=2,
        group_size=-1,
        sym=True,
        lm_head=False,
    )


def _accumulation_batches(lengths):
    batches = []
    for index, length in enumerate(lengths):
        tokens = ((torch.arange(length) + 1 + index).unsqueeze(0) % 60) + 1
        batches.append(
            {
                "input_ids": tokens,
                "attention_mask": torch.ones(1, length, dtype=torch.long),
            }
        )
    return batches


def _run_accumulation(micro_batch_size, padding_side):
    torch.manual_seed(0)
    model = _accumulation_model()
    state = _accumulation_state(model)
    initial = {name: parameter.detach().clone() for name, parameter in state.parameters()}
    stats = ost_train.train_ost_transforms(
        state,
        model,
        _accumulation_batches([1, 2, 3, 5, 8, 13, 21, 34]),
        steps=1,
        learning_rate=0.1,
        scaling_learning_rate=0.1,
        top_k=8,
        seed=7,
        device=torch.device("cpu"),
        batch_size=8,
        micro_batch_size=micro_batch_size,
        padding_side=padding_side,
        pad_token_id=0,
        teacher_cache="none",
    )
    final = {name: parameter.detach().clone() for name, parameter in state.parameters()}
    return stats, initial, final


def _run_teacher_cache(
    teacher_cache,
    *,
    steps=3,
    teacher_cache_max_mb=2048,
    lengths=(2, 3, 4, 5),
    batch_size=4,
    micro_batch_size=1,
    top_k=8,
    model=None,
    device="cpu",
    batches=None,
):
    if model is None:
        model = _accumulation_model()
    model.to(device)
    state = _accumulation_state(model)
    stats = ost_train.train_ost_transforms(
        state,
        model,
        _accumulation_batches(lengths) if batches is None else batches,
        steps=steps,
        learning_rate=0.01,
        scaling_learning_rate=0.01,
        top_k=top_k,
        seed=7,
        device=torch.device(device),
        batch_size=batch_size,
        micro_batch_size=micro_batch_size,
        padding_side="right",
        pad_token_id=0,
        teacher_cache=teacher_cache,
        teacher_cache_max_mb=teacher_cache_max_mb,
    )
    final = {name: parameter.detach().clone() for name, parameter in state.parameters()}
    return stats, final


def test_ost_teacher_cache_reuses_rows_across_steps():
    stats, _ = _run_teacher_cache("cpu", steps=3)

    # Four calibration rows are drawn three times each. The teacher runs once
    # per row instead of once per draw.
    assert stats["teacher_rows"] == 4
    assert stats["teacher_forwards"] == 4
    assert stats["teacher_cache_misses"] == 4
    assert stats["teacher_cache_hits"] == 8
    assert stats["teacher_cache"] == "cpu"


def test_ost_teacher_forwards_reuse_rows_by_default():
    torch.manual_seed(0)
    model = _accumulation_model()
    state = _accumulation_state(model)
    calls = []
    handle = model.register_forward_pre_hook(
        lambda *args, **kwargs: calls.append(1), with_kwargs=True
    )
    try:
        stats = ost_train.train_ost_transforms(
            state,
            model,
            _accumulation_batches([2, 3, 4, 5]),
            steps=3,
            learning_rate=0.01,
            scaling_learning_rate=0.01,
            top_k=8,
            seed=7,
            device=torch.device("cpu"),
            batch_size=4,
            micro_batch_size=1,
        )
    finally:
        handle.remove()

    # Four unique rows are drawn three times. The teacher runs once per row;
    # the student still runs once per draw.
    assert len(calls) == 4 + 12, "the teacher must not rerun a cached calibration row"
    assert stats["teacher_rows"] == 4


def test_ost_teacher_cache_none_runs_the_teacher_for_every_draw():
    stats, _ = _run_teacher_cache("none", steps=3)

    assert stats["teacher_rows"] == 12
    assert stats["teacher_forwards"] == 12
    assert stats["teacher_cache_hits"] == 0
    assert stats["teacher_cache_misses"] == 0


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("mode", ["cpu", "device"])
def test_ost_teacher_cache_placement(monkeypatch, device, mode):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("GPU runtime unavailable")

    original = ost_train._kl_top_cached_loss
    locations = []

    def record(student_logits, mask, teacher_row):
        locations.extend(tensor.device.type for tensor in teacher_row)
        return original(student_logits, mask, teacher_row)

    monkeypatch.setattr(ost_train, "_kl_top_cached_loss", record)
    stats, _ = _run_teacher_cache(mode, steps=2, device=device)

    assert stats["teacher_cache"] == mode
    assert stats["teacher_rows"] == 4
    assert stats["teacher_cache_hits"] == 4
    assert locations == [device if mode == "device" else "cpu"] * 16


def test_ost_teacher_cache_matches_uncached_training():
    uncached_stats, uncached = _run_teacher_cache("none")
    cached_stats, cached = _run_teacher_cache("cpu")

    assert cached_stats["teacher_rows"] < uncached_stats["teacher_rows"]
    assert cached_stats["final_loss"] == uncached_stats["final_loss"]
    for name in uncached:
        torch.testing.assert_close(cached[name], uncached[name], rtol=0, atol=0)


def test_ost_teacher_cache_matches_uncached_with_masked_chunks(monkeypatch):
    monkeypatch.setattr(ost_train, "_TEACHER_TOPK_CHUNK_ELEMENTS", 2 * 64)
    batches = _accumulation_batches((7, 9))
    batches[0]["attention_mask"][0, 1:5] = 0
    batches[1]["attention_mask"][0, 4:8] = 0

    uncached, reference = _run_teacher_cache("none", batches=batches)
    cached, params = _run_teacher_cache("cpu", batches=batches)

    assert cached["teacher_cache_hits"] == 10
    assert cached["final_loss"] == uncached["final_loss"]
    for name in reference:
        torch.testing.assert_close(params[name], reference[name], rtol=0, atol=0)


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("oversized", [False, True], ids=["fits", "oversized"])
def test_ost_teacher_cache_bounds_transfers(monkeypatch, masked, oversized):
    if not torch.cuda.is_available():
        pytest.skip("GPU runtime unavailable")

    vocab = 16
    top_k = 4
    # Both masks produce eight valid tokens at the budget and nine above it.
    tokens = (16 if masked else 8) + oversized
    chunk_size = 2
    staging_elements = chunk_size * vocab
    monkeypatch.setattr(ost_train, "_TEACHER_TOPK_CHUNK_ELEMENTS", staging_elements)

    torch.manual_seed(0)
    student_logits = torch.randn(1, tokens, vocab, dtype=torch.float32, device="cuda", requires_grad=True)
    teacher_logits = torch.randn(1, tokens, vocab, dtype=torch.float32, device="cpu")
    mask = torch.ones(1, tokens, dtype=torch.bool, device="cuda")
    if masked:
        mask[0, 1::2] = False

    host_mask = mask.cpu()
    valid = int(host_mask.sum())
    top_teacher, indices = ost_train._cacheable_teacher_topk(
        teacher_logits, host_mask, valid, top_k
    )
    indices = indices.to(dtype=torch.int32)
    assert top_teacher.device.type == "cpu"
    assert top_teacher.shape == (valid, top_k)
    assert indices.dtype == torch.int32

    host_to_device = []

    class CountHostToDevice(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            result = func(*args, **kwargs)
            if func == torch.ops.aten._to_copy.default and args:
                source = args[0]
                if (
                    isinstance(source, torch.Tensor)
                    and isinstance(result, torch.Tensor)
                    and source.device.type == "cpu"
                    and result.device.type == "cuda"
                ):
                    host_to_device.append(tuple(result.shape))
            return result

    with CountHostToDevice():
        actual = ost_train._kl_top_cached_loss(
            student_logits, mask, (top_teacher, indices)
        )

    if oversized:
        chunk_transfers = [(int(keep.sum()), top_k) for keep in host_mask[0].split(chunk_size) if keep.any()]
        assert host_to_device == [shape for shape in chunk_transfers for _ in range(2)]
    else:
        assert host_to_device == [(valid, top_k), (valid, top_k)]

    reference_student = student_logits.detach().cpu().double().requires_grad_()
    reference_teacher = teacher_logits[host_mask].double()
    reference_indices = reference_teacher.argsort(dim=-1, descending=True, stable=True)[:, :top_k]
    gathered = reference_student[host_mask].gather(-1, reference_indices)
    expected = torch.nn.functional.kl_div(
        torch.log_softmax(gathered, dim=-1),
        torch.softmax(reference_teacher.gather(-1, reference_indices), dim=-1),
        reduction="sum",
    ) / valid
    torch.testing.assert_close(actual.cpu().double(), expected, rtol=1e-5, atol=1e-6)
    actual.backward()
    expected.backward()
    torch.testing.assert_close(student_logits.grad.cpu().double(), reference_student.grad, rtol=1e-5, atol=1e-7)


def test_ost_teacher_cache_preserves_batch_dependent_teacher_logits():
    def train(mode):
        model = _accumulation_model()
        teacher_batch_sizes = []

        def batch_sensitive_logits(module, args, kwargs, output):
            size = kwargs["input_ids"].shape[0]
            if not torch.is_grad_enabled():
                teacher_batch_sizes.append(size)
            output.logits = output.logits * size

        model.register_forward_hook(batch_sensitive_logits, with_kwargs=True)
        stats, params = _run_teacher_cache(
            mode, steps=2, lengths=(2, 3, 4, 5, 6), batch_size=4, micro_batch_size=2, model=model
        )
        return stats, params, teacher_batch_sizes

    uncached, uncached_params, reference_sizes = train("none")
    cached, cached_params, teacher_sizes = train("cpu")

    assert reference_sizes == [2, 2, 2, 2]
    assert teacher_sizes == reference_sizes
    assert cached["final_loss"] == uncached["final_loss"]
    for name in uncached_params:
        torch.testing.assert_close(cached_params[name], uncached_params[name], rtol=0, atol=0)


def test_ost_teacher_cache_preserves_dynamic_rope_updates():
    def train(mode):
        model = _accumulation_model(
            max_position_embeddings=4,
            rope_parameters={"rope_type": "dynamic", "rope_theta": 100.0, "factor": 8.0},
        )
        return _run_teacher_cache(mode, model=model, lengths=(5, 8, 3, 7))

    uncached, uncached_params = train("none")
    cached, cached_params = train("auto")

    assert cached["final_loss"] == uncached["final_loss"]
    assert cached["teacher_forwards"] == uncached["teacher_forwards"]
    for name in uncached_params:
        torch.testing.assert_close(cached_params[name], uncached_params[name], rtol=0, atol=0)


def _wide_logit_model(dtype):
    model = _accumulation_model().to(dtype=dtype)

    def widen(module, args, output):
        return output.float().repeat(1, 1, 64)

    model.lm_head.register_forward_hook(widen)
    return model


def test_ost_teacher_cache_budget_accounts_for_long_rows_in_partial_sweep():
    stats, _ = _run_teacher_cache(
        "auto",
        steps=1,
        batch_size=1,
        lengths=(40, 1, 1, 1, 1),
        top_k=4096,
        teacher_cache_max_mb=1,
        model=_wide_logit_model(torch.float32),
    )

    assert stats["teacher_cache_estimated_mb"] > 1
    assert stats["teacher_cache_misses"] == 0
    assert stats["teacher_cache"] == "none"
    assert stats["teacher_cache_stored_mb"] == 0


def test_ost_teacher_cache_budget_accounts_for_wider_logits():
    options = {"lengths": (10, 24), "steps": 2, "batch_size": 2, "top_k": 4096, "teacher_cache_max_mb": 1}
    uncached, _ = _run_teacher_cache("none", model=_wide_logit_model(torch.bfloat16), **options)
    cached, _ = _run_teacher_cache("auto", model=_wide_logit_model(torch.bfloat16), **options)

    assert cached["teacher_cache_estimated_mb"] < 1
    assert cached["teacher_cache_stored_mb"] == 0
    assert cached["teacher_cache"] == "none"
    assert cached["teacher_cache_misses"] == 2
    assert cached["final_loss"] == uncached["final_loss"]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_ost_teacher_topk_ties_select_lower_class_indices(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("GPU runtime unavailable")

    teacher = torch.tensor([[3.0, 5.0, 3.0, 3.0, 2.0], [1.0, 1.0, 1.0, 1.0, 1.0]], dtype=torch.bfloat16)
    expected = torch.tensor([[1, 0], [0, 1]], dtype=torch.long)
    values, indices = ost_train._teacher_topk(teacher.to(device), 2)

    assert torch.equal(indices.cpu(), expected)
    assert torch.equal(values.cpu(), teacher.gather(-1, expected))


def test_ost_teacher_topk_preserves_float64_order():
    teacher = torch.tensor([[1.0, 1.0 + 2.0**-45, 1.0, 0.0]], dtype=torch.float64)
    expected = torch.tensor([[1, 0]], dtype=torch.long)
    values, indices = ost_train._teacher_topk(teacher, 2)

    assert torch.equal(indices, expected)
    assert torch.equal(values, teacher.gather(-1, expected))


def test_ost_teacher_cache_auto_disables_above_its_budget(monkeypatch):
    monkeypatch.setattr(
        ost_train,
        "_estimate_teacher_cache_bytes",
        lambda **kwargs: 2 * 1024 * 1024,
    )
    stats, _ = _run_teacher_cache("auto", steps=3, teacher_cache_max_mb=1)

    assert stats["teacher_cache"] == "none"
    assert stats["teacher_rows"] == 12


def test_ost_valid_token_counts_are_computed_once_per_row(monkeypatch):
    calls = []
    original = ost_train._valid_token_count

    def record(batch):
        calls.append(1)
        return original(batch)

    monkeypatch.setattr(ost_train, "_valid_token_count", record)
    stats, _ = _run_teacher_cache("none", steps=3)

    assert stats["teacher_rows"] == 12
    assert len(calls) == 4


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_ost_step_loss_is_read_once_per_optimizer_step(device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("GPU runtime unavailable")

    torch.manual_seed(0)
    model = _accumulation_model().to(device)
    state = _accumulation_state(model)
    monkeypatch.setattr(ost_train.OstOptimizer, "orthogonality_error", lambda self: 0.0)

    scalar_reads = []

    class CountScalarReads(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if (
                func == torch.ops.aten._local_scalar_dense.default
                and args[0].is_floating_point()
            ):
                scalar_reads.append(args[0].device)
            return result

    with CountScalarReads():
        ost_train.train_ost_transforms(
            state,
            model,
            _accumulation_batches([2, 3, 4, 5]),
            steps=2,
            learning_rate=0.01,
            scaling_learning_rate=0.01,
            top_k=8,
            seed=7,
            device=torch.device(device),
            batch_size=4,
            micro_batch_size=1,
            padding_side="right",
            pad_token_id=0,
            teacher_cache="none",
        )

    assert len(scalar_reads) == 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"teacher_cache": "gpu"},
        {"teacher_cache_max_mb": 0},
        {"teacher_cache_max_mb": True},
    ],
)
def test_ost_teacher_cache_rejects_invalid_options(kwargs):
    with pytest.raises(ValueError, match="teacher_cache"):
        _run_teacher_cache(kwargs.pop("teacher_cache", "none"), **kwargs)


@pytest.mark.parametrize("padding_side", ["right", "left"])
def test_gradient_accumulation_matches_one_large_batch(padding_side):
    accumulated_stats, initial, accumulated = _run_accumulation(micro_batch_size=1, padding_side=padding_side)
    reference_stats, _, reference = _run_accumulation(micro_batch_size=8, padding_side=padding_side)

    assert accumulated_stats["optimizer_batch_size"] == 8
    assert accumulated_stats["micro_batch_size"] == 1
    assert reference_stats["micro_batch_size"] == 8
    assert accumulated_stats["steps"] == reference_stats["steps"] == 1

    # The fixture must actually move the transforms; an all-zero update would
    # make the equivalence check pass without exercising the gradient.
    update = max((accumulated[name] - initial[name]).abs().max().item() for name in initial)
    assert update > 1e-4

    assert accumulated_stats["final_loss"] == pytest.approx(
        reference_stats["final_loss"], rel=1e-4, abs=1e-8
    )
    for name in reference:
        torch.testing.assert_close(
            accumulated[name],
            reference[name],
            rtol=1e-4,
            atol=1e-6,
            msg=name,
        )


def test_gradient_accumulation_regroups_rows_across_prepared_batches(monkeypatch):
    torch.manual_seed(0)
    model = _accumulation_model()
    state = _accumulation_state(model)
    lengths = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
    prepared = []
    for start in range(0, len(lengths), 4):
        chunk = lengths[start : start + 4]
        width = max(chunk)
        input_ids = torch.zeros((len(chunk), width), dtype=torch.long)
        attention_mask = torch.zeros((len(chunk), width), dtype=torch.long)
        for index, length in enumerate(chunk):
            tokens = ((torch.arange(length) + 1 + start + index) % 60) + 1
            input_ids[index, :length] = tokens
            attention_mask[index, :length] = 1
        prepared.append({"input_ids": input_ids, "attention_mask": attention_mask})

    micro_rows = []
    original = ost_train.kl_top_loss

    def record(student_logits, teacher_logits, attention_mask=None, **kwargs):
        micro_rows.append(int(student_logits.shape[0]))
        return original(student_logits, teacher_logits, attention_mask, **kwargs)

    monkeypatch.setattr(ost_train, "kl_top_loss", record)
    if hasattr(ost_train, "_kl_top_cached_loss"):
        original_cached = ost_train._kl_top_cached_loss

        def record_cached(student_logits, attention_mask, teacher_row):
            micro_rows.append(int(student_logits.shape[0]))
            return original_cached(student_logits, attention_mask, teacher_row)

        monkeypatch.setattr(ost_train, "_kl_top_cached_loss", record_cached)
    stats = ost_train.train_ost_transforms(
        state,
        model,
        prepared,
        steps=2,
        learning_rate=0.01,
        scaling_learning_rate=0.01,
        top_k=8,
        seed=7,
        device=torch.device("cpu"),
        batch_size=8,
        micro_batch_size=3,
        padding_side="right",
        pad_token_id=0,
        teacher_cache="none",
    )

    # Each optimizer step consumes 8 rows and splits them into 3, 3 and 2
    # rows, even though every prepared batch only carries 4 rows.
    assert stats["steps"] == 2
    assert micro_rows == [3, 3, 2, 3, 3, 2]


@pytest.mark.parametrize("shape", [(2, 4), (0, 4), (1, 0)])
def test_ost_row_stream_rejects_calibration_without_valid_tokens(shape):
    class OneSweep(list):
        def __getitem__(self, index):
            # Fail promptly if an input with no usable rows is cycled again.
            if index in read:
                pytest.fail("OSTQuant started a second sweep without finding a valid token")
            read.add(index)
            return super().__getitem__(index)

    read = set()
    batches = OneSweep([
        {"input_ids": torch.zeros(shape, dtype=torch.long), "attention_mask": torch.zeros(shape, dtype=torch.bool)},
        {"input_ids": torch.empty((1, 0), dtype=torch.long)},
    ])
    with pytest.raises(ValueError, match="no valid calibration tokens"):
        next(ost_train._row_iter(batches, seed=7))
    assert read == {0, 1}


def test_ost_row_stream_rejects_a_mask_with_the_wrong_width():
    batch = {"input_ids": torch.ones((2, 4), dtype=torch.long), "attention_mask": torch.ones((2, 1), dtype=torch.bool)}
    with pytest.raises(ValueError, match="attention_mask.*match.*input_ids"):
        next(ost_train._row_iter([batch], seed=7))


def test_ost_micro_batch_rejects_forward_options_missing_from_earlier_rows():
    first = {"input_ids": torch.tensor([[1, 2]])}
    second = {"input_ids": torch.tensor([[3, 4]]), "use_cache": True}
    with pytest.raises(ValueError, match="extra calibration keys must match"):
        ost_train._collate_rows([first, second], padding_side="right", pad_token_id=0)


@pytest.mark.parametrize("explicit_positions", [False, True], ids=["implicit", "explicit"])
def test_gradient_accumulation_preserves_positions_in_masked_rows(explicit_positions):
    model = _accumulation_model()
    state = _accumulation_state(model)
    batch = {
        "input_ids": torch.tensor([[0, 0, 0, 5, 7, 8], [0, 10, 11, 12, 13, 14]]),
        "attention_mask": torch.tensor([[0, 0, 0, 1, 0, 1], [0, 1, 1, 1, 1, 1]]),
    }
    if explicit_positions:
        batch["position_ids"] = torch.tensor([[0, 0, 0, 10, 11, 13], [0, 20, 21, 22, 23, 24]])
    expected_short = torch.tensor([10, 11, 13] if explicit_positions else [0, 1, 1])
    expected_long = torch.arange(20, 25) if explicit_positions else torch.arange(5)
    seen = []

    def check_rotary_positions(module, args, kwargs):
        positions = kwargs["position_ids"].expand(2, -1)
        torch.testing.assert_close(positions[0, -3:], expected_short)
        torch.testing.assert_close(positions[1], expected_long)
        seen.append(positions)

    with model.model.rotary_emb.register_forward_pre_hook(check_rotary_positions, with_kwargs=True):
        ost_train.train_ost_transforms(
            state,
            model,
            [batch],
            steps=1,
            learning_rate=0.01,
            scaling_learning_rate=0.01,
            top_k=8,
            seed=7,
            device=torch.device("cpu"),
            batch_size=2,
            micro_batch_size=2,
            padding_side="left",
        )
    assert len(seen) == 2


@pytest.mark.parametrize("steps", [0, 1])
def test_apply_ostquant_respects_micro_batch_size_during_fusion_checks(steps):
    model = _llama_model()
    owner = _Owner(model)
    owner.quantize_config = OstQuantConfig(
        group_size=-1,
        ost_steps=steps,
        ost_kl_top=8,
        ost_womi=False,
        ost_batch_size=4,
        ost_micro_batch_size=2,
    )
    input_ids = torch.arange(1, 33).reshape(4, 8)
    padded = {"input_ids": torch.zeros_like(input_ids), "attention_mask": torch.zeros_like(input_ids)}
    attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
    attention_mask[0, 5:] = False
    attention_mask[1, 6:] = False
    input_ids.masked_fill_(~attention_mask, 0)
    labels = input_ids.masked_fill(~attention_mask, -100)
    batch = {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
    seen = []

    def record_batch(module, args, kwargs):
        seen.append((kwargs["input_ids"].clone(), kwargs["labels"].clone()))

    with model.register_forward_pre_hook(record_batch, with_kwargs=True):
        stats = ost_apply.apply_ostquant(owner, [padded, batch])

    assert stats["steps"] == steps
    assert [len(ids) for ids, _ in seen] == [2] * (4 * steps + 2)
    for ids, received_labels in seen[-2:]:
        torch.testing.assert_close(ids, input_ids[:2, :6])
        torch.testing.assert_close(received_labels, labels[:2, :6])
    assert stats["neutrality_relative_error"] < owner.quantize_config.ost_neutrality_tol
