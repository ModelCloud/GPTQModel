# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Model-level quantization coverage for Phi-3-small sparse and dense layers."""

from __future__ import annotations

import base64
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, EagerAttn, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.models.definitions.phi3small import Phi3SmallQModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.ports.phi3small import (
    Phi3SmallConfig,
    Phi3SmallForCausalLM,
    Phi3SmallTokenizer,
)
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.quantization.config import AWQConfig, GPTQConfig
from gptqmodel.quantization.gptq import GPTQ


QUANTIZED_OWNERS = (
    "self_attn.fused_qkv",
    "self_attn.out",
    "mlp.fused_gate_up",
    "mlp.down",
)
EXCLUDED_OWNERS = ("input_layernorm", "post_attn_layernorm")
DEVICE_PARAMS = [
    "cpu",
    pytest.param(
        "cuda:0",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU"),
    ),
]


def _config(**overrides):
    values = {
        "vocab_size": 32,
        "hidden_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "ff_intermediate_size": 12,
        "gegelu_pad_to_256": False,
        "gegelu_limit": 2.0,
        "max_position_embeddings": 64,
        "blocksparse_block_size": 4,
        "blocksparse_num_local_blocks": 2,
        "blocksparse_vert_stride": 3,
        "blocksparse_homo_head_pattern": False,
        "dense_attention_every_n_layers": 2,
        "embedding_dropout_prob": 0.0,
        "attention_dropout_prob": 0.0,
        "ffn_dropout_prob": 0.0,
        "layer_norm_epsilon": 1e-5,
        "mup_use_scaling": True,
        "mup_attn_multiplier": 1.5,
        "mup_width_multiplier": 2.0,
        "mup_embedding_multiplier": 3.0,
        "dummy_token_indices": [31],
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": None,
    }
    return Phi3SmallConfig(**(values | overrides))


def _randomize(model, seed=47):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "layernorm" in name:
                if name.endswith(".weight"):
                    parameter.copy_(1.0 + torch.randn(parameter.shape, generator=generator) * 0.05)
                else:
                    parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.05)
            else:
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.1)


def _source(tmp_path):
    torch.manual_seed(47)
    config = _config()
    config._attn_implementation = "eager"
    model = Phi3SmallForCausalLM(config).eval()
    _randomize(model)
    source = tmp_path / "source"
    model.save(source)
    vocab = tmp_path / "cl100k_base.tiktoken"
    with vocab.open("wb") as stream:
        for byte in range(256):
            stream.write(base64.b64encode(bytes([byte])) + b" " + str(byte).encode() + b"\n")
    tokenizer = Phi3SmallTokenizer(
        vocab_file=str(vocab),
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
    )
    tokenizer.save(source)
    return source, model, config


def _expected_paths(num_layers=2):
    return {
        f"model.layers.{layer}.{owner}"
        for layer in range(num_layers)
        for owner in QUANTIZED_OWNERS
    }


def _assert_exclusions_are_dense(model):
    assert isinstance(model.model.token_embedding, torch.nn.Embedding)
    assert isinstance(model.model.final_layernorm, torch.nn.LayerNorm)
    assert isinstance(model.lm_head, torch.nn.Linear)
    for layer in model.model.layers:
        assert isinstance(layer.input_layernorm, torch.nn.LayerNorm)
        assert isinstance(layer.post_attn_layernorm, torch.nn.LayerNorm)


def _assert_quantized_paths(model, expected_cls):
    quantized = {
        name: type(module)
        for name, module in model.named_modules()
        if isinstance(module, BaseQuantLinear)
    }
    assert set(quantized) == _expected_paths()
    assert set(quantized.values()) == {expected_cls}
    _assert_exclusions_are_dense(model)


def _assert_saved_layout(saved, quantized_prefixes):
    for prefix in quantized_prefixes:
        assert f"{prefix}.qweight" in saved
        assert f"{prefix}.weight" not in saved
        assert f"{prefix}.bias" in saved
    assert {key for key in saved if key.endswith(".qweight")} == {
        f"{prefix}.qweight" for prefix in quantized_prefixes
    }
    assert "model.token_embedding.weight" in saved
    assert "model.final_layernorm.weight" in saved
    assert "lm_head.weight" not in saved
    for layer in range(2):
        assert f"model.layers.{layer}.input_layernorm.weight" in saved
        assert f"model.layers.{layer}.post_attn_layernorm.weight" in saved


def test_phi3small_module_plan_targets_and_exclusions():
    config = _config()
    with torch.device("meta"):
        model = Phi3SmallForCausalLM(config)
    _convert_model_with_defuser(Phi3SmallQModel, model, cleanup_original=False)
    wrapper = Phi3SmallQModel(model=model, quantized=False, quantization=None)
    plan = wrapper.module_plan()
    declared_blocks = wrapper.build_layer_modules(
        wrapper.module_tree, include_capture_only=True
    )
    assert [entry for block in declared_blocks for entry in block] == [
        "input_layernorm:!",
        "self_attn.fused_qkv",
        "self_attn.out",
        "post_attn_layernorm:!",
        "mlp.fused_gate_up",
        "mlp.down",
    ]
    quantized_blocks = wrapper.simple_layer_modules(
        config, SimpleNamespace(dynamic=None, method="gptq")
    )
    assert [entry for block in quantized_blocks for entry in block] == list(
        QUANTIZED_OWNERS
    )
    assert [layer.self_attn.is_dense for layer in model.model.layers] == [False, True]
    for layer in model.model.layers:
        for owner in QUANTIZED_OWNERS:
            spec = plan.find(owner)
            assert spec is not None
            assert spec.quantize
            assert "!" not in spec.flags and "?" not in spec.flags
        for owner in EXCLUDED_OWNERS:
            spec = plan.find(owner)
            assert spec is not None
            assert not spec.quantize
            assert "!" in spec.flags
        assert plan.find("self_attn.fused_qkv.undeclared") is None
    assert Phi3SmallQModel.pre_lm_head_norm_module == "model.final_layernorm"
    assert Phi3SmallQModel.fusable is None


@pytest.mark.parametrize("device", DEVICE_PARAMS)
def test_phi3small_gptq_capture_pack_save_reload_generate(tmp_path, device, monkeypatch):
    source, model, _ = _source(tmp_path)
    ids = torch.arange(2, 18).reshape(2, 8)
    mask = torch.ones_like(ids)
    mask[1, -2:] = 0
    with torch.inference_mode():
        baseline = model(ids, attention_mask=mask, use_cache=False).logits
        baseline_generation = model.generate(ids[:1, :4], max_new_tokens=3, do_sample=False)
    assert torch.isfinite(baseline).all()

    captured = {}
    original_add_batch = GPTQ.add_batch

    def spy_add_batch(self, inp, out, batch_index=None, row_weights=None):
        named = getattr(self, "_named_module", None)
        name = getattr(named, "full_name", None) or self.name
        captured[name] = captured.get(name, 0) + inp.numel() // inp.shape[-1]
        return original_add_batch(
            self, inp, out, batch_index=batch_index, row_weights=row_weights
        )

    monkeypatch.setattr(GPTQ, "add_batch", spy_add_batch)

    qcfg = GPTQConfig(
        placement=PlacementConfig(device=device),
        bits=4,
        group_size=16,
        desc_act=False,
        offload=OffloadConfig(enabled=False),
    )
    wrapper = GPTQModel.load(
        str(source),
        quantization=qcfg,
        backend=BACKEND.TORCH,
        dtypes=DtypeConfig(compute=torch.float16),
        attn=EagerAttn(),
    )
    wrapper.quantize(
        CalibrationConfig(
            dataset=[
                {"input_ids": row, "attention_mask": item}
                for row, item in zip(ids, mask)
            ],
            batch_size=2,
            min_length=1,
        ),
        backend=BACKEND.TORCH,
    )

    assert set(captured) == _expected_paths()
    assert set(captured.values()) == {14}
    _assert_quantized_paths(wrapper.model, TorchLinear)

    wrapper.model.to(device)
    with torch.inference_mode():
        quantized_logits = wrapper.model(ids.to(device), use_cache=False).logits
        quantized_generation = wrapper.model.generate(
            ids[:1, :4].to(device), max_new_tokens=3, do_sample=False
        )
    assert torch.isfinite(quantized_logits).all()
    assert (quantized_logits.cpu() - baseline).abs().max() < 0.5
    assert quantized_generation.shape == (1, 7)

    packed = tmp_path / "packed_gptq"
    wrapper.save(str(packed))
    saved = load_file(str(packed / "model.safetensors"))
    _assert_saved_layout(saved, _expected_paths())

    reloaded = GPTQModel.load(
        str(packed),
        backend=BACKEND.TORCH,
        placement=PlacementConfig(device=device),
        dtypes=DtypeConfig(compute=torch.float16),
        attn=EagerAttn(),
    )
    _assert_quantized_paths(reloaded.model, TorchLinear)
    with torch.inference_mode():
        reloaded_logits = reloaded.model(ids.to(device), use_cache=False).logits
        reloaded_generation = reloaded.model.generate(
            ids[:1, :4].to(device), max_new_tokens=3, do_sample=False
        )
    torch.testing.assert_close(reloaded_logits, quantized_logits, atol=1e-5, rtol=1e-5)
    assert torch.equal(reloaded_generation, quantized_generation)
    assert baseline_generation.shape == (1, 7)


@pytest.mark.parametrize("device", DEVICE_PARAMS)
def test_phi3small_awq_policy_replay_and_supported_paths(tmp_path, device):
    source, model, _ = _source(tmp_path)
    ids = torch.arange(2, 18).reshape(2, 8)
    mask = torch.ones_like(ids)
    with torch.inference_mode():
        baseline = model(ids, attention_mask=mask, use_cache=False).logits

    qcfg = AWQConfig(
        placement=PlacementConfig(device=device),
        bits=4,
        group_size=16,
        fallback=None,
        offload=OffloadConfig(enabled=False),
    )
    wrapper = GPTQModel.load(
        str(source),
        quantization=qcfg,
        backend=BACKEND.TORCH,
        dtypes=DtypeConfig(compute=torch.float16),
        attn=EagerAttn(),
    )
    assert [(fold.source, fold.targets) for fold in wrapper.awq_folds] == [
        ("input_layernorm", ("self_attn.fused_qkv",)),
        ("post_attn_layernorm", ("mlp.fused_gate_up",)),
    ]
    for layer_index, layer in enumerate(wrapper.model.model.layers):
        folds = wrapper.awq_fold_declarations(layer)
        assert [(fold.source, fold.targets, fold.boundary) for fold in folds] == [
            (
                "input_layernorm",
                ("self_attn.fused_qkv",),
                "self_attn.fused_qkv" if not layer.self_attn.is_dense else "self_attn",
            ),
            ("post_attn_layernorm", ("mlp.fused_gate_up",), "mlp"),
        ]
        assert all("out" not in fold.targets and "down" not in fold.targets for fold in folds)
        assert all(not fold.consumers for fold in folds)

    observed_masks = []

    def record_mask(_module, _args, kwargs):
        mask_value = kwargs["attention_mask"]
        if mask_value is not None and mask_value.dtype != torch.bool:
            mask_value = mask_value >= 0
        observed_masks.append(
            None if mask_value is None else mask_value.detach().clone()
        )

    dense_attention = wrapper.model.model.layers[1].self_attn
    handle = dense_attention.register_forward_pre_hook(record_mask, with_kwargs=True)
    try:
        wrapper.quantize(
            CalibrationConfig(
                dataset=[
                    {"input_ids": row, "attention_mask": item}
                    for row, item in zip(ids, mask)
                ],
                batch_size=2,
                min_length=1,
            ),
            backend=BACKEND.TORCH,
        )
    finally:
        handle.remove()

    expected_mask = torch.ones((2, 1, 8, 8), dtype=torch.bool).tril()
    packed_mask = torch.block_diag(*expected_mask[:, 0]).unsqueeze(0).unsqueeze(0)
    assert {None if item is None else item.shape for item in observed_masks} == {
        expected_mask.shape,
        packed_mask.shape,
    }
    for item in observed_masks:
        expected = expected_mask if item.shape == expected_mask.shape else packed_mask
        expected = expected.to(item.device)
        torch.testing.assert_close(item, expected, atol=0, rtol=0)

    _assert_quantized_paths(wrapper.model, AwqTorchLinear)
    wrapper.model.to(device)
    with torch.inference_mode():
        quantized_logits = wrapper.model(ids.to(device), use_cache=False).logits
        quantized_generation = wrapper.model.generate(
            ids[:1, :4].to(device), max_new_tokens=3, do_sample=False
        )
    assert torch.isfinite(quantized_logits).all()
    assert (quantized_logits.cpu() - baseline).abs().max() < 0.5

    packed = tmp_path / "packed_awq"
    wrapper.save(str(packed))
    saved = load_file(str(packed / "model.safetensors"))
    _assert_saved_layout(saved, _expected_paths())

    reloaded = GPTQModel.load(
        str(packed),
        backend=BACKEND.AWQ_TORCH,
        placement=PlacementConfig(device=device),
        dtypes=DtypeConfig(compute=torch.float16),
        attn=EagerAttn(),
    )
    _assert_quantized_paths(reloaded.model, AwqTorchLinear)
    with torch.inference_mode():
        reloaded_logits = reloaded.model(ids.to(device), use_cache=False).logits
        reloaded_generation = reloaded.model.generate(
            ids[:1, :4].to(device), max_new_tokens=3, do_sample=False
        )
    torch.testing.assert_close(reloaded_logits, quantized_logits, atol=1e-5, rtol=1e-5)
    assert torch.equal(reloaded_generation, quantized_generation)
