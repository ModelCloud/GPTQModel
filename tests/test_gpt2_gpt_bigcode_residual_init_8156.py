# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for GPT-2 and GPTBigCode residual projection initialization (#8156)."""

import math

import pytest
import torch

from gptqmodel import DtypeConfig, GPTQModel, OffloadConfig, QuantizeConfig
from gptqmodel.models.ports.native.gpt2.configuration_gpt2 import GPT2Config as NativeGPT2Config
from gptqmodel.models.ports.native.gpt2.modeling_gpt2 import GPT2LMHeadModel as NativeGPT2LMHeadModel
from gptqmodel.models.ports.native.gpt_bigcode.configuration_gpt_bigcode import (
    GPTBigCodeConfig as NativeGPTBigCodeConfig,
)
from gptqmodel.models.ports.native.gpt_bigcode.modeling_gpt_bigcode import (
    GPTBigCodeForCausalLM as NativeGPTBigCodeForCausalLM,
)
from gptqmodel.models.ports.runtime import initialization as runtime_init
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel_torch.init_state import is_initialized


@pytest.mark.parametrize(
    ("config_cls", "model_cls", "extra_kwargs"),
    [
        (NativeGPT2Config, NativeGPT2LMHeadModel, {}),
        (NativeGPT2Config, NativeGPT2LMHeadModel, {"add_cross_attention": True}),
        (NativeGPTBigCodeConfig, NativeGPTBigCodeForCausalLM, {"multi_query": True}),
        (NativeGPTBigCodeConfig, NativeGPTBigCodeForCausalLM, {"multi_query": False}),
        (NativeGPTBigCodeConfig, NativeGPTBigCodeForCausalLM, {"multi_query": True, "add_cross_attention": True}),
    ],
)
def test_fresh_constructor_scales_attention_out_and_mlp_down(monkeypatch, config_cls, model_cls, extra_kwargs):
    recorded: list[tuple[int, float]] = []
    real_torch_normal_ = torch.nn.init.normal_
    real_runtime_normal_ = runtime_init.normal_

    def spy(real_normal_):
        def spy_normal_(tensor, mean=0.0, std=1.0, generator=None):
            recorded.append((tensor.data_ptr(), float(std)))
            return real_normal_(tensor, mean=mean, std=std, generator=generator)

        return spy_normal_

    monkeypatch.setattr(torch.nn.init, "normal_", spy(real_torch_normal_))
    monkeypatch.setattr(runtime_init, "normal_", spy(real_runtime_normal_))

    config = config_cls(
        n_layer=2,
        n_head=2,
        n_embd=32,
        n_positions=64,
        vocab_size=64,
        initializer_range=0.1,
        **extra_kwargs,
    )
    model = model_cls(config)

    expected_std = config.initializer_range / math.sqrt(2 * config.layers_hidden)
    last_std_by_ptr = {}
    for ptr, std in recorded:
        last_std_by_ptr[ptr] = std

    for block in model.transformer.h:
        assert last_std_by_ptr[block.self_attn.out.weight.data_ptr()] == pytest.approx(expected_std)
        assert last_std_by_ptr[block.mlp.down.weight.data_ptr()] == pytest.approx(expected_std)
        assert last_std_by_ptr[block.self_attn.fused_qkv.weight.data_ptr()] != pytest.approx(expected_std)
        assert last_std_by_ptr[block.mlp.up.weight.data_ptr()] != pytest.approx(expected_std)
        if extra_kwargs.get("add_cross_attention"):
            assert last_std_by_ptr[block.cross_attn.out.weight.data_ptr()] == pytest.approx(expected_std)


def _stock_model(variant):
    from transformers import GPT2Config, GPT2LMHeadModel, GPTBigCodeConfig, GPTBigCodeForCausalLM

    torch.manual_seed(7)
    if variant == "gpt2":
        stock_config = GPT2Config(
            n_layer=2,
            n_head=2,
            n_embd=32,
            n_inner=48,
            n_positions=64,
            vocab_size=64,
            bos_token_id=0,
            eos_token_id=2,
            pad_token_id=0,
        )
        stock_model = GPT2LMHeadModel(stock_config).eval()
    else:
        stock_config = GPTBigCodeConfig(
            n_layer=2,
            n_head=2,
            n_embd=32,
            n_inner=48,
            n_positions=64,
            vocab_size=64,
            multi_query=variant == "gpt_bigcode_mqa",
            bos_token_id=0,
            eos_token_id=2,
            pad_token_id=0,
        )
        stock_model = GPTBigCodeForCausalLM(stock_config).eval()

    # Give attention and MLP residual projections distinct values so a wrong mapping is unmistakable.
    with torch.no_grad():
        for idx, block in enumerate(stock_model.transformer.h):
            block.attn.c_proj.weight.fill_(0.11 * (idx + 1))
            block.attn.c_proj.bias.fill_(0.02 * (idx + 1))
            block.mlp.c_proj.weight.fill_(-0.07 * (idx + 1))
            block.mlp.c_proj.bias.fill_(-0.03 * (idx + 1))

    return stock_config, stock_model


@pytest.mark.parametrize("variant", ["gpt2", "gpt_bigcode_mqa", "gpt_bigcode_mha"])
def test_stock_checkpoint_load_preserves_independent_projections_and_cache_parity(tmp_path, variant):
    from tests.tiny_tokenizer import write_tiny_tokenizer

    stock_config, stock_model = _stock_model(variant)

    stock_model.save_pretrained(tmp_path)
    write_tiny_tokenizer(tmp_path, vocab_size=64)

    loaded = GPTQModel.load(
        str(tmp_path),
        quantization=QuantizeConfig(bits=4, group_size=16, offload=OffloadConfig(enabled=False), placement=PlacementConfig(device="cpu")),
        dtypes=DtypeConfig(compute=torch.float32),
    )
    vendored = loaded.model.eval()

    for stock_block, vendored_block in zip(stock_model.transformer.h, vendored.transformer.h, strict=True):
        torch.testing.assert_close(vendored_block.self_attn.out.weight, stock_block.attn.c_proj.weight, atol=0, rtol=0)
        torch.testing.assert_close(vendored_block.self_attn.out.bias, stock_block.attn.c_proj.bias, atol=0, rtol=0)
        torch.testing.assert_close(vendored_block.mlp.down.weight, stock_block.mlp.c_proj.weight, atol=0, rtol=0)
        torch.testing.assert_close(vendored_block.mlp.down.bias, stock_block.mlp.c_proj.bias, atol=0, rtol=0)

    input_ids = torch.tensor([[1, 5, 9, 13, 17, 21]], dtype=torch.long)
    prefix_ids = input_ids[:, :4]
    next_ids = input_ids[:, 4:]

    with torch.no_grad():
        stock_full = stock_model(input_ids=input_ids, use_cache=False)
        vendored_full = vendored(input_ids=input_ids, use_cache=False)
        torch.testing.assert_close(vendored_full.logits, stock_full.logits, atol=1e-5, rtol=1e-5)

        stock_prefill = stock_model(input_ids=prefix_ids, use_cache=True)
        vendored_prefill = vendored(input_ids=prefix_ids, use_cache=True)
        torch.testing.assert_close(vendored_prefill.logits, stock_prefill.logits, atol=1e-5, rtol=1e-5)

        stock_step = stock_model(
            input_ids=next_ids,
            cache=stock_prefill.cache,
            use_cache=True,
        )
        vendored_step = vendored(
            input_ids=next_ids,
            cache=vendored_prefill.cache,
            use_cache=True,
        )
        torch.testing.assert_close(vendored_step.logits, stock_step.logits, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(vendored_step.logits, vendored_full.logits[:, 4:, :], atol=1e-5, rtol=1e-5)

        for stock_layer, vendored_layer in zip(
            stock_step.cache.layers,
            vendored_step.cache.layers,
            strict=True,
        ):
            torch.testing.assert_close(vendored_layer.keys, stock_layer.keys, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(vendored_layer.values, stock_layer.values, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("variant", ["gpt2", "gpt_bigcode_mqa", "gpt_bigcode_mha"])
def test_missing_residual_projection_is_scaled_without_overwriting_loaded_peers(
    tmp_path, monkeypatch, variant
):
    from safetensors.torch import load_file, save_file

    from tests.tiny_tokenizer import write_tiny_tokenizer

    stock_config, stock_model = _stock_model(variant)
    stock_model.save_pretrained(tmp_path)
    write_tiny_tokenizer(tmp_path, vocab_size=64)

    missing_key = "transformer.h.0.attn.c_proj.weight"
    weights_path = tmp_path / "model.safetensors"
    weights = load_file(weights_path)
    removed = weights.pop(missing_key)
    save_file(weights, weights_path, metadata={"format": "pt"})

    initialized: list[tuple[int, float]] = []
    real_runtime_normal_ = runtime_init.normal_

    def spy_runtime_normal_(tensor, mean=0.0, std=1.0, generator=None):
        if not is_initialized(tensor):
            initialized.append((tensor.data_ptr(), float(std)))
        return real_runtime_normal_(tensor, mean=mean, std=std, generator=generator)

    monkeypatch.setattr(runtime_init, "normal_", spy_runtime_normal_)

    loaded = GPTQModel.load(
        str(tmp_path),
        quantization=QuantizeConfig(bits=4, group_size=16, offload=OffloadConfig(enabled=False), placement=PlacementConfig(device="cpu")),
        dtypes=DtypeConfig(compute=torch.float32),
    )
    vendored = loaded.model.eval()

    expected_std = stock_config.initializer_range / math.sqrt(2 * stock_config.n_layer)
    for idx, (stock_block, vendored_block) in enumerate(
        zip(stock_model.transformer.h, vendored.transformer.h, strict=True)
    ):
        missing_param = vendored_block.self_attn.out.weight
        if idx == 0:
            stds = [std for ptr, std in initialized if ptr == missing_param.data_ptr()]
            assert stds and stds[-1] == pytest.approx(expected_std)
            assert not torch.equal(missing_param, removed)
        else:
            torch.testing.assert_close(missing_param, stock_block.attn.c_proj.weight, atol=0, rtol=0)
        torch.testing.assert_close(vendored_block.self_attn.out.bias, stock_block.attn.c_proj.bias, atol=0, rtol=0)
        torch.testing.assert_close(vendored_block.mlp.down.weight, stock_block.mlp.c_proj.weight, atol=0, rtol=0)
        torch.testing.assert_close(vendored_block.mlp.down.bias, stock_block.mlp.c_proj.bias, atol=0, rtol=0)
