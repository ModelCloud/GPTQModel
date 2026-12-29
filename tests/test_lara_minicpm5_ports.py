# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key


MODEL_TYPES = ("lara_mini", "minicpm5_moe")


def _canonical_state_key(name, family):
    key = canonicalize_checkpoint_key(name)
    if family == "lara_mini":
        key = key.replace(".linear_attn.out.", ".linear_attn.out_proj.")
    key = key.replace(".mlp.experts.fused_gate_up", ".mlp.experts.gate_up_proj")
    if family == "minicpm5_moe":
        key = key.replace(".mlp.experts.down", ".mlp.experts.down_proj")
    return key


def dimensions(family):
    config = {
        "vocab_size": 64,
        "hidden_size": 32,
        "head_dim": 8,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 16,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
    }
    if family == "lara_mini":
        config.update(
            num_hidden_layers=4,
            num_experts=4,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            sliding_window=3,
            shared_expert_intermediate_size=16,
        )
    else:
        config.update(num_hidden_layers=2, n_routed_experts=4, intermediate_size=48, routed_scaling_factor=2.35)
    return config


@pytest.mark.parametrize("family", MODEL_TYPES)
@pytest.mark.parametrize("attn", ["eager", "sdpa"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_reference_checkpoint_forward_cache_generation_and_reload(tmp_path, family, attn, dtype):
    torch.manual_seed(51)
    ref_config = AutoConfig.for_model(family, **dimensions(family), attention_bias=True, attn_implementation=attn)
    oracle = AutoModelForCausalLM.from_config(ref_config, dtype=dtype).eval()
    oracle.save_pretrained(tmp_path)
    config_path = tmp_path / "config.json"
    payload = json.loads(config_path.read_text())
    payload["auto_map"] = {"AutoModelForCausalLM": "hostile.Model", "AutoConfig": "hostile.Config"}
    config_path.write_text(json.dumps(payload))
    (tmp_path / "hostile.py").write_text("raise RuntimeError('checkpoint Python executed')")
    loader = MODEL_MAP[family].loader
    local = loader.load(tmp_path, dtype=dtype, attn_implementation=attn).eval()
    assert local.__class__.__module__.startswith("gptqmodel.models.ports.")
    expected_state = {
        _canonical_state_key(name, family): param for name, param in oracle.state_dict().items()
    }
    assert local.state_dict().keys() == expected_state.keys()
    for name, param in expected_state.items():
        torch.testing.assert_close(local.state_dict()[name], param, rtol=0, atol=0)
    ids = torch.tensor([[4, 6, 5, 7, 8, 9], [0, 3, 5, 8, 7, 4]])
    mask = ids.ne(0).long()
    tolerance = 2e-5 if dtype == torch.float32 else 0.005
    with torch.inference_mode():
        for use_cache in (False, True):
            outputs = [
                model(ids, attention_mask=mask, labels=ids, use_cache=use_cache, output_router_logits=True)
                for model in (local, oracle)
            ]
            torch.testing.assert_close(outputs[0].logits, outputs[1].logits, atol=tolerance, rtol=tolerance)
            torch.testing.assert_close(outputs[0].loss, outputs[1].loss, atol=tolerance, rtol=tolerance)
            for actual, expected in zip(outputs[0].router_logits, outputs[1].router_logits, strict=True):
                torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
            if use_cache:
                new_ids = torch.tensor([[5], [9]])
                next_mask = torch.cat([mask, torch.ones_like(new_ids)], dim=1)
                next_steps = [
                    model(new_ids, attention_mask=next_mask, cache=out.cache).logits
                    for model, out in zip((local, oracle), outputs)
                ]
                torch.testing.assert_close(*next_steps, atol=tolerance, rtol=tolerance)
        kw = {"attention_mask": mask, "max_new_tokens": 2, "do_sample": False}
        assert torch.equal(local.generate(ids, **kw), oracle.generate(ids, **kw))
    local.save(tmp_path / "saved")
    restored = loader.load(tmp_path / "saved", dtype=dtype, attn_implementation=attn)
    for name, weight in restored.state_dict().items():
        torch.testing.assert_close(weight, local.state_dict()[name], atol=0, rtol=0)


@pytest.mark.parametrize("family", MODEL_TYPES)
def test_full_size_meta_state_inventory(tmp_path, family):
    config = AutoConfig.for_model(family)
    config.save_pretrained(tmp_path)
    loader = MODEL_MAP[family].loader
    with torch.device("meta"):
        reference = AutoModelForCausalLM.from_config(config)
        local = loader.build(loader.load_config(tmp_path))
    assert {name: weight.shape for name, weight in local.state_dict().items()} == {
        _canonical_state_key(name, family): weight.shape
        for name, weight in reference.state_dict().items()
    }


@pytest.mark.parametrize("family", MODEL_TYPES)
@pytest.mark.parametrize("quantizer", ["awq", "gptq"])
def test_pack_declared_linears_and_reload(tmp_path, family, quantizer):
    from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
    from gptqmodel.nn_modules.qlinear import BaseQuantLinear
    from gptqmodel.quantization.config import AWQConfig, GPTQConfig

    source = tmp_path / "source"
    config = AutoConfig.for_model(family, **dimensions(family))
    AutoModelForCausalLM.from_config(config).save_pretrained(source)
    vocab = {f"w{i}": i for i in range(config.vocab_size)}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="w3"))
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="w3", bos_token="w1", eos_token="w2", pad_token="w0"
    ).save_pretrained(source)
    config_class = AWQConfig if quantizer == "awq" else GPTQConfig
    backend = BACKEND.AWQ_TORCH if quantizer == "awq" else BACKEND.GPTQ_TORCH
    wrapper = GPTQModel.load(
        str(source),
        dtype=torch.float16,
        backend=BACKEND.TORCH,
        quant=config_class(bits=4, group_size=16, device="cpu", offload_to_disk=False, fallback=None),
    )
    ids = torch.tensor([[3, 5, 9, 7, 4, 13], [4, 6, 8, 7, 9, 11]])
    expected = {
        name
        for name, module in wrapper.model.named_modules()
        if isinstance(module, torch.nn.Linear)
        and name.startswith("model.layers.")
        and not name.endswith((".in_proj_b", ".in_proj_a"))
    }
    wrapper.quantize(
        CalibrationConfig(
            dataset=[{"input_ids": row[None], "attention_mask": torch.ones_like(row[None])} for row in ids],
            min_length=1,
            batch_size=1,
        ),
        backend=BACKEND.TORCH,
    )
    packed = {name for name, module in wrapper.model.named_modules() if isinstance(module, BaseQuantLinear)}
    assert packed == expected and any(".mlp.experts." in name for name in packed)
    with torch.inference_mode():
        result = wrapper.model(ids, use_cache=False).logits
        assert result.isfinite().all()
        wrapper.save(str(tmp_path / "packed"))
        reloaded = GPTQModel.load(
            str(tmp_path / "packed"), backend=backend, device="cpu", dtype=torch.float16
        )
        torch.testing.assert_close(reloaded.model(ids, use_cache=False).logits, result, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_lara_mini_norms_apply_gain_in_float32(dtype):
    from gptqmodel.models.ports.lara_mini import LaraMiniConfig, LaraMiniModel
    from gptqmodel_torch.llama_layers import Float32GainRMSNorm

    config = LaraMiniConfig(**dimensions("lara_mini"))
    model = LaraMiniModel(config).to(dtype).eval()

    assert isinstance(model.norm, Float32GainRMSNorm)
    attn_layer = model.layers[1]
    assert isinstance(attn_layer.input_layernorm, Float32GainRMSNorm)
    assert isinstance(attn_layer.post_attn_layernorm, Float32GainRMSNorm)
    assert isinstance(attn_layer.self_attn.q_norm, Float32GainRMSNorm)
    assert isinstance(attn_layer.self_attn.k_norm, Float32GainRMSNorm)

    torch.manual_seed(0)
    x = torch.randn(2, 4, config.hidden_size, dtype=dtype)
    with torch.inference_mode():
        model.norm.weight.copy_(torch.randn(config.hidden_size, dtype=dtype))
        actual = model.norm(x)
        x_fp32 = x.float()
        expected = (
            model.norm.weight.float()
            * (x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + model.norm.variance_epsilon))
        ).to(dtype)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
