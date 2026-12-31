# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native DBRX qualification; no checkpoint Python or trained weights."""

import json

import pytest
import torch
from torch.nn import functional as F

from gptqmodel import CalibrationConfig, OffloadConfig


def tiny_payload(**overrides):
    payload = {
        "model_type": "dbrx", "d_model": 32, "n_heads": 4, "n_layers": 2, "max_seq_len": 64,
        "vocab_size": 41, "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": None,
        "attn_config": {"kv_n_heads": 2, "clip_qkv": 0.15, "rope_theta": 500000},
        "ffn_config": {"ffn_hidden_size": 48, "moe_num_experts": 3, "moe_top_k": 2},
    }
    payload.update(overrides)
    return payload


def make_model(attn_implementation=None, **overrides):
    from gptqmodel.models.ports.native.dbrx.configuration_dbrx import DbrxConfig
    from gptqmodel.models.ports.native.dbrx.modeling_dbrx import DbrxForCausalLM

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(143)
        config = DbrxConfig(**tiny_payload(**overrides), attn_implementation=attn_implementation)
        model = DbrxForCausalLM(config).eval()
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if parameter.ndim == 1:
                    parameter.copy_(torch.linspace(0.6, 1.4, parameter.numel()))
                else:
                    parameter.normal_(0, 0.16)
    return model


@pytest.mark.parametrize("approximate", ["none", "tanh"])
@torch.no_grad()
def test_dbrx_activation_options_survive_defusion(approximate):
    from gptqmodel.models.ports.native.dbrx.configuration_dbrx import DbrxConfig
    from gptqmodel.models.ports.native.dbrx.modeling_dbrx import DbrxExperts
    from gptqmodel_torch.dbrx import _Expert
    from gptqmodel_torch.defusing.modeling.runtime_defusion import patch_dbrx_experts

    activation = {"name": "gelu", "approximate": approximate}
    ffn = {"ffn_hidden_size": 1, "moe_num_experts": 1, "ffn_act_fn": activation}
    config = DbrxConfig(d_model=1, n_heads=1, ffn_config=ffn)
    experts = DbrxExperts(config.ffn_config)
    standalone = _Expert({"d_model": 1, "ffn_config": ffn}, group=None)
    for layer in (experts, standalone):
        for parameter in layer.parameters():
            parameter.fill_(1)

    x = torch.tensor([[[-2.5], [2.5]]])
    ids = torch.zeros(2, 1, dtype=torch.long)
    weights = torch.ones(2, 1)
    expected = F.gelu(x, approximate=approximate) * x
    torch.testing.assert_close(standalone(x), expected)
    torch.testing.assert_close(experts(x, ids, weights), expected)
    assert patch_dbrx_experts(experts)
    torch.testing.assert_close(experts(x, ids, weights), expected)
    assert activation == {"name": "gelu", "approximate": approximate}


def test_dbrx_activation_options_keep_runtime_limits():
    from gptqmodel_torch.activations import dbrx_activation

    spec = {"name": "leaky_relu", "negative_slope": 0.25}
    assert dbrx_activation(spec)(torch.tensor(-4.0)).item() == -1
    with pytest.raises(ValueError, match="Unsupported DBRX expert activation"):
        dbrx_activation(spec, standalone=True)
    with pytest.raises(ValueError, match="Unsupported DBRX activation options"):
        dbrx_activation({"name": "prelu", "num_parameters": 3})


@pytest.mark.parametrize("override", [None, 250000.0])
def test_dbrx_checkpoint_rotary_frequencies(tmp_path, override):
    from gptqmodel.models.ports.native.auto import NativeConfig
    from gptqmodel.models.ports.native.dbrx.modeling_dbrx import DbrxRotaryEmbedding

    payload = tiny_payload(d_model=6144, n_heads=48)
    if override is not None:
        payload["rope_parameters"] = {"rope_type": "default", "rope_theta": override}
    (tmp_path / "config.json").write_text(json.dumps(payload))
    config = NativeConfig.load(tmp_path)
    # The released DBRX attention uses a 128-wide head and a base of 500000.
    theta = 500000 if override is None else override
    expected = torch.tensor([theta ** (-i / 128) for i in range(0, 128, 2)])
    torch.testing.assert_close(DbrxRotaryEmbedding(config).inv_freq, expected, atol=0, rtol=1e-6)


@pytest.mark.parametrize("method", ["gptq", "awq"])
def test_public_quantization_and_packed_reload(tmp_path, method):
    from safetensors.torch import save_file
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig
    from gptqmodel.nn_modules.qlinear import BaseQuantLinear
    from gptqmodel.quantization.config import AWQConfig, GPTQConfig

    model = make_model(ffn_config={"ffn_hidden_size": 48, "moe_num_experts": 3, "moe_top_k": 3})

    model.config.save(tmp_path)
    # Exercise the original Databricks checkpoint vocabulary and fused GLU banks.
    released = {
        name.replace(".token_embedding.", ".wte.").replace(".self_attn.fused_qkv.", ".attn.Wqkv.")
        .replace(".self_attn.out.", ".attn.out_proj."): value
        for name, value in model.state_dict().items()
    }
    save_file(released, tmp_path / "model.safetensors", metadata={"format": "pt"})
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({str(i): i for i in range(41)}, unk_token="0")),
        pad_token="0", bos_token="1",
    ).save_pretrained(tmp_path)
    config_cls = AWQConfig if method == "awq" else GPTQConfig
    qcfg = config_cls(placement=PlacementConfig(device="cpu"), group_size=16, offload=OffloadConfig(enabled=False), fallback=None)
    wrapped = GPTQModel.load(str(tmp_path), quantization=qcfg, backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float16))
    ids = torch.tensor([[1, 3, 7, 11]])
    with torch.inference_mode():
        # Match the loader's FP16 weights while retaining FP32 rotary frequencies.
        for parameter in model.parameters():
            parameter.data = parameter.data.half()
        expected = model(ids, use_cache=False).logits
        # Defusion turns the right-hand w2 multiply into a contiguous transposed linear.
        # CPU FP16 GEMM can round the two layouts differently.
        torch.testing.assert_close(wrapped.model(ids, use_cache=False).logits, expected)
    calibration = [{"input_ids": torch.tensor([[1, 3, 7, 11, 19, 23, 29, 37]]),
                    "attention_mask": torch.ones(1, 8, dtype=torch.long)} for _ in range(2)]
    wrapped.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )
    packed = {name: module for name, module in wrapped.model.named_modules() if isinstance(module, BaseQuantLinear)}
    assert len(packed) == 22
    native = model.state_dict()
    for index in range(2) if method == "awq" else ():
        prefix = f"transformer.blocks.{index}."
        # Searched scales fold into both norm gains; the router reading norm_2
        # is compensated with the same scale.
        for name in ("norm_attn_norm.norm_1.weight", "norm_attn_norm.norm_2.weight", "mlp.router.layer.weight"):
            assert not torch.equal(wrapped.model.state_dict()[prefix + name], native[prefix + name].half()), name
    assert all(module.qweight.dtype == torch.int32 for module in packed.values())
    for layer in wrapped.model.transformer.blocks:
        assert isinstance(layer.mlp.router.layer, torch.nn.Linear)
        assert isinstance(layer.norm_attn_norm.norm_1, torch.nn.LayerNorm)
    with torch.inference_mode():
        expected = wrapped.model(**calibration[0], use_cache=False).logits
        generated = wrapped.generate(**calibration[0], max_new_tokens=3, do_sample=False)
    saved = tmp_path / "quantized"
    wrapped.save(dst=saved)
    assert list(saved.glob("*.safetensors"))
    assert not list(saved.glob("*.bin")) and not list(saved.glob("*.pt"))
    loaded = GPTQModel.load(str(saved), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16))
    assert sum(isinstance(module, BaseQuantLinear) for module in loaded.model.modules()) == 22
    with torch.inference_mode():
        torch.testing.assert_close(loaded.model(**calibration[0], use_cache=False).logits, expected, atol=2e-4, rtol=2e-3)
        assert torch.equal(loaded.generate(**calibration[0], max_new_tokens=3, do_sample=False), generated)


def test_all_masked_router_queries_have_zero_auxiliary_loss():
    model = make_model(output_router_logits=True)
    ids = torch.tensor([[1, 3, 7], [1, 5, 9]])
    with torch.inference_mode():
        result = model(ids, attention_mask=torch.zeros_like(ids), use_cache=False, output_router_logits=True)
    assert result.aux_loss.item() == 0.0


@pytest.mark.parametrize("capacity", [None, 16])
def test_native_router_auxiliary_loss_uses_only_current_queries(capacity):
    from transformers import StaticCache

    from gptqmodel.models.ports.native.dbrx.configuration_dbrx import DbrxConfig
    from gptqmodel.models.ports.native.dbrx.modeling_dbrx import DbrxForCausalLM

    config = DbrxConfig(**tiny_payload(model_type="dbrx"), output_router_logits=True)
    model = DbrxForCausalLM(config).eval()
    prefix = torch.tensor([[0, 10, 11], [12, 13, 14]])
    suffix = torch.tensor([[22, 23], [24, 0]])
    prefix_mask, suffix_mask = (tokens != 0 for tokens in (prefix, suffix))
    mask = torch.cat((prefix_mask, suffix_mask), dim=1)
    cache = None
    if capacity is not None:
        cache = StaticCache(config=config, max_cache_len=capacity)
        prefix_mask = F.pad(prefix_mask, (0, capacity - prefix.shape[1]))
        mask = F.pad(mask, (0, capacity - mask.shape[1]))
    with torch.inference_mode():
        prefill = model(prefix, attention_mask=prefix_mask, cache=cache, use_cache=True)
        result = model(suffix, attention_mask=mask, cache=prefill.cache, use_cache=True, output_router_logits=True)
    valid_rows = torch.cat([scores[suffix_mask.flatten()] for scores in result.router_logits])
    routing = valid_rows.softmax(-1)
    num_experts, top_k = config.ffn_config.moe_num_experts, config.ffn_config.moe_top_k
    selected = F.one_hot(routing.topk(top_k, dim=-1).indices, num_experts).float()
    expected = (selected.mean(0) * routing.mean(0)).sum() * num_experts
    torch.testing.assert_close(result.aux_loss, expected)


def test_dbrx_released_ffn_loads_into_mlp(tmp_path):
    model = make_model()
    state = model.state_dict()
    assert "transformer.blocks.0.mlp.router.layer.weight" in state
    released = {name.replace(".mlp.", ".ffn.", 1): tensor for name, tensor in state.items()}
    model.save(tmp_path, state_dict=released)
    loaded, info = type(model).load(tmp_path, output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    torch.testing.assert_close(loaded.state_dict(), state, rtol=0, atol=0)
