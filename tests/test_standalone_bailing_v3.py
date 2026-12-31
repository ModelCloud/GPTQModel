# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed Ling v3 profiles, safe KDA, and gated latent decoding."""

import hashlib
import json

import pytest
import torch
from torch.nn import functional as F

from gptqmodel_torch import KVCacheConfig, RadixConfig
from tests.test_standalone_llama import _worker


def _tiny(profile):
    return {
        "model_type": "bailing_hybrid", "architectures": ["BailingMoeV3ForCausalLM"],
        "bailing_v3_profile": profile, "hidden_size": 64, "intermediate_size": 96, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 4, "head_dim": 16, "qk_rope_head_dim": 8,
        "qk_nope_head_dim": 16, "v_head_dim": 16, "kv_lora_rank": 32, "vocab_size": 96, "layer_group_size": 2,
        "q_lora_rank": None if profile == "3.0" else 32, "first_k_dense_replace": 1,
        "num_experts": 4, "num_shared_experts": 1, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
        "num_nextn_predict_layers": 1,
        "n_group": 2, "topk_group": 1, "expert_swiglu_limit_list": [0, 0.02], "share_expert_swiglu_limit_list": [0, 0.04],
    }


def _quant(group_size):
    return {"quant_method": "awq", "bits": 4, "group_size": group_size, "zero_point": True}


@pytest.fixture(scope="module", params=["3.0", "3.1"])
def packed_v3(request, tmp_path_factory):
    from safetensors.torch import load_file, save_file

    from gptqmodel_torch.bailing_v3 import StandaloneBailingV3
    from gptqmodel_torch.checkpoint import _source_shapes

    cfg = _tiny(request.param)
    with torch.device("meta"):
        model = StandaloneBailingV3({**cfg, "quantization_config": _quant(32)})
    shapes, projections = _source_shapes(model)
    generator = torch.Generator().manual_seed(2126)
    weights = {}
    fp8 = request.param == "3.1"
    for name, shape in shapes.items():
        tensor = torch.randn(shape, generator=generator) * (0.18 if "embed" in name else 0.09)
        if "norm.weight" in name:
            tensor = tensor + 1
        if name.endswith(("A_log", "dt_bias", "expert_bias")):
            weights[name] = tensor
        elif fp8 and name in projections:
            weights[name] = (tensor * 64).to(torch.float8_e4m3fn)
            rows, columns = shape
            weights[name + "_scale_inv"] = torch.full(((rows + 15) // 16, columns // 16), 1 / 64)
        else:
            weights[name] = tensor.half()
    if fp8:
        cfg["quantization_config"] = {
            "quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic", "weight_block_size": [16, 16],
        }
    auxiliary = torch.ones(2, 16, dtype=torch.bfloat16).to(torch.float8_e4m3fn) if fp8 else torch.ones(2, 16).half()
    weights["model.layers.2.head.weight"] = auxiliary
    if fp8:
        weights["model.layers.2.head.weight_scale_inv"] = torch.full((1, 1), 0.5)
    cfg["auto_map"] = {"AutoModelForCausalLM": "fail.Unused"}
    root = tmp_path_factory.mktemp(f"ling-{request.param}")
    source = root / "source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(cfg))
    (source / "fail.py").write_text("raise AssertionError('checkpoint Python executed')\n")
    save_file(weights, source / "model.safetensors")
    paths = {}
    for mode in ("convert", "convert_gptq_v2"):
        paths[mode] = root / mode
        _worker(mode, source, "cpu", paths[mode])
        converted = load_file(paths[mode] / "model.safetensors")
        for key in weights.keys() - shapes.keys():
            if key.startswith("model.layers.2."):
                assert converted[key].dtype == weights[key].dtype
                assert torch.equal(converted[key].view(torch.uint8), weights[key].view(torch.uint8))
    return request.param, paths


def _reference_kda(attn, hidden):
    from gptqmodel.models.ports.kimi_k3.eager_kda import kda_forward

    def convolve(projection, conv):
        signal = projection(hidden).transpose(1, 2)
        result = F.conv1d(signal, conv.weight, groups=signal.size(1), padding=attn.kernel - 1)
        return F.silu(result[..., :hidden.size(1)].transpose(1, 2)).unflatten(-1, (attn.attn_heads, attn.head_dim))

    q = convolve(attn.q, attn.q_conv1d)
    k = convolve(attn.k, attn.k_conv1d)
    v = convolve(attn.v, attn.v_conv1d)
    forget = attn.f_proj(hidden).reshape_as(q)
    beta = attn.b_proj(hidden)
    expected, state = kda_forward(
        q, k, v, forget, beta, attn.A_log, attn.dt_bias, lower_bound=attn.lower_bound,
    )
    context = expected.float()
    inv = (context.square().mean(-1, keepdim=True) + attn.o_norm.eps).rsqrt()
    gate = attn.g_proj(hidden).reshape_as(context).float().sigmoid()
    projected = attn.out((context * inv * attn.o_norm.weight * gate).flatten(2).to(hidden.dtype))
    return projected, state


@pytest.mark.parametrize("format_", ["convert", "convert_gptq_v2"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required",
))])
@torch.inference_mode()
def test_bailing_v3_packed_state_and_interleaved_tokens(packed_v3, format_, device):
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.dispatch import _BatchCache

    profile, paths = packed_v3
    model = load_checkpoint(paths[format_], device=device)
    assert model.dtype == torch.float16
    assert model.packed_config["bailing_v3_profile"] == profile
    assert [layer.recurrent for layer in model.model.layers] == [True, False]
    ids = torch.tensor([[3, 11, 5, 9, 13]], device=device)
    h = model.model.layers[0].input_layernorm(model.embed(ids))
    attn = model.model.layers[0].self_attn
    expected, state = _reference_kda(attn, h)
    torch.testing.assert_close(attn(h, None, None, None), expected, rtol=3e-3, atol=1e-3)
    full = model(ids, use_cache=True)
    prefix = model(ids[:, :2], use_cache=True)
    cached = model(ids[:, 2:], cache=prefix.cache, use_cache=True)
    torch.testing.assert_close(cached.logits, full.logits[:, 2:], rtol=3e-3, atol=1e-3)
    torch.testing.assert_close(cached.cache.get_recurrent_state(0), state, rtol=3e-3, atol=1e-3)
    torch.testing.assert_close(cached.cache.layers[1][0], full.cache.layers[1][0], rtol=3e-3, atol=1e-3)
    layer = model.model.layers[1]
    mla = layer.self_attn
    context = torch.randn((*h.shape[:2], mla.attn_heads, mla.value_width), dtype=h.dtype, device=h.device)
    gate = mla.g_proj(h).float().sigmoid().to(context.dtype)[..., None]
    torch.testing.assert_close(mla.project_context(h, context), mla.out((context * gate).flatten(2)), rtol=0, atol=0)
    sparse = layer.mlp
    for mlp, limit in ((sparse.experts[0], 0.02), (sparse.shared_experts, 0.04)):
        assert mlp.post_activation_limit == (None if profile == "3.0" else limit)
        gate, up = F.silu(mlp.gate(h)), mlp.up(h)
        if profile == "3.1":
            assert (gate > limit).any() and (up.abs() > limit).any()
            gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
        torch.testing.assert_close(mlp(h), mlp.down(gate * up), rtol=0, atol=0)
    dispatch = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()))
    prompts = {"a": [3, 11, 5, 9, 13], "b": [3, 11, 5, 17]}
    actual = {name: [] for name in prompts}
    for step in range(14):
        if step == 0:
            dispatch.submit("a", prompts["a"], max_new_tokens=3)
        if step == 2:
            dispatch.submit("b", prompts["b"], max_new_tokens=3)
        for name, token, _ in dispatch.step():
            actual[name].append(token)
    assert all(len(tokens) == 3 for tokens in actual.values())
    for name, prompt in prompts.items():
        for token in actual[name]:
            logits = model(torch.tensor([prompt], device=device)).logits
            assert logits[0, -1].argmax().item() == token
            prompt = [*prompt, token]
    probe = [*prompts["a"][:-1], 17]
    dispatch.submit("prefix-hit", probe, max_new_tokens=2)
    dispatch.step()
    request = dispatch._active["prefix-hit"]
    assert request.position == len(probe)
    paged = _BatchCache([request], 2, len(model.model.layers))
    append = model(torch.tensor([probe], device=device), use_cache=True).cache
    for a, b in (
        (paged.get_conv_state(0), append.get_conv_state(0)),
        (paged.get_recurrent_state(0), append.get_recurrent_state(0)),
        (paged.layers[1].keys, append.layers[1][0]),
        (paged.layers[1].values, append.layers[1][1]),
    ):
        torch.testing.assert_close(a, b, atol=2e-3, rtol=4e-3)


def test_bailing_v3_custom_profile_requires_a_declared_choice():
    from gptqmodel_torch.bailing_v3 import _profile

    config = _tiny("3.1")
    assert _profile(config) == "3.1"
    del config["bailing_v3_profile"]
    with pytest.raises(ValueError, match="Ambiguous Bailing v3"):
        _profile(config)


@pytest.mark.parametrize(("profile", "shape", "count", "projections", "digest"), [
    ("3.0", (2560, 42, 32, 6, 2, 768, None, 6144), 62230, 61804,
     "5f30819f4db041c289fba0781969e12dbd45f0fa563b0f909f2dbd8304e41d2b"),
    ("3.1", (4096, 72, 64, 8, 4, 1280, 1536, 10240), 105838, 105087,
     "dc1370820a36b05703fb2b5beb7b8f74b03ac5598c4638d08ecbf2c31f13b6be"),
])
def test_bailing_v3_released_inventory(profile, shape, count, projections, digest):
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.llama import decoder_class

    fields = ("hidden_size", "num_hidden_layers", "num_attention_heads", "layer_group_size", "first_k_dense_replace",
              "moe_intermediate_size", "q_lora_rank", "intermediate_size")
    cfg = dict(zip(fields, shape, strict=True))
    cfg.update(model_type="bailing_hybrid", architectures=["BailingMoeV3ForCausalLM"], vocab_size=157184,
               quantization_config=_quant(128))
    with torch.device("meta"):
        model = decoder_class(cfg)(cfg)
    assert model.packed_config["bailing_v3_profile"] == profile
    actual, packed = _source_shapes(model)
    assert len(actual) == count and len(packed) == projections
    # Preserve the router and norm spellings of the pinned inventory.
    inventory = {
        key.replace(".mlp.router.", ".mlp.gate.").replace(".post_attn_layernorm.", ".post_attention_layernorm."): shape
        for key, shape in actual.items()
    }
    assert len(inventory) == len(actual)
    assert hashlib.sha256(json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == digest
