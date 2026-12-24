# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import copy
import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from gptqmodel.models.definitions.gigachat4 import GigaChat4QModel
from gptqmodel.models.ports.gigachat4 import (
    GigaChat4Config,
    GigaChat4ForCausalLM,
    GigaChat4MTPLayer,
)
from gptqmodel.models.ports.gigachat4.modeling_gigachat4 import (
    GigaChat4DSAIndexer,
    GigaChat4GatedDeltaNet,
    GigaChat4GatedNorm,
    GigaChat4TopkRouter,
)
from gptqmodel.utils.hf import build_shell_model, load_model_config


def tiny_values(**kwargs):
    values = {
        "model_type": "gigachat4",
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 48,
        "moe_intermediate_size": 16,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "q_lora_rank": 16,
        "kv_lora_rank": 16,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 8,
        "v_head_dim": 8,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "n_group": 1,
        "topk_group": 1,
        "first_k_dense_replace": 1,
        "full_attention_layers": [1, 3],
        "dense_attention_layers": [],
        "max_position_embeddings": 128,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 4,
        "linear_value_head_dim": 4,
        "linear_conv_kernel_dim": 4,
        "index_n_heads": 4,
        "index_head_dim": 8,
        "index_topk": 2,
        "rope_scaling": {
            "type": "yarn",
            "factor": 2.0,
            "original_max_position_embeddings": 64,
            "beta_fast": 32,
            "beta_slow": 1,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
        },
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "swiglu_limit": 10.0,
        "final_logit_softcapping": 30.0,
    }
    values.update(kwargs)
    return values


def tiny_model(**kwargs):
    torch.manual_seed(271)
    return GigaChat4ForCausalLM(GigaChat4Config(**tiny_values(**kwargs))).eval()


def expected_tiny_quantized_paths() -> set[str]:
    expected = set()
    for index, layer_type in enumerate(
        ("linear_attention", "full_attention", "linear_attention", "full_attention")
    ):
        prefix = f"model.layers.{index}"
        if layer_type == "linear_attention":
            expected.update(
                {
                    f"{prefix}.self_attn.in_proj_qkvz",
                    f"{prefix}.self_attn.out",
                }
            )
        else:
            expected.update(
                {
                    f"{prefix}.self_attn.q_a_proj",
                    f"{prefix}.self_attn.q_b_proj",
                    f"{prefix}.self_attn.kv_a_proj_with_mqa",
                    f"{prefix}.self_attn.kv_b_proj",
                    f"{prefix}.self_attn.out",
                }
            )
        if index == 0:
            expected.update(
                {
                    f"{prefix}.mlp.gate",
                    f"{prefix}.mlp.up",
                    f"{prefix}.mlp.down",
                }
            )
        else:
            for expert in range(4):
                expected.update(
                    {
                        f"{prefix}.mlp.experts.{expert}.gate",
                        f"{prefix}.mlp.experts.{expert}.up",
                        f"{prefix}.mlp.experts.{expert}.down",
                    }
                )
            expected.update(
                {
                    f"{prefix}.mlp.shared_experts.gate",
                    f"{prefix}.mlp.shared_experts.up",
                    f"{prefix}.mlp.shared_experts.down",
                }
            )
    return expected


def write_tokenizer(path):
    tokenizer = Tokenizer(
        WordLevel(
            {
                "<pad>": 0,
                "<s>": 1,
                "</s>": 2,
                "<unk>": 3,
                **{f"w{i}": i for i in range(4, 64)},
            },
            unk_token="<unk>",
        )
    )
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
    ).save_pretrained(path)


def linear(x, module):
    return F.linear(
        x.double(),
        module.weight.double(),
        None if module.bias is None else module.bias.double(),
    )


def rms(x, eps):
    values = x.double()
    return values * torch.rsqrt(
        values.pow(2).mean(-1, keepdim=True) + eps
    )


def norm_oracle(x, module, norm_type, eps, gating_weight):
    if norm_type in {"ZeroCenteredRMSNorm", "ZeroCenteredGatedNorm"}:
        y = rms(x, eps) * (1.0 + module.weight.double())
    else:
        y = rms(x, eps) * module.weight.double()
    if "Gated" in norm_type:
        gate = linear(F.silu(linear(y, module.gate_up_projection)), module.gate_down_projection)
        y = y * gating_weight * torch.sigmoid(gate)
    return y


def mlp_oracle(x, module, limit):
    gate = linear(x, module.gate)
    up = linear(x, module.up)
    if limit > 0:
        gate = gate.clamp(max=limit)
        up = up.clamp(-limit, limit)
    return linear(F.silu(gate) * up, module.down)


def router_oracle(x, module, config):
    shape = x.shape
    flat = x.reshape(-1, shape[-1])
    scores = torch.sigmoid(
        F.linear(flat.double(), module.weight.double())
    )
    choice = scores + module.e_score_correction_bias.double()
    grouped = choice.reshape(
        -1, config.n_group, config.n_routed_experts // config.n_group
    )
    group_scores = grouped.topk(2, dim=-1).values.sum(-1)
    selected_groups = group_scores.topk(
        config.topk_group, dim=-1, sorted=False
    ).indices
    group_mask = torch.zeros_like(group_scores).scatter_(1, selected_groups, 1.0)
    score_mask = (
        group_mask.unsqueeze(-1)
        .expand(-1, config.n_group, config.n_routed_experts // config.n_group)
        .reshape(-1, config.n_routed_experts)
    )
    choice = choice.masked_fill(score_mask == 0, -torch.inf)
    indices = choice.topk(config.experts_per_token, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    if config.norm_topk_prob:
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
    return indices, weights * config.routed_scaling_factor


def moe_oracle(x, module, config):
    shape = x.shape
    flat = x.reshape(-1, shape[-1])
    indices, weights = router_oracle(flat, module.router, config)
    out = torch.zeros_like(flat)
    for token in range(flat.shape[0]):
        for slot in range(indices.shape[1]):
            out[token] += (
                mlp_oracle(
                    flat[token],
                    module.experts[int(indices[token, slot])],
                    config.swiglu_limit,
                )
                * weights[token, slot]
            )
    out = out.reshape(shape)
    shared = mlp_oracle(x, module.shared_experts, config.swiglu_limit)
    if config.use_shared_expert_sigmoid:
        gate = linear(x, module.shared_expert_sigmoid)
        shared = shared * torch.sigmoid(gate)
    return out + shared


def yarn_inv_freq(config):
    params = config.rope_parameters
    width = config.qk_rope_head_dim
    base = params["rope_theta"]
    factor = params["factor"]
    original = params["original_max_position_embeddings"]
    beta_fast = params.get("beta_fast", 32)
    beta_slow = params.get("beta_slow", 1)

    def corr(rot):
        return width * math.log(original / (rot * 2 * math.pi)) / (
            2 * math.log(base)
        )

    low = max(math.floor(corr(beta_fast)), 0)
    high = min(math.ceil(corr(beta_slow)), width - 1)
    pos = base ** (torch.arange(0, width, 2, dtype=torch.float64) / width)
    inv = 1.0 / pos
    interp = 1.0 / (factor * pos)
    ramp = torch.clamp(
        (torch.arange(width // 2, dtype=torch.float64) - low)
        / (high - low or 0.001),
        0,
        1,
    )
    return interp * ramp + inv * (1 - ramp)


def rope_oracle(q, k, positions, config):
    inv = yarn_inv_freq(config)
    phase = positions.double().unsqueeze(-1) * inv
    emb = torch.cat((phase, phase), dim=-1)
    cos, sin = emb.cos().unsqueeze(1), emb.sin().unsqueeze(1)

    def rotate(tensor):
        if config.rope_interleave:
            tensor = (
                tensor.view(*tensor.shape[:-1], -1, 2)
                .transpose(-1, -2)
                .reshape_as(tensor)
            )
        first, second = tensor.chunk(2, dim=-1)
        return tensor * cos + torch.cat((-second, first), dim=-1) * sin

    return rotate(q), rotate(k)


def full_attention_oracle(x, module, config, positions, padding):
    batch, seq, _ = x.shape
    heads = config.attention_heads
    rope_dim = config.qk_rope_head_dim
    nope_dim = config.qk_nope_head_dim
    q_head_dim = nope_dim + rope_dim
    if config.q_lora_rank is None:
        alpha_q = (
            math.sqrt(config.hidden_size / config.hidden_size)
            if config.use_mla_scaling_factor
            else 1.0
        )
        q = linear(x, module.q) * alpha_q
    else:
        alpha_q = (
            math.sqrt(config.hidden_size / config.q_lora_rank)
            if config.use_mla_scaling_factor
            else 1.0
        )
        q_latent = norm_oracle(
            linear(x, module.q_a_proj),
            module.q_a_layernorm,
            config.norm_type,
            config.rms_norm_eps,
            config.layernorm_gating_weight,
        )
        q = linear(q_latent * alpha_q, module.q_b_proj)
    q = q.view(batch, seq, heads, q_head_dim).transpose(1, 2)
    q_pass, q_rot = q.split([nope_dim, rope_dim], dim=-1)

    alpha_kv = (
        math.sqrt(config.hidden_size / config.kv_lora_rank)
        if config.use_mla_scaling_factor
        else 1.0
    )
    compressed = linear(x, module.kv_a_proj_with_mqa)
    k_pass, k_rot = compressed.split([config.kv_lora_rank, rope_dim], dim=-1)
    k_pass = norm_oracle(
        k_pass,
        module.kv_a_layernorm,
        config.norm_type,
        config.rms_norm_eps,
        config.layernorm_gating_weight,
    )
    kv = linear(k_pass * alpha_kv, module.kv_b_proj)
    kv = kv.view(batch, seq, heads, nope_dim + config.v_head_dim).transpose(1, 2)
    k_pass, value = kv.split([nope_dim, config.v_head_dim], dim=-1)
    k_rot = k_rot.view(batch, seq, 1, rope_dim).transpose(1, 2)
    q_rot, k_rot = rope_oracle(q_rot, k_rot, positions, config)
    k_rot = k_rot.expand(-1, heads, -1, -1)
    query = torch.cat((q_pass, q_rot), dim=-1)
    key = torch.cat((k_pass, k_rot), dim=-1)

    scale = q_head_dim**-0.5
    rope_params = config.rope_parameters
    if rope_params.get("mscale_all_dim", 0):
        mscale = 1.0 + 0.1 * rope_params["mscale_all_dim"] * math.log(
            rope_params["factor"]
        )
        scale *= mscale * mscale
    scores = torch.matmul(query, key.transpose(-1, -2)) * scale
    allowed = torch.ones(seq, seq, dtype=torch.bool).tril()
    allowed = allowed[None, None, :, :] & padding[:, None, None, :].bool()
    scores = scores.masked_fill(~allowed, -torch.inf)
    probs = scores.softmax(-1)
    out = (
        torch.matmul(probs, value)
        .transpose(1, 2)
        .contiguous()
        .reshape(batch, seq, -1)
    )
    if config.gated_attention:
        out = out * torch.sigmoid(linear(x, module.gate))
    return linear(out, module.out)


def linear_attention_oracle(x, module, config, padding):
    x = x * padding[..., None].double()
    batch, seq, _ = x.shape
    qkvz = linear(x, module.in_proj_qkvz)
    ba = linear(x, module.in_proj_ba)
    k_heads = config.linear_num_key_heads
    v_heads = config.linear_num_value_heads
    ratio = v_heads // k_heads
    kd = config.linear_key_head_dim
    vd = config.linear_value_head_dim
    qkvz = qkvz.view(batch, seq, k_heads, 2 * kd + 2 * vd * ratio)
    query, key, value, z = qkvz.split([kd, kd, vd * ratio, vd * ratio], dim=-1)
    ba = ba.view(batch, seq, k_heads, 2 * ratio)
    b, a = ba.split([ratio, ratio], dim=-1)
    value = value.reshape(batch, seq, v_heads, vd)
    z = z.reshape(batch, seq, v_heads, vd)
    b = b.reshape(batch, seq, v_heads)
    a = a.reshape(batch, seq, v_heads)
    mixed = torch.cat(
        (query.flatten(-2), key.flatten(-2), value.flatten(-2)), dim=-1
    )

    kernel = config.linear_conv_kernel_dim
    conv_weight = module.conv1d.weight.double()
    convolved = torch.zeros_like(mixed)
    for lag in range(kernel):
        if lag == 0:
            convolved += mixed * conv_weight[:, 0, kernel - 1 - lag]
        else:
            convolved[:, lag:] += mixed[:, :-lag] * conv_weight[
                :, 0, kernel - 1 - lag
            ]
    convolved = F.silu(convolved)
    key_dim = kd * k_heads
    value_dim = vd * v_heads
    q, k, v = convolved.split([key_dim, key_dim, value_dim], dim=-1)
    q = q.reshape(batch, seq, k_heads, kd).repeat_interleave(ratio, dim=2)
    k = k.reshape(batch, seq, k_heads, kd).repeat_interleave(ratio, dim=2)
    v = v.reshape(batch, seq, v_heads, vd)
    beta = b.sigmoid()
    decay = -module.A_log.double().exp() * F.softplus(
        a + module.dt_bias.double()
    )
    q = q / (q.square().sum(-1, keepdim=True) + 1e-6).sqrt()
    k = k / (k.square().sum(-1, keepdim=True) + 1e-6).sqrt()
    q = q * (kd**-0.5)
    state = torch.zeros(batch, v_heads, kd, vd, dtype=torch.float64)
    outputs = []
    for t in range(seq):
        state = state * decay[:, t, :, None, None].exp()
        recalled = (state * k[:, t, :, :, None]).sum(-2)
        update = (v[:, t] - recalled) * beta[:, t, :, None]
        state = state + k[:, t, :, :, None] * update.unsqueeze(-2)
        outputs.append((state * q[:, t, :, :, None]).sum(-2))
    result = torch.stack(outputs, dim=1)
    gating = config.linear_gating_type
    if gating == "gated_rmsnorm_sigmoid_zero_centered":
        result = rms(result, config.linear_attn_o_norm_eps) * (
            1.0 + module.norm.weight.double()
        )
        result = result * torch.sigmoid(z) * config.linear_sigmoid_gate_scale
    elif gating == "gated_rmsnorm_sigmoid":
        result = rms(result, config.linear_attn_o_norm_eps) * module.norm.weight.double()
        result = result * torch.sigmoid(z) * config.linear_sigmoid_gate_scale
    elif gating == "gated_rmsnorm":
        result = rms(result, config.linear_attn_o_norm_eps) * module.norm.weight.double()
        result = result * F.silu(z)
    else:
        result = result * torch.sigmoid(z * config.linear_sigmoid_gate_scale)
    return linear(result.reshape(batch, seq, value_dim), module.out)


def full_model_oracle(model, ids, attention_mask):
    config = model.config
    batch, seq = ids.shape
    positions = torch.arange(seq).unsqueeze(0).expand(batch, -1)
    hidden = model.model.token_embedding(ids).double()
    pre = config.layernorm_type in {"pre", "pre_post"}
    post = config.layernorm_type in {"post", "pre_post"}
    for layer in model.model.layers:
        residual = hidden
        if pre:
            hidden = norm_oracle(
                hidden,
                layer.input_layernorm,
                config.norm_type,
                config.rms_norm_eps,
                config.layernorm_gating_weight,
            )
        if layer.layer_type == "linear_attention":
            hidden = linear_attention_oracle(
                hidden, layer.self_attn, config, attention_mask
            )
        else:
            hidden = full_attention_oracle(
                hidden, layer.self_attn, config, positions, attention_mask
            )
        if post:
            hidden = norm_oracle(
                hidden,
                layer.post_self_attn_layernorm,
                config.norm_type,
                config.rms_norm_eps,
                config.layernorm_gating_weight,
            )
        hidden = residual + hidden
        residual = hidden
        if pre:
            hidden = norm_oracle(
                hidden,
                layer.post_attention_layernorm,
                config.norm_type,
                config.rms_norm_eps,
                config.layernorm_gating_weight,
            )
        if isinstance(layer.mlp, type(model.model.layers[0].mlp)):
            hidden = mlp_oracle(hidden, layer.mlp, config.swiglu_limit)
        else:
            hidden = moe_oracle(hidden, layer.mlp, config)
        if post:
            hidden = norm_oracle(
                hidden,
                layer.post_feedforward_layernorm,
                config.norm_type,
                config.rms_norm_eps,
                config.layernorm_gating_weight,
            )
        hidden = residual + hidden
    hidden = norm_oracle(
        hidden,
        model.model.norm,
        config.norm_type,
        config.rms_norm_eps,
        config.layernorm_gating_weight,
    )
    logits = linear(hidden, model.lm_head)
    if config.final_logit_softcapping is not None:
        cap = config.final_logit_softcapping
        logits = torch.tanh(logits / cap) * cap
    return logits


@pytest.mark.parametrize("trust,bypass", [(False, None), (True, "1")])
def test_package_selection_ignores_checkpoint_python(
    tmp_path, monkeypatch, trust, bypass
):
    if bypass is None:
        monkeypatch.delenv("GPTQ_BYPASS_SAFETY_CHECKS", raising=False)
    else:
        monkeypatch.setenv("GPTQ_BYPASS_SAFETY_CHECKS", bypass)
    values = tiny_values(
        auto_map={
            "AutoConfig": "hostile.EvilConfig",
            "AutoModelForCausalLM": "hostile.EvilModel",
        }
    )
    (tmp_path / "config.json").write_text(json.dumps(values))
    (tmp_path / "hostile.py").write_text(
        "raise AssertionError('checkpoint Python executed')\n"
    )
    config = load_model_config(tmp_path, trust_remote_code=trust)
    shell = build_shell_model(
        GigaChat4QModel.loader,
        config=config,
        trust_remote_code=trust,
        _fast_init=True,
    )
    model = GigaChat4QModel.loader.from_config(
        config, trust_remote_code=trust
    )
    assert type(config).__module__.startswith(
        "gptqmodel.models.ports.gigachat4."
    )
    assert type(model).__module__.startswith(
        "gptqmodel.models.ports.gigachat4."
    )
    assert type(shell) is type(model)
    with torch.inference_mode():
        assert model(torch.tensor([[1, 7, 9]]), use_cache=False).logits.shape == (
            1,
            3,
            64,
        )


def test_config_normalization_and_validation():
    config = GigaChat4Config(**tiny_values())
    assert config.layer_types == [
        "linear_attention",
        "full_attention",
        "linear_attention",
        "full_attention",
    ]
    assert config.full_attention_layers == [1, 3]
    assert config.head_dim == 8
    assert config.qk_head_dim == 16
    assert config.rope_parameters["rope_type"] == "yarn"
    assert config.rope_parameters["rope_theta"] == 100000.0
    assert config.num_nextn_predict_layers == 0
    assert config.experts_per_token == 2
    assert config.is_dsa_attention_layer(1)
    with pytest.raises(ValueError, match="layernorm_type"):
        GigaChat4Config(**tiny_values(layernorm_type="middle"))
    with pytest.raises(ValueError, match="linear_gating_type"):
        GigaChat4Config(**tiny_values(linear_gating_type="unknown"))
    with pytest.raises(ValueError, match="linear_num_value_heads"):
        GigaChat4Config(**tiny_values(linear_num_value_heads=3))
    with pytest.raises(ValueError, match="n_group"):
        GigaChat4Config(**tiny_values(n_group=3))
    with pytest.raises(ValueError, match="full_attention_layers"):
        GigaChat4Config(**tiny_values(full_attention_layers=[4]))
    with pytest.raises(ValueError, match="num_key_value_heads"):
        GigaChat4Config(**tiny_values(num_key_value_heads=2))
    with pytest.raises(ValueError, match="dense_attention_layers"):
        GigaChat4Config(
            **tiny_values(dense_attention_layers=[1], attention_type="LlamaLatentAttention")
        )
    with pytest.raises(
        ValueError, match="nextn_is_sparse and nextn_is_linear must be false"
    ):
        GigaChat4Config(
            **tiny_values(num_nextn_predict_layers=1, nextn_is_sparse=True)
        )
    with pytest.raises(
        ValueError, match="index_n_heads must be positive when index_topk is set"
    ):
        GigaChat4Config(**tiny_args(**{"index_n_heads": None}))


def test_fp8_module_selection_does_not_require_source_quantization_config():
    from gptqmodel.quantization.config import FP8Config

    model = tiny_model()
    qcfg = FP8Config()
    wrapper = GigaChat4QModel(
        model=model,
        quantized=False,
        quantize_config=qcfg,
    )
    modules = wrapper.simple_layer_modules(model.config, qcfg)
    assert ["self_attn.indexer.q"] in modules
    assert wrapper.should_quantize_module(
        model,
        "model.layers.1.self_attn.indexer.q",
        model.model.layers[1].self_attn.indexer.q,
        qcfg,
    )


def tiny_args(**overrides):
    values = tiny_values()
    values.update(overrides)
    return values


@pytest.mark.parametrize(
    "field,value",
    [
        ("qk_rope_head_dim", 0),
        ("qk_rope_head_dim", 3),
        ("partial_rotary_factor", 1.5),
        ("qk_nope_head_dim", -1),
        ("v_head_dim", 0),
        ("linear_key_head_dim", 0),
        ("linear_value_head_dim", 0),
    ],
)
def test_invalid_attention_widths_fail_at_config_load(field, value):
    with pytest.raises(
        ValueError, match=field if field != "partial_rotary_factor" else "Rotary|partial_rotary_factor"
    ):
        GigaChat4Config.from_dict(tiny_values(**{field: value}))


def test_input_config_is_not_mutated_and_legacy_rope_is_converted():
    values = tiny_values()
    config = GigaChat4Config(**values)
    assert "rope_scaling" not in config.to_dict()
    assert config.rope_parameters["rope_type"] == "yarn"
    assert config.rope_parameters["partial_rotary_factor"] == 1.0
    copied = copy.deepcopy(values)
    GigaChat4Config(**copied)
    assert copied == values
    exported = config.to_dict()
    exported["rope_scaling"] = {**values["rope_scaling"], "factor": 8.0}
    assert (
        GigaChat4Config.from_dict(exported).rope_parameters
        == config.rope_parameters
    )


def test_gated_norm_precision_rounds_before_projection():
    torch.manual_seed(1234)
    dtype = torch.bfloat16
    norm = GigaChat4GatedNorm(64, eps=1e-6, layernorm_gating_weight=2.0).to(dtype)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(64, dtype=dtype))
        norm.gate_up_projection.weight.copy_(
            torch.randn(16, 64, dtype=dtype) * 0.2
        )
        norm.gate_down_projection.weight.copy_(
            torch.randn(64, 16, dtype=dtype) * 0.2
        )
    x = torch.randn(4, 64, dtype=dtype)
    expected_normalized = (
        x.float()
        * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
        * norm.weight.float()
    ).to(dtype)
    gate = F.linear(expected_normalized, norm.gate_up_projection.weight)
    gate = F.silu(gate.float()).to(dtype)
    gate = F.linear(gate, norm.gate_down_projection.weight)
    gate = torch.sigmoid(gate.float()).to(dtype)
    expected = expected_normalized * 2.0 * gate
    assert torch.equal(norm(x), expected)


@pytest.mark.parametrize(
    "lengths",
    [(1,), (3,), (4,), (5,), (63, 2), (64, 1), (65,)],
)
def test_gated_delta_cache_matches_full_for_boundary_lengths(lengths):
    config = GigaChat4Config(**tiny_args())
    torch.manual_seed(17)
    module = GigaChat4GatedDeltaNet(config, 0).eval()
    total = sum(lengths)
    x = torch.randn(2, total, config.hidden_size)
    with torch.inference_mode():
        full = module(x)
        from gptqmodel.models.ports.gigachat4.modeling_gigachat4 import (
            GigaChat4DynamicCache,
        )
        cache = GigaChat4DynamicCache(config)
        offset = 0
        chunks = []
        for length in lengths:
            chunks.append(
                module(x[:, offset : offset + length], cache=cache)
            )
            offset += length
        torch.testing.assert_close(
            torch.cat(chunks, dim=1),
            full,
            atol=2e-4,
            rtol=2e-4,
        )


@pytest.mark.parametrize("length", [1, 3, 4, 5, 63, 64, 65])
def test_gated_delta_single_length_matches_chunked(length):
    config = GigaChat4Config(**tiny_args())
    torch.manual_seed(19)
    module = GigaChat4GatedDeltaNet(config, 0).eval()
    x = torch.randn(1, length, config.hidden_size)
    with torch.inference_mode():
        expected = module(x)
        from gptqmodel.models.ports.gigachat4.modeling_gigachat4 import (
            GigaChat4DynamicCache,
        )
        cache = GigaChat4DynamicCache(config)
        outputs = []
        step = max(1, length // 3)
        for start in range(0, length, step):
            outputs.append(module(x[:, start : start + step], cache=cache))
        actual = torch.cat(outputs, dim=1)
    torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize("softcap", [None, 0.5, 30.0])
def test_independent_float64_full_decoder(softcap):
    model = tiny_model(index_topk=None, final_logit_softcapping=softcap).double()
    generator = torch.Generator().manual_seed(114)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "norm" not in name and "A_log" not in name and "dt_bias" not in name:
                parameter.copy_(
                    torch.randn(parameter.shape, generator=generator).double()
                    * 0.21
                )
    ids = torch.tensor([[1, 5, 7, 8, 9], [1, 6, 4, 3, 10]])
    padding = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]])
    expected = full_model_oracle(model, ids, padding)
    actual = model(ids, attention_mask=padding, use_cache=False).logits.double()
    torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize(
    "overrides",
    [
        {"norm_type": "ZeroCenteredGatedNorm", "layernorm_type": "pre_post"},
        {
            "norm_type": "LlamaRMSNorm",
            "layernorm_type": "post",
            "q_lora_rank": None,
        },
        {
            "norm_type": "GatedNorm",
            "layernorm_type": "pre",
            "linear_gating_type": "gated_rmsnorm",
            "use_shared_expert_sigmoid": True,
        },
        {
            "norm_type": "ZeroCenteredRMSNorm",
            "linear_gating_type": "sigmoid_gate",
            "gated_attention": False,
            "use_mla_scaling_factor": False,
        },
    ],
)
def test_independent_float64_structural_variants(overrides):
    model = tiny_model(index_topk=None, **overrides).double()
    generator = torch.Generator().manual_seed(113)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "norm" not in name and "A_log" not in name and "dt_bias" not in name:
                parameter.copy_(
                    torch.randn(parameter.shape, generator=generator).double()
                    * 0.19
                )
    ids = torch.tensor([[1, 5, 7, 8, 9], [1, 6, 4, 3, 10]])
    padding = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]])
    expected = full_model_oracle(model, ids, padding)
    actual = model(ids, attention_mask=padding, use_cache=False).logits.double()
    torch.testing.assert_close(actual, expected, atol=3e-4, rtol=3e-4)


def test_swiglu_clamp_limits_gate_and_up():
    from gptqmodel.models.ports.gigachat4.modeling_gigachat4 import GigaChat4MLP

    config = GigaChat4Config(**tiny_args(swiglu_limit=0.5))
    torch.manual_seed(21)
    mlp = GigaChat4MLP(config).double()
    with torch.no_grad():
        for parameter in mlp.parameters():
            parameter.copy_(torch.randn_like(parameter) * 3.0)
    x = torch.randn(3, 2, config.hidden_size, dtype=torch.float64) * 5.0
    actual = mlp(x)
    expected = mlp_oracle(x, mlp, 0.5)
    torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
    gate = linear(x, mlp.gate)
    up = linear(x, mlp.up)
    assert gate.max() > 0.5 and up.abs().max() > 0.5


@torch.inference_mode()
def test_dsa_partial_rotary_preserves_unrotated_channels_and_cached_logits():
    model = tiny_model(partial_rotary_factor=0.5, index_head_dim=12)
    ids = torch.tensor([[1, 7, 9, 5]])
    hidden = model.model.token_embedding(ids)
    tables = model.model.rotary_emb(hidden, torch.arange(ids.shape[1]).unsqueeze(0))
    cos, sin = tables
    assert cos.shape[-1] == 4
    indexer = model.model.layers[1].self_attn.indexer
    latent = torch.randn(1, ids.shape[1], model.config.q_lora_rank)
    q, k, _ = indexer(hidden, latent, tables)
    for actual, raw in (
        (q, indexer.q(latent).view_as(q)),
        (k.unsqueeze(2), indexer.k_norm(indexer.k(hidden)).unsqueeze(2)),
    ):
        left, right = raw[..., :2], raw[..., 2:4]
        rotated = torch.cat((-right, left), dim=-1)
        expected = raw[..., :4] * cos.unsqueeze(2) + rotated * sin.unsqueeze(2)
        torch.testing.assert_close(actual[..., :4], expected)
        assert torch.equal(actual[..., 4:], raw[..., 4:])

    expected = model(ids, use_cache=False).logits
    cache = model(ids[:, :3], use_cache=True).cache
    decoded = model(ids[:, 3:], cache=cache, use_cache=True).logits
    torch.testing.assert_close(decoded, expected[:, 3:], atol=1e-4, rtol=1e-4)


def test_dsa_indexer_scores_and_deterministic_mask():
    config = GigaChat4Config(
        **tiny_args(index_topk=2, index_n_heads=2, index_head_dim=8)
    )
    torch.manual_seed(9)
    indexer = GigaChat4DSAIndexer(config).eval()
    q = torch.randn(1, 2, 2, 8)
    k = torch.randn(1, 5, 8)
    weights = torch.randn(1, 2, 2)
    eligible = torch.tensor([[[True, True, True, False, False], [True, True, True, True, True]]])
    scores = indexer.compute_scores(q, k, weights, eligible)
    mask = indexer.build_index_mask(scores, q.dtype)
    assert mask.shape == (1, 1, 2, 5)
    for query in range(2):
        eligible_scores = scores[0, query].clone()
        eligible_scores[~eligible[0, query]] = -torch.inf
        top = torch.topk(eligible_scores, 2).indices
        allowed = (mask[0, 0, query] == 0)
        assert torch.equal(allowed, torch.zeros(5, dtype=torch.bool).scatter_(0, top, True))


@torch.inference_mode()
def test_grouped_router_excludes_unselected_experts_with_negative_corrected_scores():
    config = GigaChat4Config(**tiny_values(n_group=2, topk_group=1))
    router = GigaChat4TopkRouter(config)
    router.weight.zero_()
    router.e_score_correction_bias.copy_(torch.tensor([-2.0, -2.0, -0.6, -0.7]))
    indices, weights = router(torch.ones(1, config.hidden_size))
    assert indices.tolist() == [[2, 3]]
    torch.testing.assert_close(weights, torch.full_like(weights, config.routed_scaling_factor / 2))


def test_router_and_indexer_ties_choose_lower_indices():
    config = GigaChat4Config(**tiny_args())
    router = GigaChat4TopkRouter(config)
    with torch.no_grad():
        router.weight.zero_()
        router.e_score_correction_bias.zero_()
    indices, weights = router(torch.ones(2, config.hidden_size))
    assert torch.equal(indices, torch.tensor([[0, 1], [0, 1]]))
    assert torch.equal(weights, torch.full_like(weights, 1.25))

    indexer = GigaChat4DSAIndexer(
        GigaChat4Config(
            **tiny_args(index_topk=2, index_n_heads=2, index_head_dim=8)
        )
    )
    scores = torch.zeros(1, 1, 5)
    mask = indexer.build_index_mask(scores, torch.float32)
    assert mask[0, 0, 0, :2].eq(0).all()
    assert (mask[0, 0, 0, 2:] < 0).all()


def test_cache_continuation_chunked_generation_and_causality():
    model = tiny_model(first_k_dense_replace=1)
    ids = torch.tensor(
        [[1, 5, 7, 8, 9, 10], [1, 6, 4, 3, 10, 11]]
    )
    with torch.inference_mode():
        expected = model(ids, use_cache=False).logits
        part = model(ids[:, :1], use_cache=True)
        assert part.cache.get_seq_length() == 1
        part = model(ids[:, 1:5], cache=part.cache, use_cache=True)
        assert part.cache.get_seq_length() == 5
        part = model(ids[:, 5:], cache=part.cache, use_cache=True)
        assert part.cache.get_seq_length() == ids.shape[1]
        torch.testing.assert_close(
            part.logits, expected[:, -1:], atol=1e-4, rtol=1e-4
        )
        part.cache.reset()
        assert part.cache.get_seq_length() == 0
        restarted = model(ids, cache=part.cache, use_cache=True).logits
        torch.testing.assert_close(restarted, expected, atol=1e-4, rtol=1e-4)


def test_dense_baseline_forward_and_generate():
    model = tiny_model(first_k_dense_replace=1)
    ids = torch.tensor(
        [[1, 5, 7, 8, 9, 10, 11], [1, 6, 4, 3, 10, 11, 12]]
    )
    mask = torch.tensor(
        [[0, 0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1]]
    )
    with torch.inference_mode():
        logits = model(ids, attention_mask=mask, use_cache=False).logits
        assert torch.isfinite(logits).all()
        generated = model.generate(
            ids,
            attention_mask=mask,
            max_new_tokens=3,
            do_sample=False,
            eos_token_id=None,
            use_cache=False,
        )
        cached = model.generate(
            ids,
            attention_mask=mask,
            max_new_tokens=3,
            do_sample=False,
            eos_token_id=None,
            use_cache=True,
        )
        manual = ids.clone()
        for _ in range(3):
            growing_mask = torch.cat(
                [
                    mask,
                    torch.ones(
                        mask.shape[0],
                        manual.shape[1] - ids.shape[1],
                        dtype=mask.dtype,
                    ),
                ],
                dim=1,
            )
            prediction = model(
                manual, attention_mask=growing_mask, use_cache=False
            ).logits[:, -1].argmax(-1)
            manual = torch.cat((manual, prediction[:, None]), dim=1)
    assert generated.shape == (2, ids.shape[1] + 3)
    assert torch.equal(generated, manual)
    assert torch.equal(cached, manual)


def test_return_dict_false_config_keeps_causal_lm_output():
    model = tiny_model(return_dict=False)
    ids = torch.tensor([[1, 5, 7, 8]])
    with torch.inference_mode():
        as_tuple = model(ids, use_cache=False)
        as_dict = model(ids, use_cache=False, return_dict=True)
    assert isinstance(as_tuple, tuple)
    assert not isinstance(as_dict, tuple)
    assert as_dict.logits.shape == (1, ids.shape[1], model.config.vocab)
    torch.testing.assert_close(as_tuple[0], as_dict.logits, rtol=0, atol=0)


@pytest.mark.parametrize("attn_implementation", ["eager", "sdpa"])
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("explicit_positions", [False, True])
def test_calibration_capture_and_replay_match_native_layers(
    attn_implementation, padded, explicit_positions
):
    model = tiny_model(
        first_k_dense_replace=1,
        attn_implementation=attn_implementation,
    )
    ids = torch.tensor(
        [[1, 5, 7, 8, 9, 10, 11], [1, 6, 4, 3, 10, 11, 12]]
    )
    mask = torch.ones_like(ids)
    if padded:
        mask[0, :2] = 0
    positions = mask.cumsum(-1).sub(1).clamp_min(0) if explicit_positions else None
    example = {"input_ids": ids, "attention_mask": mask}
    if positions is not None:
        example["position_ids"] = positions

    wrapper = GigaChat4QModel(
        model=model, quantized=False, quantize_config=None
    )
    device = torch.device("cpu")
    native_calls = []
    captured = {}
    handles = []

    def first_layer_hook(module, args, kwargs):
        nonlocal captured
        one_kwargs = {
            key: value
            for key, value in kwargs.items()
            if key not in ("hidden_states", "attention_mask", "position_ids")
        }
        one_kwargs = wrapper.capture_first_layer_input_kwargs(
            args, kwargs, device, one_kwargs
        )
        captured = wrapper.capture_layer_type_replay_kwargs(
            args, kwargs, device, one_kwargs
        )

    def record_native(module, args, kwargs):
        native_calls.append((module, args[0].clone(), dict(kwargs)))

    handles.append(
        model.model.layers[0].register_forward_pre_hook(
            first_layer_hook, with_kwargs=True
        )
    )
    for layer in model.model.layers:
        handles.append(
            layer.register_forward_pre_hook(record_native, with_kwargs=True)
        )

    try:
        wrapper.begin_input_capture_example(example, device)
        with torch.inference_mode():
            model(
                input_ids=ids,
                attention_mask=mask,
                position_ids=positions,
                use_cache=False,
            )
    finally:
        wrapper.end_input_capture_example()
        for handle in handles:
            handle.remove()

    assert len(native_calls) == 4
    assert captured
    first_native = native_calls[0][2]
    for layer, hidden_states, native_kwargs in native_calls:
        replay_inputs = {
            key: value
            for key, value in captured.items()
            if key not in ("cache", "past_key_values", "past_key_value")
        }
        replay_inputs["attention_mask"] = first_native["attention_mask"]
        replay_inputs["position_ids"] = first_native["position_ids"]
        replay_inputs["use_cache"] = False
        prepared = wrapper.prepare_layer_replay_kwargs(
            layer, [hidden_states], replay_inputs, device
        )

        native_mask = native_kwargs["attention_mask"]
        replay_mask = prepared.get("attention_mask")
        if layer.layer_type == "linear_attention":
            assert replay_mask is not None
            assert replay_mask.ndim == 2
            torch.testing.assert_close(
                replay_mask, native_mask, rtol=0, atol=0
            )
        else:
            assert native_mask.ndim == 4
            if replay_mask is None:
                assert attn_implementation == "sdpa"
                assert not padded
            else:
                assert replay_mask.ndim == 4
                torch.testing.assert_close(
                    replay_mask, native_mask, rtol=0, atol=0
                )

        native_rotary = native_kwargs["position_embeddings"]
        replay_rotary = prepared["position_embeddings"]
        for actual, expected in zip(replay_rotary, native_rotary):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        with torch.inference_mode():
            expected = layer(hidden_states, **native_kwargs)
            actual = layer(hidden_states, **prepared)
        assert torch.isfinite(expected).all()
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_model_rejects_plain_dynamic_cache():
    from gptqmodel.models.ports.runtime import DynamicCache

    model = tiny_model()
    cache = DynamicCache(config=model.config)
    with pytest.raises(TypeError, match="GigaChat4DynamicCache"):
        model(torch.tensor([[1, 7, 9]]), cache=cache, use_cache=True)


@pytest.mark.parametrize("full_attention_layers", [[], [1, 3]])
@pytest.mark.parametrize("prefill_length", [1, 2])
def test_cached_prefill_with_single_left_padding_token(full_attention_layers, prefill_length):
    model = tiny_model(full_attention_layers=full_attention_layers)
    generator = torch.Generator().manual_seed(18)
    ids = torch.tensor([[1, 5, 7], [11, 6, 4]])
    mask = torch.tensor([[1, 1, 1], [0, 1, 1]])
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.ndim == 2:
                parameter.copy_(
                    torch.randn(parameter.shape, generator=generator) * 0.19
                )
        expected = model(ids, attention_mask=mask, use_cache=False).logits[:, prefill_length:]
        prefix = model(
            ids[:, :prefill_length], attention_mask=mask[:, :prefill_length], use_cache=True
        )
        continued = model(
            ids[:, prefill_length:],
            attention_mask=mask,
            cache=prefix.cache,
            use_cache=True,
        )
    torch.testing.assert_close(continued.logits, expected, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("attn_implementation", ["eager", "sdpa"])
def test_dsa_fully_masked_query_has_zero_attention_output(attn_implementation):
    model = tiny_model(attn_implementation=attn_implementation)
    backbone = model.model
    layer = backbone.layers[1].self_attn
    hidden = backbone.token_embedding(torch.tensor([[1, 7, 9]])).detach().requires_grad_()
    positions = torch.arange(3).unsqueeze(0)
    position_embeddings = backbone.rotary_emb(hidden, positions)
    allowed = torch.tensor([[[[False, False, False], [False, True, False], [False, True, True]]]])
    output, weights = layer(hidden, position_embeddings, allowed, position_ids=positions)

    torch.testing.assert_close(output[0, 0], torch.zeros_like(output[0, 0]), atol=0, rtol=0)
    assert output[0, 1:].abs().max() > 0
    if weights is not None:
        assert torch.count_nonzero(weights[0, :, 0]) == 0
    output.sum().backward()
    assert torch.isfinite(hidden.grad).all()
    assert torch.count_nonzero(hidden.grad[0, 0]) == 0


def test_cache_reorder_repeat_select_crop_and_reset():
    from gptqmodel.models.ports.gigachat4.modeling_gigachat4 import (
        GigaChat4DynamicCache,
    )

    config = GigaChat4Config(**tiny_args())
    cache = GigaChat4DynamicCache(config)
    layer = cache.layers[1]
    keys = torch.arange(2 * 3 * 4).reshape(2, 1, 3, 4).float()
    values = keys + 100
    layer.update(keys, values)
    index_keys = torch.arange(2 * 3 * 5).reshape(2, 3, 5).float()
    cache.update_index_k(index_keys, 1)
    cache.reorder_cache(torch.tensor([1, 0]))
    torch.testing.assert_close(layer.keys[0], keys[1])
    torch.testing.assert_close(layer.index_keys[0], index_keys[1])
    cache.batch_repeat_interleave(2)
    assert layer.keys.shape[0] == 4
    cache.batch_select_indices(torch.tensor([3, 0]))
    assert layer.keys.shape[0] == 2
    layer.crop(-1)
    assert layer.keys.shape[-2] == 2
    assert layer.index_keys.shape[1] == 2
    cache.reset()
    assert cache.get_seq_length() == 0
    assert layer.index_keys is None


@pytest.mark.parametrize("full_attention_layers", [[0], [0, 1, 2, 3]])
def test_cache_crop_keeps_attention_and_recurrent_states_consistent(full_attention_layers):
    model = tiny_model(full_attention_layers=full_attention_layers)
    ids = torch.tensor([[1, 7, 9, 5]])
    with torch.inference_mode():
        expected = model(ids, use_cache=False).logits
        cache = model(ids[:, :3], use_cache=True).cache
        layer = cache.layers[0]
        if full_attention_layers == [0]:
            assert not cache.is_croppable
            with pytest.raises(ValueError, match="cannot roll back recurrent layers"):
                cache.crop(-1)
            assert layer.keys.shape[-2] == layer.index_keys.shape[1] == 3
            actual = model(ids[:, 3:], cache=cache, use_cache=True).logits
            torch.testing.assert_close(actual, expected[:, 3:], atol=1e-4, rtol=1e-4)
        else:
            assert cache.is_croppable
            cache.crop(-1)
            assert layer.keys.shape[-2] == layer.index_keys.shape[1] == 2
            actual = model(ids[:, 2:], cache=cache, use_cache=True).logits
            torch.testing.assert_close(actual, expected[:, 2:], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("attn_implementation", ["flex_attention", "flash_attention_2"])
def test_dsa_rejects_non_dense_attention_backends(attn_implementation):
    with pytest.raises(
        ValueError,
        match="eager/sdpa|does not support Flash Attention",
    ):
        model = tiny_model(attn_implementation=attn_implementation)
        model(torch.tensor([[1, 7, 9, 5]]), use_cache=False)


def test_flex_attention_matches_eager_without_dsa():
    from gptqmodel.models.ports.runtime.import_utils import is_torch_flex_attn_available

    if not is_torch_flex_attn_available():
        pytest.skip("PyTorch flex attention is unavailable")
    ids = torch.tensor([[1, 7, 9, 5, 6, 3]])
    eager = tiny_model(index_topk=None, attn_implementation="eager")
    flex = tiny_model(index_topk=None, attn_implementation="flex_attention")
    with torch.no_grad():
        expected = eager(ids, use_cache=False).logits
        actual = flex(ids, use_cache=False).logits
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


def test_gated_norm_and_router_keep_fp32_arithmetic_under_autocast():
    model = tiny_model()
    generator = torch.Generator().manual_seed(29)
    norm = model.model.layers[0].input_layernorm
    with torch.no_grad():
        for parameter in norm.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.3)
        states = torch.randn(
            (2, 3, model.config.hidden_size), generator=generator
        )
        expected = norm(states)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = norm(states)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    router = model.model.layers[1].mlp.router
    with torch.no_grad():
        router.weight.copy_(torch.randn(router.weight.shape, generator=generator) * 0.3)
        flat = torch.randn((6, model.config.hidden_size), generator=generator)
        expected_indices, expected_weights = router(flat)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual_indices, actual_weights = router(flat)
    assert torch.equal(actual_indices, expected_indices)
    torch.testing.assert_close(actual_weights, expected_weights, atol=0, rtol=0)


def test_tied_embedding_checkpoint_reloads_with_one_weight(tmp_path):
    from gptqmodel import BACKEND, GPTQModel
    from gptqmodel.weight_loader import safe_open

    model = tiny_model(tie_word_embeddings=True)
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
    assert {"lm_head.weight", "model.token_embedding.weight"} <= set(
        model.state_dict()
    )

    path = tmp_path / "tied"
    model.save_pretrained(path)
    write_tokenizer(path)
    with safe_open(path / "model.safetensors", framework="pt") as tensors:
        assert "model.token_embedding.weight" in tensors.keys()
        assert "lm_head.weight" not in tensors.keys()
    loaded = GPTQModel.load(
        str(path), backend=BACKEND.TORCH, device="cpu", dtype=torch.float32
    ).model
    assert loaded.get_input_embeddings().weight is loaded.get_output_embeddings().weight
    ids = torch.tensor([[1, 5, 7]])
    with torch.inference_mode():
        torch.testing.assert_close(loaded(ids).logits, model(ids).logits)


def test_embedding_replacement_keeps_module_identity_and_serves_token_ids():
    model = tiny_model()
    original = model.get_input_embeddings()
    assert model.get_output_embeddings().weight is not original.weight
    assert original.node_name == "token_embedding"
    assert original.node_path == ".text.token_embedding"
    assert (
        model.model.layers[0].self_attn.conv1d.node_path
        == ".text.layer.0.attention.conv1d"
    )

    replacement = torch.nn.Embedding.from_pretrained(
        torch.ones_like(original.weight)
    )
    model.set_input_embeddings(replacement)
    calls = []
    hooks = [
        table.register_forward_hook(lambda module, args, output: calls.append(module))
        for table in (original, replacement)
    ]
    try:
        with torch.inference_mode():
            model(torch.tensor([[1, 5, 7]]), use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    assert calls == [replacement]
    assert replacement.node_name == original.node_name
    assert replacement.node_path == original.node_path


@pytest.mark.parametrize(
    "child_path",
    [
        "input_layernorm.gate_up_projection",
        "self_attn.conv1d",
    ],
)
def test_offloaded_leaf_matches_resident_prefill_and_decode(tmp_path, child_path):
    from gptqmodel import BACKEND, GPTQModel
    from gptqmodel.weight_loader import Placement

    source = tiny_model(attn_implementation="eager")
    path = tmp_path / "source"
    leaf = f"model.layers.0.{child_path}"
    with torch.no_grad():
        torch.manual_seed(5123)
        for parameter in source.parameters():
            if parameter.ndim > 1:
                parameter.copy_(torch.randn_like(parameter) * 0.15)
    source.save_pretrained(path)
    write_tokenizer(path)
    loaded = GPTQModel.load(
        str(path),
        backend=BACKEND.TORCH,
        dtype=torch.float32,
        placement=Placement({"": "cpu", leaf: "disk>cpu"}),
        offload_dir=tmp_path / "offload",
    ).model
    ids = torch.tensor([[1, 5, 7], [11, 6, 4]])
    assert loaded.get_submodule(leaf).weight.is_meta
    with torch.inference_mode():
        expected = source(ids, use_cache=False).logits
        prefill = loaded(ids[:, :2], use_cache=True)
        decoded = loaded(ids[:, 2:], cache=prefill.cache, use_cache=True)
    torch.testing.assert_close(
        prefill.logits, expected[:, :2], atol=1e-4, rtol=1e-4
    )
    torch.testing.assert_close(
        decoded.logits, expected[:, 2:], atol=1e-4, rtol=1e-4
    )


def test_mtp_layer_key_mapping_and_forward():
    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key
    from tests.port_assets import read_port_json

    base = (
        Path(__file__).resolve().parents[1]
        / "gptqmodel/models/ports/gigachat4/fixtures"
    )
    released = read_port_json(
        base / "released_shapes.json"
    )
    config = GigaChat4ConfigFromReleased()
    layer = GigaChat4MTPLayer(config)
    actual = {key: list(value.shape) for key, value in layer.state_dict().items()}
    expected = {}
    for key, entry in released.items():
        if not key.startswith("model.layers.32."):
            continue
        if "weight_scale_inv" in key:
            continue
        name = key.removeprefix("model.layers.32.")
        if name == "embed_tokens.weight":
            runtime = "token_embedding.weight"
        elif name == "shared_head.head.weight":
            runtime = "shared_head.lm_head.weight"
        else:
            runtime = canonicalize_checkpoint_key(name).replace("self_attn.indexer.wq_b.", "self_attn.indexer.q.")
        expected[runtime] = entry["shape"]
    assert actual == expected
    assert len(actual) == 43

    ids = torch.tensor([[7]])
    previous = torch.randn(1, 1, config.hidden_size)
    with torch.inference_mode():
        hidden = layer(ids, previous)
        logits = layer.project_logits(hidden)
    assert hidden.shape == (1, 1, config.hidden_size)
    assert logits.shape == (1, 1, config.vocab)
    assert logits.abs().max() <= config.final_logit_softcapping + 1e-3


def GigaChat4ConfigFromReleased():
    from tests.port_assets import read_port_json

    path = (
        Path(__file__).resolve().parents[1]
        / "gptqmodel/models/ports/gigachat4/fixtures/released_config.json"
    )
    return GigaChat4Config.from_dict(read_port_json(path))


def test_released_meta_model_matches_pinned_inventory_and_ignores_mtp():
    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key
    from tests.port_assets import read_port_json

    base = (
        Path(__file__).resolve().parents[1]
        / "gptqmodel/models/ports/gigachat4/fixtures"
    )
    config = GigaChat4ConfigFromReleased()
    assert config.layer_types[3] == "full_attention"
    assert config.layer_types.count("full_attention") == 8
    assert config.num_nextn_predict_layers == 1
    with torch.device("meta"):
        model = GigaChat4ForCausalLM(config)
    released = read_port_json(base / "released_shapes.json")
    assert len(released) == 36700
    expected = {
        canonicalize_checkpoint_key(key).replace("self_attn.indexer.wq_b.", "self_attn.indexer.q."): value["shape"]
        for key, value in released.items()
        if "weight_scale_inv" not in key
        and not key.startswith("model.layers.32.")
    }
    actual = {key: list(value.shape) for key, value in model.state_dict().items()}
    assert actual == expected
    assert len(actual) == 18699


def _write_tiny_fp8_checkpoint(tmp_path):
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("float8_e4m3fn is unavailable")
    options = {
        "first_k_dense_replace": 1,
        "index_topk": 16,
        "index_n_heads": 4,
        "index_head_dim": 8,
    }
    source = tiny_model(**options).to(torch.float16)
    fp8_paths = set()
    for layer_idx, layer in enumerate(source.model.layers):
        if layer.layer_type == "linear_attention":
            fp8_paths.add(
                f"model.layers.{layer_idx}.self_attn.in_proj_qkvz.weight"
            )
            fp8_paths.add(f"model.layers.{layer_idx}.self_attn.out.weight")
        else:
            for leaf in (
                "q_a_proj",
                "q_b_proj",
                "kv_a_proj_with_mqa",
                "kv_b_proj",
                "out",
            ):
                fp8_paths.add(
                    f"model.layers.{layer_idx}.self_attn.{leaf}.weight"
                )
            fp8_paths.add(
                f"model.layers.{layer_idx}.self_attn.indexer.q.weight"
            )
        if layer_idx >= 1:
            for expert_idx in range(4):
                for leaf in ("gate", "up", "down"):
                    fp8_paths.add(
                        f"model.layers.{layer_idx}.mlp.experts.{expert_idx}.{leaf}.weight"
                    )

    block = (8, 8)
    fp8_dtype = torch.float8_e4m3fn
    fp8_max = torch.finfo(fp8_dtype).max
    tensors = {}
    reference_state = {}

    def released_key(key):
        key = key.replace(
            "model.token_embedding.", "model.embed_tokens.", 1
        )
        key = key.replace(".gate.", ".gate_proj.")
        key = key.replace(".up.", ".up_proj.")
        key = key.replace(".down.", ".down_proj.")
        key = key.replace(".mlp.router.", ".mlp.gate.")
        key = key.replace(".indexer.q.", ".indexer.wq_b.").replace(".indexer.k.", ".indexer.wk.")
        parts = key.split(".")
        if len(parts) > 3 and parts[:2] == ["model", "layers"]:
            layer = source.model.layers[int(parts[2])]
            if layer.layer_type == "linear_attention":
                key = key.replace(
                    ".self_attn.out.", ".self_attn.out_proj."
                )
            else:
                key = key.replace(".self_attn.out.", ".self_attn.o_proj.")
        return key

    for key, value in source.state_dict().items():
        checkpoint_key = released_key(key)
        if key in fp8_paths:
            rows, cols = value.shape
            br, bc = block
            pad_rows, pad_cols = -rows % br, -cols % bc
            padded = F.pad(value.float(), (0, pad_cols, 0, pad_rows))
            blocks = padded.reshape(
                (rows + pad_rows) // br,
                br,
                (cols + pad_cols) // bc,
                bc,
            )
            scale = (blocks.abs().amax(dim=(1, 3)) / fp8_max).clamp(
                min=torch.finfo(torch.float32).tiny
            )
            expanded = scale.repeat_interleave(br, dim=0).repeat_interleave(
                bc, dim=1
            )[:rows, :cols]
            codes = (value.float() / expanded).clamp(-fp8_max, fp8_max).to(
                fp8_dtype
            )
            tensors[checkpoint_key] = codes
            tensors[checkpoint_key + "_scale_inv"] = scale.float()
            reference_state[key] = (codes.float() * expanded).to(torch.float16)
        else:
            tensors[checkpoint_key] = value
            reference_state[key] = value

    checkpoint = tmp_path / "fp8"
    checkpoint.mkdir()
    save_file(tensors, str(checkpoint / "model.safetensors"))
    values = tiny_values(**options)
    values["quantization_config"] = {
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "quant_method": "fp8",
        "weight_block_size": list(block),
        "ignored_layers": [
            "lm_head",
            "embed_tokens",
            "shared_head.head",
            "mlp.gate.weight",
            "eh_proj",
            "self_attn.A_log",
            "self_attn.conv1d",
            "self_attn.dt_bias",
            "self_attn.in_proj_ba",
            "self_attn.norm.weight",
            "self_attn.gate_proj",
            "gate_up_projection",
            "gate_down_projection",
            "shared_expert_sigmoid",
            "indexer.wk",
            "indexer.weights_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
            "mlp.shared_experts",
        ],
    }
    (checkpoint / "config.json").write_text(json.dumps(values))
    write_tokenizer(checkpoint)
    return checkpoint, options, fp8_paths, reference_state


def test_tiny_fp8_checkpoint_loads_and_matches_dequantized_oracle(tmp_path):
    from gptqmodel import BACKEND, GPTQModel
    from gptqmodel.nn_modules.qlinear.fp8 import TorchFP8Linear

    checkpoint, options, fp8_paths, reference_state = _write_tiny_fp8_checkpoint(
        tmp_path
    )
    loaded = GPTQModel.load(
        str(checkpoint),
        backend=BACKEND.TORCH,
        device="cpu",
        dtype=torch.float32,
        offload_dir=tmp_path / "load-fp8",
    )
    fp8_modules = {
        f"{name}.weight"
        for name, module in loaded.model.named_modules()
        if isinstance(module, TorchFP8Linear)
    }
    assert fp8_modules == fp8_paths
    for layer_idx in (1, 3):
        name = f"model.layers.{layer_idx}.self_attn.indexer.k.weight"
        torch.testing.assert_close(loaded.model.get_parameter(name), reference_state[name].float(), rtol=0, atol=0)
    reference = tiny_model(**options)
    reference.load_state_dict(reference_state, strict=True)
    ids = torch.tensor(
        [[1, 7, 9, 5, 12, 17, 21, 32, 15, 24, 36, 42, 51, 61, 11, 8]]
    )
    with torch.no_grad():
        actual = loaded.model(ids, use_cache=False).logits.float()
        expected = reference(ids, use_cache=False).logits.float()
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_requantize_released_fp8_checkpoint(tmp_path, dtype):
    from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
    from gptqmodel.nn_modules.qlinear import BaseQuantLinear
    from gptqmodel.quantization.config import GPTQConfig
    from gptqmodel.weight_loader import safe_open

    source, options, _, reference_state = _write_tiny_fp8_checkpoint(tmp_path)
    config = GPTQConfig(
        bits=4,
        group_size=16,
        device="cpu",
        offload_to_disk_path=str(tmp_path / "offload"),
    )
    wrapper = GPTQModel.load(
        str(source),
        quantize_config=config,
        dtype=dtype,
        backend=BACKEND.TORCH,
    )
    assert wrapper.checkpoint_source is not None
    generator = torch.Generator().manual_seed(27)
    rows = torch.randint(4, 64, (4, 1, 16), generator=generator)
    samples = [
        {"input_ids": row, "attention_mask": torch.ones_like(row)} for row in rows
    ]
    wrapper.quantize(
        CalibrationConfig(dataset=samples, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )
    reference_source = tiny_model(**options)
    plan = GigaChat4QModel(
        model=reference_source,
        quantized=False,
        quantize_config=config,
    ).module_plan()
    expected = set()
    for index, layer in enumerate(reference_source.model.layers):
        for name, module in layer.named_modules():
            if isinstance(module, torch.nn.Linear):
                spec = plan.find(name)
                if spec is not None and spec.quantize:
                    expected.add(f"model.layers.{index}.{name}")
    packed = {
        name
        for name, module in wrapper.model.named_modules()
        if isinstance(module, BaseQuantLinear)
    }
    assert packed == expected

    output = tmp_path / "gptq"
    wrapper.save(str(output))
    saved_keys = set()
    for shard in output.glob("*.safetensors"):
        with safe_open(shard, framework="pt") as handle:
            saved_keys.update(handle.keys())
    for layer_idx in (1, 3):
        prefix = f"model.layers.{layer_idx}.self_attn.indexer"
        assert {f"{prefix}.q.weight", f"{prefix}.k.weight"} <= saved_keys
        assert not {f"{prefix}.wq_b.weight", f"{prefix}.wk.weight"} & saved_keys
    loaded = GPTQModel.load(
        str(output),
        backend=BACKEND.TORCH,
        device="cpu",
        dtype=dtype,
        offload_dir=tmp_path / "load-gptq",
    )
    metadata = json.loads((output / "config.json").read_text())
    assert "rope_scaling" not in metadata
    assert loaded.model.config.rope_parameters == wrapper.model.config.rope_parameters
    for layer_idx in (1, 3):
        name = f"model.layers.{layer_idx}.self_attn.indexer.k.weight"
        torch.testing.assert_close(loaded.model.get_parameter(name), reference_state[name].to(dtype), rtol=0, atol=0)
    with torch.inference_mode():
        expected_logits = wrapper.model(rows[0], use_cache=False).logits
        actual_logits = loaded.model(rows[0], use_cache=False).logits
    assert torch.isfinite(actual_logits).all()
    torch.testing.assert_close(actual_logits, expected_logits, atol=0, rtol=0)


@pytest.mark.parametrize("method", ["gptq", "awq"])
def test_public_gptq_and_plain_awq_roundtrip_preserves_mtp(tmp_path, method):
    from safetensors.torch import load_file

    from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
    from gptqmodel.nn_modules.qlinear import BaseQuantLinear
    from gptqmodel.nn_modules.qlinear.torch import TorchLinear
    from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
    from gptqmodel.quantization.config import AWQConfig, GPTQConfig

    source = tiny_model(
        first_k_dense_replace=1,
        num_nextn_predict_layers=1,
    )
    path = tmp_path / "source"
    source.save_pretrained(path)
    write_tokenizer(path)
    payload = path / "model.safetensors"
    tensors = load_file(str(payload))
    hidden = source.config.hidden_size
    vocab = source.config.vocab
    mtp = {
        "model.layers.4.enorm.weight": torch.linspace(
            -1.0, 1.0, hidden, dtype=torch.float16
        ),
        "model.layers.4.eh_proj.weight": torch.randn(
            hidden, hidden * 2, dtype=torch.float16
        ),
        "model.layers.4.shared_head.head.weight": torch.randn(
            vocab, hidden, dtype=torch.float16
        ),
    }
    save_file({**tensors, **mtp}, str(payload), metadata={"format": "pt"})
    original = {key: value.clone() for key, value in source.state_dict().items()}
    generator = torch.Generator().manual_seed(27)
    calibration_rows = torch.randint(
        4, source.config.vocab, (4, 1, 16), generator=generator
    )
    samples = [
        {"input_ids": row, "attention_mask": torch.ones_like(row)}
        for row in calibration_rows
    ]
    if method == "gptq":
        qcfg = GPTQConfig(
            bits=4,
            group_size=16,
            device="cpu",
            offload_to_disk_path=str(tmp_path / "offload-gptq"),
        )
    else:
        qcfg = AWQConfig(
            bits=4,
            group_size=16,
            device="cpu",
            fallback=None,
            offload_to_disk_path=str(tmp_path / "offload-awq"),
        )

    wrapper = GPTQModel.load(
        str(path),
        quantize_config=qcfg,
        backend=BACKEND.TORCH,
        dtype=torch.float16,
    )
    for layer in wrapper.model.model.layers:
        assert wrapper.awq_fold_declarations(layer) == []
    wrapper.quantize(
        CalibrationConfig(dataset=samples, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )
    expected = expected_tiny_quantized_paths()
    assert len(expected) == 62
    packed = {
        name: module
        for name, module in wrapper.model.named_modules()
        if isinstance(module, BaseQuantLinear)
    }
    assert set(packed) == expected, (qcfg, sorted(set(packed) ^ expected))
    expected_type = TorchLinear if method == "gptq" else AwqTorchLinear
    assert all(type(module) is expected_type for module in packed.values())
    for module in packed.values():
        assert module.qweight is not None and module.qweight.numel() > 0
        assert module.scales is not None and module.scales.numel() > 0
    source_linears = {
        name
        for name, module in source.named_modules()
        if isinstance(module, torch.nn.Linear)
    }
    excluded = source_linears - expected
    assert excluded
    wrapper_modules = dict(wrapper.model.named_modules())
    for name in excluded:
        module = wrapper_modules[name]
        assert isinstance(module, torch.nn.Linear), name
        assert not isinstance(module, BaseQuantLinear), name
        torch.testing.assert_close(
            module.weight,
            dict(source.named_modules())[name].weight.to(module.weight.dtype),
            rtol=0,
            atol=0,
        )
    for key, value in wrapper.model.state_dict().items():
        if any(
            marker in key
            for marker in (
                "gate_up_projection",
                "gate_down_projection",
                ".router.",
                ".indexer.",
            )
        ):
            if key in original:
                torch.testing.assert_close(
                    value, original[key].to(value.dtype), rtol=0, atol=0
                )

    ids = samples[0]["input_ids"]
    attention_mask = samples[0]["attention_mask"]
    with torch.no_grad():
        logits = wrapper.model(ids, use_cache=False).logits
        assert torch.isfinite(logits).all()
        generated = wrapper.generate(
            ids,
            attention_mask=attention_mask,
            max_new_tokens=3,
            do_sample=False,
            eos_token_id=None,
            use_cache=False,
        )
        cached_generated = wrapper.generate(
            ids,
            attention_mask=attention_mask,
            max_new_tokens=3,
            do_sample=False,
            eos_token_id=None,
            use_cache=True,
        )
    assert torch.equal(generated, cached_generated)
    target = tmp_path / f"saved-{method}"
    wrapper.save(str(target))
    assert list(target.glob("*.safetensors"))
    assert not list(target.glob("*.bin"))
    assert not list(target.glob("*.pt"))
    saved = {}
    for shard in target.glob("*.safetensors"):
        saved.update(load_file(str(shard)))
    for key, value in mtp.items():
        assert torch.equal(saved[key], value), key
    reloaded = GPTQModel.load(
        str(target),
        backend=BACKEND.TORCH,
        dtype=torch.float16,
        device="cpu",
        offload_dir=tmp_path / f"load-{method}",
    )
    reloaded_packed = {
        name: module
        for name, module in reloaded.model.named_modules()
        if isinstance(module, BaseQuantLinear)
    }
    assert set(reloaded_packed) == expected
    assert all(
        type(module) is expected_type for module in reloaded_packed.values()
    )
    with torch.no_grad():
        reloaded_logits = reloaded.model(ids, use_cache=False).logits
        torch.testing.assert_close(reloaded_logits, logits, rtol=0, atol=0)
        reloaded_generated = reloaded.generate(
            ids,
            attention_mask=attention_mask,
            max_new_tokens=3,
            do_sample=False,
            eos_token_id=None,
            use_cache=False,
        )
        reloaded_cached = reloaded.generate(
            ids,
            attention_mask=attention_mask,
            max_new_tokens=3,
            do_sample=False,
            eos_token_id=None,
            use_cache=True,
        )
    assert torch.equal(reloaded_generated, generated)
    assert torch.equal(reloaded_cached, cached_generated)
