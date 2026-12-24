# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from gptqmodel.models.definitions.minicpm_sala import (
    MiniCPMSALAQModel,
)
from gptqmodel.models.ports.minicpm_sala import modeling_minicpm_sala
from gptqmodel.models.ports.minicpm_sala.configuration_minicpm_sala import (
    MiniCPMSALAConfig,
    MiniCPMSALASparseConfig,
)
from gptqmodel.models.ports.minicpm_sala.modeling_minicpm_sala import (
    MiniCPMSALAForCausalLM,
)
from gptqmodel.models.ports.minicpm_sala.sparse_attention import (
    _compressed_keys,
    sparse_gqa_attention,
)
from gptqmodel.utils.hf import build_shell_model, load_model_config


FIXTURES = Path(__file__).resolve().parent / "fixtures/ports/minicpm_sala"
RELEASED_CONFIG = FIXTURES / "released_config.json"
RELEASED_DIGEST = "596564e1ac0a3c8f2cc5f206433d9a899eb61a25ebc50941576b04b9d5aa040b"


def tiny_values(**overrides):
    values = {
        "model_type": "minicpm_sala",
        "vocab_size": 64,
        "hidden_size": 128,
        "intermediate_size": 192,
        "num_hidden_layers": 4,
        "num_attention_heads": 16,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "lightning_head_dim": 8,
        "lightning_nh": 16,
        "lightning_nkv": 16,
        "mixer_types": ["minicpm4", "lightning-attn", "minicpm4", "lightning-attn"],
        "hidden_act": "silu",
        "max_position_embeddings": 128,
        "initializer_range": 0.1,
        "rms_norm_eps": 1e-5,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "tie_word_embeddings": False,
        "scale_emb": 12,
        "scale_depth": 1.4,
        "dim_model_base": 8,
        "mup_denominator": 4,
        "use_output_gate": True,
        "use_output_norm": True,
        "qk_norm": True,
        "attn_use_output_gate": True,
        "attn_use_rope": False,
        "lightning_use_rope": True,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "rope_theta": 10000.0,
    }
    values.update(overrides)
    return values


def tiny_config(**overrides):
    return MiniCPMSALAConfig(**tiny_values(**overrides))


def tiny_model(seed=271, **overrides):
    torch.manual_seed(seed)
    return MiniCPMSALAForCausalLM(tiny_config(**overrides)).eval()


@pytest.mark.parametrize("trust,bypass", [(False, None), (True, "1")])
def test_package_selection_ignores_checkpoint_python(tmp_path, monkeypatch, trust, bypass):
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
    (tmp_path / "hostile.py").write_text("raise AssertionError('checkpoint Python executed')\n")
    config = load_model_config(tmp_path, trust_remote_code=trust)
    shell = build_shell_model(
        MiniCPMSALAQModel.loader,
        config=config,
        trust_remote_code=trust,
        _fast_init=True,
    )
    model = MiniCPMSALAQModel.loader.from_config(config, trust_remote_code=trust)
    assert type(config).__module__.startswith("gptqmodel.models.ports.minicpm_sala.")
    assert type(model).__module__.startswith("gptqmodel.models.ports.minicpm_sala.")
    assert type(shell) is type(model)
    with torch.inference_mode():
        assert model(torch.tensor([[1, 7, 9]]), use_cache=False).logits.shape == (1, 3, 64)


def test_released_config_normalization_and_validation():
    config = MiniCPMSALAConfig.from_pretrained(RELEASED_CONFIG)
    assert config.model_type == "minicpm_sala"
    assert config.vocab_size == 73448
    assert config.hidden_size == 4096
    assert config.num_hidden_layers == 32
    assert config.head_dim == 128
    assert config.lightning_head_dim == 128
    assert config.lightning_nh == 32
    assert config.lightning_nkv == 32
    assert config.layer_types.count("full_attention") == 8
    assert config.layer_types.count("linear_attention") == 24
    assert config.sparse_config.block_size == 64
    assert config.sparse_config.dense_len == 8192
    assert config.rope_parameters["rope_type"] == "default"
    serialized = config.to_dict()
    assert serialized["mixer_types"][0] == "minicpm4"
    assert serialized["sparse_config"]["kernel_stride"] == 16
    restored = MiniCPMSALAConfig.from_dict(serialized)
    assert restored.mixer_types == config.mixer_types
    assert restored.sparse_config == config.sparse_config

    with pytest.raises(ValueError, match="Unsupported mixer"):
        tiny_config(mixer_types=["minicpm4", "unknown", "minicpm4", "minicpm4"])
    with pytest.raises(ValueError, match="head_dim"):
        tiny_config(head_dim=6)
    with pytest.raises(ValueError, match="kernel_stride"):
        tiny_config(sparse_config={"block_size": 5, "kernel_stride": 2})
    with pytest.raises(ValueError, match="use_nope"):
        tiny_config(sparse_config={"use_nope": True})


def test_flat_lightning_settings_reach_the_canonical_layer():
    with pytest.raises(ValueError, match="Conflicting lightning_nh"):
        tiny_model(lightning_nh=8, lightning={"attention_heads": 6})
    model = tiny_model(lightning_nh=8, lightning_nkv=2, lightning_scale="1/d")
    config = model.config
    assert config.lightning.attention_heads == 8
    assert config.lightning.key_value_heads == 2
    attention = model.model.layers[1].self_attn
    assert attention.q.out_features == 8 * 8
    assert attention.k.out_features == 2 * 8
    assert attention.scaling == 1 / 8
    checkpoint = config.to_dict()
    assert checkpoint["lightning_nh"] == 8
    assert checkpoint["lightning_nkv"] == 2
    assert checkpoint["lightning_scale"] == "1/d"
    assert MiniCPMSALAConfig.from_dict(checkpoint).lightning == config.lightning


@pytest.mark.parametrize(
    "options, error",
    [
        ({"kernel_size": 4, "kernel_stride": 8}, "kernel_stride"),
        ({"init_blocks": 2, "topk": 2}, "topk"),
    ],
)
def test_sparse_config_checks_compression_and_forced_block_geometry(options, error):
    with pytest.raises(ValueError, match=error):
        tiny_config(sparse_config=options)


def test_model_node_paths_follow_embedding_replacement():
    model = tiny_model()
    query = model.model.layers[0].self_attn.q
    assert (query.node_name, query.node_path) == ("q", ".text.layer.0.attention.q")
    old_embedding = model.get_input_embeddings()
    replacement = torch.nn.Embedding(model.config.vocab, model.config.hidden_size)
    ids = torch.tensor([[1, 7, 12]])
    with torch.inference_mode():
        before = model(ids, use_cache=False).logits
        expected = model(inputs_embeds=replacement(ids) * model.config.scale_emb, use_cache=False).logits
        model.set_input_embeddings(replacement)
        actual = model(ids, use_cache=False).logits

    assert model.model.token_embedding is replacement
    assert (replacement.node_name, replacement.node_path) == (old_embedding.node_name, old_embedding.node_path)
    assert not torch.allclose(before, expected)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_released_checkpoint_keys_load_into_canonical_runtime(tmp_path):
    from safetensors.torch import save_file

    from gptqmodel.weight_loader.translate import CheckpointTranslator

    model = tiny_model()
    mapping = MiniCPMSALAQModel.resolve_hf_conversion_map_reversed(model)
    released = {
        CheckpointTranslator.convert_hf_checkpoint_key(name, mapping): tensor
        for name, tensor in model.state_dict().items()
    }
    (tmp_path / "config.json").write_text(json.dumps(model.config.to_dict()))
    save_file(released, tmp_path / "model.safetensors")

    loaded = MiniCPMSALAQModel.loader.from_pretrained(str(tmp_path))
    assert type(loaded) is MiniCPMSALAForCausalLM
    assert set(loaded.state_dict()) == set(model.state_dict())
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], tensor, rtol=0, atol=0)
    ids = torch.tensor([[1, 7, 12, 3]])
    with torch.inference_mode():
        torch.testing.assert_close(
            loaded(ids, use_cache=False).logits,
            model(ids, use_cache=False).logits,
            rtol=0,
            atol=0,
        )


def _linear(x, module):
    return F.linear(
        x.double(),
        module.weight.double(),
        None if module.bias is None else module.bias.double(),
    )


def _rms(x, module):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + module.variance_epsilon) * module.weight.double()


def _lightning_rates(heads):
    base = 1 << (heads.bit_length() - 1)
    levels = [8 * i / base for i in range(1, base + 1)]
    levels += [4 * (2 * i + 1) / base for i in range(heads - base)]
    return torch.tensor([2.0 ** (-level) for level in levels], dtype=torch.float64)


def _full_oracle(x, module, config):
    batch, seq, _ = x.shape
    heads, kv_heads, dim = config.num_attention_heads, config.num_key_value_heads, config.head_dim
    q = _linear(x, module.q).view(batch, seq, heads, dim).transpose(1, 2)
    k = _linear(x, module.k).view(batch, seq, kv_heads, dim).transpose(1, 2)
    v = _linear(x, module.v).view(batch, seq, kv_heads, dim).transpose(1, 2)
    k = k.repeat_interleave(heads // kv_heads, dim=1)
    v = v.repeat_interleave(heads // kv_heads, dim=1)
    scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(dim)
    mask = torch.ones(seq, seq, dtype=torch.bool).tril()
    weights = scores.masked_fill(~mask, float("-inf")).softmax(-1)
    result = torch.matmul(weights, v).transpose(1, 2).contiguous().reshape(batch, seq, heads * dim)
    if module.gate is not None:
        result = result * _linear(x, module.gate).sigmoid()
    return _linear(result, module.out)


def _lightning_oracle(x, module, config):
    batch, seq, _ = x.shape
    heads, kv_heads, dim = config.lightning_nh, config.lightning_nkv, config.lightning_head_dim
    q = _linear(x, module.q).view(batch, seq, heads, dim).transpose(1, 2)
    k = _linear(x, module.k).view(batch, seq, kv_heads, dim).transpose(1, 2)
    v = _linear(x, module.v).view(batch, seq, kv_heads, dim).transpose(1, 2)
    if module.q_norm is not None:
        q = _rms(q, module.q_norm)
        k = _rms(k, module.k_norm)
    positions = torch.arange(seq, dtype=torch.float64)[None, :].expand(batch, -1)
    inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))
    angles = positions[..., None] * inv_freq
    phase = torch.cat((angles, angles), dim=-1).unsqueeze(1)

    def rotate(tensor):
        first, second = tensor[..., : dim // 2], tensor[..., dim // 2 :]
        rotated = torch.cat((-second, first), dim=-1)
        return tensor * phase.cos() + rotated * phase.sin()

    if module.use_rope:
        q, k = rotate(q), rotate(k)
    k = k.repeat_interleave(heads // kv_heads, dim=1)
    v = v.repeat_interleave(heads // kv_heads, dim=1)
    scale = dim**-0.5
    slope = _lightning_rates(heads)
    state = torch.zeros(batch, heads, dim, dim, dtype=torch.float64)
    outputs = []
    for token in range(seq):
        decay = torch.exp(-slope)[None, :, None, None]
        state = state * decay + k[:, :, token, :].unsqueeze(-1) * v[:, :, token, :].unsqueeze(-2)
        outputs.append(torch.einsum("bhd,bhdv->bhv", q[:, :, token, :] * scale, state))
    result = torch.stack(outputs, dim=2).transpose(1, 2).contiguous().reshape(batch, seq, -1)
    if module.o_norm is not None:
        result = _rms(result, module.o_norm)
    if module.gate is not None:
        result = result * _linear(x, module.gate).sigmoid()
    return _linear(result, module.out)


def _oracle(model, input_ids):
    config = model.config
    hidden = model.model.token_embedding.weight.double()[input_ids] * config.scale_emb
    scale = config.scale_depth / math.sqrt(config.num_hidden_layers)
    for index, layer in enumerate(model.model.layers):
        residual = hidden
        normalized = _rms(hidden, layer.input_layernorm)
        if config.mixer_types[index] == "minicpm4":
            attn = _full_oracle(normalized, layer.self_attn, config)
        else:
            attn = _lightning_oracle(normalized, layer.self_attn, config)
        hidden = residual + attn * scale
        residual = hidden
        normalized = _rms(hidden, layer.post_attention_layernorm)
        mlp = _linear(F.silu(_linear(normalized, layer.mlp.gate)) * _linear(normalized, layer.mlp.up), layer.mlp.down)
        hidden = residual + mlp * scale
    hidden = _rms(hidden, model.model.final_layernorm)
    hidden = hidden / (config.hidden_size / config.dim_model_base)
    return F.linear(hidden, model.lm_head.weight.double())


def test_tiny_model_matches_independent_oracle():
    model = tiny_model()
    ids = torch.tensor([[1, 7, 12, 3, 9, 5], [2, 4, 8, 6, 0, 11]])
    with torch.inference_mode():
        logits = model(ids, use_cache=False).logits
        expected = _oracle(model, ids)
    assert logits.dtype == torch.float32
    assert torch.allclose(logits, expected.float(), atol=2e-5, rtol=2e-5), (logits - expected.float()).abs().max()


def test_sdpa_attention_weights_preserve_causality():
    model = tiny_model(attn_implementation="sdpa")
    assert model.config._attn_implementation == "sdpa"
    ids = torch.tensor([[1, 7, 12, 3, 9, 5]])
    with torch.inference_mode():
        expected = model(ids, use_cache=False).logits
        output = model(ids, use_cache=False, output_attentions=True)

    assert output.attentions
    assert output.attentions[0].triu(1).count_nonzero() == 0
    torch.testing.assert_close(output.logits, expected, atol=3e-5, rtol=3e-5)


def test_custom_attention_masks_require_full_attention_layers():
    ids = torch.tensor([[1, 7, 12, 3]])
    mask = torch.ones(1, 1, 4, 4, dtype=torch.bool).tril()
    mask[..., 2:, :2] = False
    model = tiny_model()
    with torch.inference_mode(), pytest.raises(ValueError, match="Lightning.*2D"):
        model(ids, attention_mask=mask, use_cache=False)

    full_attention = tiny_model(mixer_types=["minicpm4"], attn_implementation="eager")
    with torch.inference_mode():
        output = full_attention(ids, attention_mask=mask, use_cache=False).logits
        isolated = full_attention(ids[:, 2:], use_cache=False).logits
    torch.testing.assert_close(output[:, 2:], isolated, atol=3e-5, rtol=3e-5)


@pytest.mark.parametrize("mask_includes_prefix", [True, False])
def test_lightning_cache_skips_a_masked_single_token(mask_includes_prefix):
    model = tiny_model(attn_implementation="sdpa")
    ids = torch.tensor([[1, 7, 12, 3, 9], [4, 6, 8, 10, 11]])
    mask = torch.tensor([[1, 1, 1, 0, 1], [1, 1, 1, 1, 1]])
    with torch.inference_mode():
        expected = model(ids, attention_mask=mask, use_cache=False).logits[:, -1:]
        cache = model(ids[:, :3], use_cache=True).cache
        state_before = cache.get_recurrent_state(1).clone()
        step_mask = mask[:, :4] if mask_includes_prefix else mask[:, 3:4]
        model(ids[:, 3:4], attention_mask=step_mask, cache=cache)
        state_after = cache.get_recurrent_state(1)
        torch.testing.assert_close(state_after[0], state_before[0], atol=0, rtol=0)
        assert not torch.equal(state_after[1], state_before[1])
        output = model(ids[:, -1:], attention_mask=mask, cache=cache)

    torch.testing.assert_close(output.logits, expected, atol=3e-5, rtol=3e-5)


def test_sparse_prefill_avoids_a_batch_wide_dense_mask(monkeypatch):
    model = tiny_model(
        attn_implementation="eager",
        sparse_config={"kernel_size": 4, "kernel_stride": 2, "block_size": 4,
                       "window_size": 4, "topk": 2, "dense_len": 8},
    )
    ids = torch.arange(1, 25).expand(2, -1)
    mask = torch.tensor([[1] * 24, [1] * 6 + [0] * 18])
    with torch.inference_mode():
        expected_long = model(ids[:1], use_cache=False).logits
        expected_short = model(ids[1:, :6], use_cache=False).logits

    create_causal_mask = modeling_minicpm_sala.create_causal_mask
    dense_shapes = []

    def record_causal_mask(*args, **kwargs):
        mask = create_causal_mask(*args, **kwargs)
        if mask is not None:
            dense_shapes.append(mask.shape)
        return mask

    monkeypatch.setattr(modeling_minicpm_sala, "create_causal_mask", record_causal_mask)
    with torch.inference_mode():
        output = model(ids, attention_mask=mask, use_cache=False).logits

    torch.testing.assert_close(output[:1], expected_long, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(output[1:, :6], expected_short, atol=3e-5, rtol=3e-5)
    assert dense_shapes == []


def test_sparse_cache_owns_only_its_uncompressed_tails():
    model = tiny_model(
        sparse_config={"kernel_size": 4, "kernel_stride": 2, "block_size": 4,
                       "window_size": 4, "topk": 2, "dense_len": 8},
    )
    ids = torch.arange(1, 24)[None]
    mask = torch.tensor([[0, 0] + [1] * 21])
    with torch.inference_mode():
        layer = model(ids, attention_mask=mask, use_cache=True).cache.layers[0]

    keys = layer.keys[0, :, 2:, :]
    for chunks, tail, kernel_size, stride in (
        (layer.compressed_k1[0], layer.buffer_k1[0], 4, 2),
        (layer.compressed_k2[0], layer.buffer_k2[0], 16, 8),
    ):
        means = [
            keys[:, start : start + kernel_size].mean(dim=1)
            for start in range(0, keys.size(1) - kernel_size + 1, stride)
        ]
        torch.testing.assert_close(chunks, torch.stack(means, dim=1))
        torch.testing.assert_close(tail, keys[:, len(means) * stride :])
        assert tail.untyped_storage().nbytes() == tail.nbytes


@pytest.mark.parametrize("sparse", [False, True])
def test_cache_continuation_matches_full_forward(sparse):
    sparse_config = (
        {
            "kernel_size": 4,
            "kernel_stride": 2,
            "init_blocks": 1,
            "block_size": 4,
            "window_size": 4,
            "topk": 3,
            "dense_len": 8,
        }
        if sparse
        else None
    )
    model = tiny_model(sparse_config=sparse_config)
    prefix = torch.tensor(
        [
            [1, 7, 12, 3, 9, 5, 8, 4, 6, 2, 10, 13, 14, 15, 16, 17, 18, 19, 20, 21],
            [2, 4, 8, 6, 0, 11, 1, 3, 7, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
        ]
    )
    token = torch.tensor([[11], [9]])
    with torch.inference_mode():
        first = model(prefix, use_cache=True)
        assert first.past_key_values.get_seq_length() == 20
        continued = model(
            token,
            attention_mask=torch.ones(2, 21, dtype=torch.long),
            cache=first.past_key_values,
            use_cache=True,
        )
        full = model(torch.cat((prefix, token), dim=1), use_cache=False)
    assert continued.past_key_values.get_seq_length() == 21
    assert torch.allclose(continued.logits, full.logits[:, -1:], atol=3e-5, rtol=3e-5)
    if sparse:
        # The selector must actually differ from dense attention once blocks
        # can be omitted.
        dense_model = tiny_model(seed=271)
        dense_model.load_state_dict(model.state_dict())
        with torch.inference_mode():
            dense_logits = dense_model(torch.cat((prefix, token), dim=1), use_cache=False).logits
        assert not torch.allclose(full.logits, dense_logits, atol=1e-6)


@pytest.mark.parametrize("left", [True, False])
def test_padding_does_not_change_valid_outputs(left):
    model = tiny_model()
    sequence = torch.tensor([1, 7, 12, 3, 9, 5, 8, 4])
    pad = torch.zeros(2, dtype=torch.long)
    if left:
        padded = torch.cat((pad, sequence))[None]
        mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1, 1, 1]])
        valid = slice(2, None)
    else:
        padded = torch.cat((sequence, pad))[None]
        mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1, 0, 0]])
        valid = slice(0, 8)
    with torch.inference_mode():
        reference = model(sequence[None], use_cache=False).logits
        if left:
            # The released decoder defaults position_ids to arange(past, past+seq).
            # Left padding shifts the valid tokens' positions; generation supplies
            # mask-derived positions to compensate.
            position_ids = mask.long().cumsum(-1) - 1
            position_ids = position_ids.masked_fill(mask == 0, 0)
            output = model(
                padded,
                attention_mask=mask,
                position_ids=position_ids,
                use_cache=False,
            ).logits
        else:
            output = model(padded, attention_mask=mask, use_cache=False).logits
    assert torch.allclose(output[:, valid], reference, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("left", [True, False])
def test_sparse_padding_does_not_change_valid_outputs(left):
    sparse_config = {
        "kernel_size": 4,
        "kernel_stride": 2,
        "init_blocks": 1,
        "block_size": 4,
        "window_size": 4,
        "topk": 3,
        "dense_len": 8,
    }
    model = tiny_model(sparse_config=sparse_config)
    sequence = torch.tensor([1, 7, 12, 3, 9, 5, 8, 4])
    pad = torch.zeros(2, dtype=torch.long)
    if left:
        padded = torch.cat((pad, sequence))[None]
        mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1, 1, 1]])
        valid = slice(2, None)
        position_ids = mask.long().cumsum(-1) - 1
        position_ids = position_ids.masked_fill(mask == 0, 0)
    else:
        padded = torch.cat((sequence, pad))[None]
        mask = torch.tensor([[1] * 8 + [0] * 2])
        valid = slice(0, 8)
        position_ids = None
    with torch.inference_mode():
        reference = model(sequence[None], use_cache=False).logits
        output = model(
            padded,
            attention_mask=mask,
            position_ids=position_ids,
            use_cache=False,
        ).logits
    assert torch.allclose(output[:, valid], reference, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("sparse", [False, True])
def test_chunked_prefill_with_cache_matches_full_forward(sparse):
    sparse_config = (
        {
            "kernel_size": 4,
            "kernel_stride": 2,
            "init_blocks": 1,
            "block_size": 4,
            "window_size": 4,
            "topk": 3,
            "dense_len": 8,
        }
        if sparse
        else None
    )
    model = tiny_model(sparse_config=sparse_config)
    ids = torch.tensor(
        [
            [1, 7, 12, 3, 9, 5, 8, 4, 6, 2, 10, 13, 14, 15, 16, 17, 18, 19, 20, 21],
            [2, 4, 8, 6, 0, 11, 1, 3, 7, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
        ]
    )
    with torch.inference_mode():
        first = model(ids[:, :10], use_cache=True)
        continued = model(
            ids[:, 10:],
            attention_mask=torch.ones(2, 20, dtype=torch.long),
            cache=first.past_key_values,
            use_cache=True,
        )
        full = model(ids, use_cache=False)
    assert torch.allclose(continued.logits, full.logits[:, 10:], atol=3e-5, rtol=3e-5)


def test_decode_crosses_sparse_threshold_and_initializes_compressed_state():
    sparse_config = {
        "kernel_size": 4,
        "kernel_stride": 2,
        "init_blocks": 1,
        "block_size": 4,
        "window_size": 4,
        "topk": 3,
        "dense_len": 8,
    }
    model = tiny_model(sparse_config=sparse_config)
    prefix = torch.tensor([[1, 7, 12, 3, 9, 5, 8]])
    token = torch.tensor([[4]])
    with torch.inference_mode():
        first = model(prefix, use_cache=True)
        for layer_idx, mixer in enumerate(model.config.mixer_types):
            layer = first.past_key_values.layers[layer_idx]
            if mixer == "minicpm4":
                assert layer.compressed_k1 == [None]
            else:
                assert layer.get_seq_length() == 7
        continued = model(
            token,
            attention_mask=torch.ones(1, 8, dtype=torch.long),
            cache=first.past_key_values,
            use_cache=True,
        )
        full = model(torch.cat((prefix, token), dim=1), use_cache=False)
    assert torch.allclose(continued.logits, full.logits[:, -1:], atol=3e-5, rtol=3e-5)
    for layer_idx, mixer in enumerate(model.config.mixer_types):
        if mixer != "minicpm4":
            continue
        layer = first.past_key_values.layers[layer_idx]
        keys = layer.keys[0]
        expected_k1 = _compressed_keys(keys, sparse_config["kernel_size"], sparse_config["kernel_stride"])
        expected_k2 = _compressed_keys(
            keys, sparse_config["kernel_size"] * 4, sparse_config["kernel_stride"] * 4
        )
        torch.testing.assert_close(layer.compressed_k1[0], expected_k1)
        torch.testing.assert_close(layer.compressed_k2[0], expected_k2)


@pytest.mark.parametrize("reset_in_inference_mode", [True, False])
def test_cache_reset_allows_a_different_batch_size(reset_in_inference_mode):
    model = tiny_model(
        sparse_config={"kernel_size": 4, "kernel_stride": 2, "block_size": 4, "window_size": 4, "topk": 3, "dense_len": 8}
    )
    ids = torch.tensor([[1, 7, 12]])
    with torch.inference_mode():
        cache = model(torch.arange(20).reshape(2, 10), use_cache=True).cache
        assert cache.layers[0].compressed_k1[0] is not None
        assert cache.get_recurrent_state(1).size(0) == 2

    with torch.inference_mode(reset_in_inference_mode):
        cache.reset()
        assert all(layer.get_seq_length() == 0 for layer in cache.layers)
        assert cache.layers[0].compressed_k1 == []
        assert cache.get_recurrent_state(1) is None
        cache.reorder_cache(torch.tensor([0]))
        cache.reset()

    with torch.inference_mode():
        expected = model(ids, use_cache=False).logits
        model(ids[:, :2], cache=cache)
        actual = model(ids[:, 2:], cache=cache).logits
    torch.testing.assert_close(actual, expected[:, -1:], atol=3e-5, rtol=3e-5)
    assert cache.get_recurrent_state(1).size(0) == 1


def test_cache_batch_operations_and_crop_rejection():
    sparse_config = {
        "kernel_size": 4,
        "kernel_stride": 2,
        "init_blocks": 1,
        "block_size": 4,
        "window_size": 4,
        "topk": 3,
        "dense_len": 8,
    }
    model = tiny_model(sparse_config=sparse_config)
    ids = torch.tensor(
        [
            [1, 7, 12, 3, 9, 5, 8, 4, 6, 2],
            [2, 4, 8, 6, 0, 11, 1, 3, 7, 10],
        ]
    )
    with torch.inference_mode():
        outputs = model(ids, use_cache=True)
    cache = outputs.past_key_values
    assert cache.get_seq_length() == 10
    assert {layer.get_seq_length() for layer in cache.layers} == {10}
    full_idx = next(
        i for i, mixer in enumerate(model.config.mixer_types) if mixer == "minicpm4"
    )
    linear_idx = next(
        i for i, mixer in enumerate(model.config.mixer_types) if mixer != "minicpm4"
    )
    full_before = cache.layers[full_idx].compressed_k1[0].clone()
    linear_before = cache.layers[linear_idx].recurrent_states[0].clone()

    cache.batch_repeat_interleave(2)
    assert cache.layers[full_idx].keys.size(0) == 4
    assert len(cache.layers[full_idx].compressed_k1) == 4
    assert cache.layers[linear_idx].recurrent_states[0].size(0) == 4

    cache.batch_select_indices(torch.tensor([0, 2]))
    assert cache.layers[full_idx].keys.size(0) == 2
    assert len(cache.layers[full_idx].compressed_k1) == 2
    torch.testing.assert_close(cache.layers[full_idx].compressed_k1[0], full_before)
    assert cache.layers[linear_idx].recurrent_states[0].size(0) == 2

    cache.reorder_cache(torch.tensor([1, 0]))
    assert cache.layers[full_idx].keys.size(0) == 2
    torch.testing.assert_close(cache.layers[linear_idx].recurrent_states[0][1], linear_before[0])

    length = cache.get_seq_length()
    with pytest.raises(NotImplementedError, match="cannot be cropped"):
        cache.crop(1)
    assert cache.get_seq_length() == length
    cache.crop(0)
    assert cache.get_seq_length() == length


def _oracle_sparse_selection_and_attention(query, key, value, query_positions, sparse, scale):
    q_heads, seq, dim = query.shape
    kv_heads = key.size(0)
    groups = q_heads // kv_heads
    kernel, stride = sparse.kernel_size, sparse.kernel_stride
    coarse_kernel, coarse_stride = kernel * 4, stride * 4
    block_size = sparse.block_size
    pool_stride = block_size // stride
    pool_kernel = pool_stride + 1
    block_count = (seq + block_size - 1) // block_size
    def _compress(window, step):
        count = (seq - window) // step + 1 if seq >= window else 0
        result = torch.empty(kv_heads, count, dim, dtype=torch.float32)
        for head in range(kv_heads):
            for chunk in range(count):
                start = chunk * step
                result[head, chunk] = key[head, start : start + window].float().mean(0)
        return result

    k1 = _compress(kernel, stride)
    k2 = _compress(coarse_kernel, coarse_stride)
    chunk_count = k1.size(1)
    coarse_count = k2.size(1)

    output = torch.zeros(q_heads, seq, dim, dtype=torch.float64)
    local_blocks = sparse.window_size // block_size
    for kv_head in range(kv_heads):
        group_heads = list(range(kv_head * groups, (kv_head + 1) * groups))
        for qpos in range(seq):
            allowed_fine = [
                chunk
                for chunk in range(chunk_count)
                if chunk * stride + kernel - 1 <= query_positions[qpos].item()
            ]
            allowed_coarse = [
                chunk
                for chunk in range(coarse_count)
                if chunk * coarse_stride + coarse_kernel - 1
                <= query_positions[qpos].item()
            ]
            group_probs = torch.zeros(chunk_count, dtype=torch.float32)
            if not allowed_coarse:
                group_probs = group_probs.to(torch.bfloat16).float()
            else:
                qpos_f = int(query_positions[qpos].item())
                for head in group_heads:
                    qv = query[head, qpos_f].float()
                    coarse_scores = torch.stack(
                        [
                            (qv * k2[kv_head, chunk]).sum() * scale
                            for chunk in allowed_coarse
                        ]
                    )
                    coarse_max = coarse_scores.max()
                    coarse_sum = torch.exp(coarse_scores - coarse_max).sum()
                    probs = torch.zeros(chunk_count, dtype=torch.float32)
                    for chunk in allowed_fine:
                        fine_score = (qv * k1[kv_head, chunk]).sum() * scale
                        probs[chunk] = torch.exp(fine_score - coarse_max) / coarse_sum
                    group_probs += probs
                group_probs = group_probs.to(torch.bfloat16).float()
            query_block = int(query_positions[qpos].item()) // block_size
            scores = []
            for block in range(block_count):
                forced = block < sparse.init_blocks or (
                    query_block >= block and query_block <= block + local_blocks
                )
                if forced:
                    scores.append(float("inf"))
                else:
                    lo = max(0, block * pool_stride - 1)
                    hi = min(chunk_count, block * pool_stride - 1 + pool_kernel)
                    scores.append(
                        float(group_probs[lo:hi].max()) if hi > lo else float("-inf")
                    )
            take = min(sparse.topk + local_blocks, block_count)
            order = sorted(range(block_count), key=lambda i: (-scores[i], i))[:take]
            selected = sorted(order)
            selected = [block if block <= query_block else -1 for block in selected]
            token_indices = []
            for block in selected:
                if block < 0:
                    continue
                for offset in range(block_size):
                    position = block * block_size + offset
                    if position < seq and position <= int(query_positions[qpos].item()):
                        token_indices.append(position)
            for head in group_heads:
                if not token_indices:
                    continue
                indices = torch.tensor(token_indices, dtype=torch.long)
                logits = (query[head, qpos].double() * key[kv_head, indices].double()).sum(-1) * scale
                weights = logits.softmax(0)
                output[head, qpos] = (weights[:, None] * value[kv_head, indices].double()).sum(0)
    return output


def test_sparse_selection_and_attention_match_independent_oracle():
    torch.manual_seed(41)
    seq, dim, q_heads, kv_heads = 24, 8, 4, 2
    query = torch.randn(q_heads, seq, dim)
    key = torch.randn(kv_heads, seq, dim)
    value = torch.randn(kv_heads, seq, dim)
    sparse = MiniCPMSALASparseConfig(
        kernel_size=4,
        kernel_stride=2,
        init_blocks=1,
        block_size=4,
        window_size=4,
        topk=3,
        dense_len=8,
    )
    positions = torch.arange(seq)
    scale = dim**-0.5
    actual = sparse_gqa_attention(query, key, value, positions, sparse, scale)
    expected = _oracle_sparse_selection_and_attention(
        query, key, value, positions, sparse, scale
    )
    assert torch.allclose(actual.double(), expected, atol=2e-5, rtol=2e-5), (
        actual.double() - expected
    ).abs().max()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_half_precision_forward_returns_float32_logits(dtype):
    model = tiny_model().to(dtype)
    ids = torch.tensor([[1, 7, 9, 4, 12]])
    with torch.inference_mode():
        logits = model(ids, use_cache=False).logits
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()


def test_generation_with_recurrent_cache_matches_manual_greedy_loop():
    model = tiny_model()
    prompt = torch.tensor([[1, 7, 12, 3, 9]])
    with torch.inference_mode():
        generated = model.generate(
            prompt,
            attention_mask=torch.ones_like(prompt),
            max_new_tokens=3,
            do_sample=False,
            eos_token_id=None,
            pad_token_id=0,
        )
        manual = prompt.clone()
        for _ in range(3):
            next_token = model(manual, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)
            manual = torch.cat((manual, next_token), dim=1)
    assert torch.equal(generated, manual)


@pytest.mark.parametrize(
    "mixer_types",
    [
        ["minicpm4", "lightning-attn", "minicpm4", "lightning-attn"],
        ["lightning-attn", "minicpm4", "lightning-attn", "minicpm4"],
    ],
)
@pytest.mark.parametrize("drop_captured_mask", [False, True], ids=["captured-mask", "dropped-mask"])
def test_calibration_capture_and_replay_match_native_for_padded_rows(
    mixer_types, drop_captured_mask
):
    from tests.test_layer_type_replay import _capture_and_replay, _native_forward

    model = tiny_model(mixer_types=mixer_types, attention_bias=True)
    input_ids = torch.tensor([[1, 7, 12, 3, 9, 5], [2, 4, 8, 6, 9, 5]])
    attention_mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]])

    native, outputs = _native_forward(model, input_ids, attention_mask)
    replayed, hidden = _capture_and_replay(
        model,
        MiniCPMSALAQModel,
        input_ids,
        attention_mask,
        drop_captured_mask=drop_captured_mask,
    )

    last_native = outputs[-1]
    last_native = last_native[0] if isinstance(last_native, tuple) else last_native
    torch.testing.assert_close(hidden, last_native, rtol=0, atol=0)

    for index, layer in enumerate(model.model.layers):
        layer_type = layer.layer_type
        native_mask = native[index]["attention_mask"]
        replay_mask = replayed[index].get("attention_mask")
        if layer_type == "linear_attention":
            # The port consumes the raw 2-D mask as a boolean padding mask.
            assert (native_mask is None) == (replay_mask is None)
            if native_mask is not None:
                assert torch.equal(native_mask.bool(), replay_mask.bool())
        else:
            assert (native_mask is None) == (replay_mask is None)
            if native_mask is not None:
                assert torch.equal(native_mask, replay_mask)

        native_pe = native[index]["position_embeddings"]
        replay_pe = replayed[index].get("position_embeddings")
        assert native_pe is not None and replay_pe is not None
        for native_component, replay_component in zip(native_pe, replay_pe):
            assert torch.equal(native_component, replay_component)


def _write_tiny_source(path, *, mixer_types=None):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    overrides = {} if mixer_types is None else {"mixer_types": mixer_types}
    tiny_model(**overrides).save_pretrained(path)

    vocab = {"[PAD]": 0, "[BOS]": 1, "[EOS]": 2, "[UNK]": 3}
    vocab.update({f"t{i}": i for i in range(4, 64)})
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="[PAD]",
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
    ).save_pretrained(path)


@pytest.mark.parametrize("recipe", ["gptq", "awq"])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(),
                reason="requires CUDA or ROCm",
            ),
        ),
    ],
)
def test_tiny_quantization_capture_save_reload_forward_and_generate(
    tmp_path, recipe, device
):
    from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
    from gptqmodel.nn_modules.qlinear import BaseQuantLinear
    from gptqmodel.nn_modules.qlinear.torch import TorchLinear
    from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
    from gptqmodel.quantization.config import AWQConfig, GPTQConfig

    mixer_types = ["minicpm4", "lightning-attn", "minicpm4", "lightning-attn"]
    source = tmp_path / "source"
    _write_tiny_source(source, mixer_types=mixer_types)

    if recipe == "gptq":
        qcfg = GPTQConfig(
            device=device, bits=4, group_size=16, fallback=None, offload_to_disk=False
        )
        expected_type = TorchLinear
    else:
        qcfg = AWQConfig(
            device=device, bits=4, group_size=16, fallback=None, offload_to_disk=False
        )
        expected_type = AwqTorchLinear

    wrapper = GPTQModel.load(
        str(source),
        quantize_config=qcfg,
        backend=BACKEND.TORCH,
        dtype=torch.float16,
        attn_implementation="eager",
    )
    dense_state = {
        name: value.detach().clone() for name, value in wrapper.model.state_dict().items()
    }

    rows = [
        {
            "input_ids": torch.tensor([[1, 7, 12, 3, 9, 5]]),
            "attention_mask": torch.ones(1, 6, dtype=torch.long),
        },
        {
            "input_ids": torch.tensor([[2, 4, 8, 6]]),
            "attention_mask": torch.ones(1, 4, dtype=torch.long),
        },
        {
            "input_ids": torch.tensor([[3, 9, 5, 8, 4, 6, 2]]),
            "attention_mask": torch.ones(1, 7, dtype=torch.long),
        },
        {
            "input_ids": torch.tensor([[7, 1, 9, 5]]),
            "attention_mask": torch.ones(1, 4, dtype=torch.long),
        },
    ]
    wrapper.quantize(
        CalibrationConfig(dataset=rows, batch_size=2, min_length=1),
        backend=BACKEND.TORCH,
    )

    expected_names = {
        f"model.layers.{layer}.{suffix}"
        for layer in range(4)
        for suffix in (
            "self_attn.q",
            "self_attn.k",
            "self_attn.v",
            "self_attn.gate",
            "self_attn.out",
            "mlp.gate",
            "mlp.up",
            "mlp.down",
        )
    }
    packed = {
        name: module
        for name, module in wrapper.model.named_modules()
        if isinstance(module, BaseQuantLinear)
    }
    assert set(packed) == expected_names
    assert len(packed) == 32
    assert all(type(module) is expected_type for module in packed.values())

    excluded = {
        "model.token_embedding",
        "model.final_layernorm",
        "lm_head",
        *(
            f"model.layers.{layer}.{suffix}"
            for layer in range(4)
            for suffix in ("input_layernorm", "post_attention_layernorm")
        ),
        *(
            f"model.layers.{layer}.self_attn.{suffix}"
            for layer, mixer in enumerate(mixer_types)
            if mixer == "lightning-attn"
            for suffix in ("q_norm", "k_norm", "o_norm")
        ),
    }
    for name in excluded:
        assert not isinstance(wrapper.model.get_submodule(name), BaseQuantLinear), name

    quantized_state = wrapper.model.state_dict()
    for name, value in dense_state.items():
        if any(name.startswith(f"{packed_name}.") for packed_name in packed):
            continue
        if name in quantized_state:
            torch.testing.assert_close(quantized_state[name], value, rtol=0, atol=0)

    wrapper.model.to(device)
    assert next(wrapper.model.parameters()).device == torch.device(device)
    ids = torch.tensor([[1, 7, 12, 3, 9, 5]], device=device)
    attention_mask = torch.tensor([[1, 1, 1, 1, 0, 0]], device=device)
    with torch.inference_mode():
        expected = wrapper.model(
            ids, attention_mask=attention_mask, use_cache=False
        ).logits
        assert torch.isfinite(expected).all()
        generated = wrapper.model.generate(
            ids,
            attention_mask=attention_mask,
            max_new_tokens=2,
            do_sample=False,
            eos_token_id=None,
            pad_token_id=0,
        )
    assert generated.shape == (1, ids.shape[1] + 2)

    destination = tmp_path / "quantized"
    wrapper.save(str(destination))
    assert list(destination.glob("*.safetensors"))
    assert not list(destination.glob("*.bin"))
    assert not list(destination.glob("*.pt"))

    restored = GPTQModel.load(
        str(destination),
        backend=BACKEND.TORCH,
        device=device,
        dtype=torch.float16,
        attn_implementation="eager",
    )
    assert type(restored.model) is MiniCPMSALAForCausalLM
    assert next(restored.model.parameters()).device == torch.device(device)
    restored_packed = {
        name: module
        for name, module in restored.model.named_modules()
        if isinstance(module, BaseQuantLinear)
    }
    assert set(restored_packed) == set(packed)
    assert all(type(module) is expected_type for module in restored_packed.values())
    assert restored.model.state_dict().keys() == wrapper.model.state_dict().keys()
    for name, value in wrapper.model.state_dict().items():
        torch.testing.assert_close(restored.model.state_dict()[name], value, rtol=0, atol=0)
    with torch.inference_mode():
        actual = restored.model(
            ids, attention_mask=attention_mask, use_cache=False
        ).logits
        regenerated = restored.model.generate(
            ids,
            attention_mask=attention_mask,
            max_new_tokens=2,
            do_sample=False,
            eos_token_id=None,
            pad_token_id=0,
        )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(regenerated, generated)


def test_released_checkpoint_inventory_matches_pinned_digest():
    config = MiniCPMSALAConfig.from_pretrained(RELEASED_CONFIG)
    with torch.device("meta"):
        model = MiniCPMSALAForCausalLM(config)
    mapping = MiniCPMSALAQModel.resolve_hf_conversion_map_reversed(model)
    from gptqmodel.weight_loader.translate import CheckpointTranslator

    shapes = {
        CheckpointTranslator.convert_hf_checkpoint_key(name, mapping): list(tensor.shape)
        for name, tensor in model.state_dict().items()
    }
    digest = hashlib.sha256(
        json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert len(shapes) == 395
    assert sum(math.prod(shape) for shape in shapes.values()) == 9_477_203_968
    assert digest == RELEASED_DIGEST
    assert shapes["model.embed_tokens.weight"] == [73448, 4096]
    assert shapes["model.layers.1.self_attn.z_proj.weight"] == [4096, 4096]
    assert shapes["model.layers.1.self_attn.q_norm.weight"] == [128]
    assert shapes["model.norm.weight"] == [4096]
