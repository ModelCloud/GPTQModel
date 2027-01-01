# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Exercise source FP8 grids, mixed-width GQA, learned sinks, and paged decoding."""

import json

import pytest
import torch
from datashoal import SafeTensors
from safetensors.torch import load_file

from tests.test_standalone_llama import _worker


@torch.inference_mode()
def test_inherited_head_split_with_custom_attention_constructor():
    from gptqmodel_torch.bailing import _BailingAttn

    config = {"hidden_size": 32, "use_qkv_bias": False, "use_bias": False, "use_qk_norm": False}
    attn = _BailingAttn(config, index=0, heads=4, kv_heads=2, head_dim=8, group=None)
    projections = attn.project_heads(torch.zeros(1, 3, 32))
    assert [tensor.shape for tensor in projections] == [(1, 4, 3, 8), (1, 2, 3, 8), (1, 2, 3, 8)]


@pytest.fixture(scope="module", params=[
    (family, mode) for family in ("mimo_v2_flash", "mimo_v2")
    for mode in ("convert", "convert_gptq_v2", "calibrate_gptq_v2")
])
def packed_mimo(request, tmp_path_factory):
    family, mode = request.param
    fused = family == "mimo_v2"
    source = tmp_path_factory.mktemp(f"{family}-{mode}")
    config = {
        "model_type": family, "architectures": ["MiMoV2ForCausalLM" if fused else "MiMoV2FlashForCausalLM"],
        "num_hidden_layers": 2, "vocab_size": 96, "hidden_size": 64, "intermediate_size": 96,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "v_head_dim": 8,
        "swa_num_attention_heads": 4, "swa_num_key_value_heads": 4, "swa_head_dim": 12, "swa_v_head_dim": 16,
        "hybrid_layer_pattern": [0, 1], "moe_layer_freq": [0, 1], "sliding_window_size": 4,
        "partial_rotary_factor": 0.5, "rope_theta": 5_000_000, "swa_rope_theta": 10_000,
        "n_routed_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 64,
        "max_position_embeddings": 128, "dtype": "bfloat16", "routed_scaling_factor": 1.2,
        "quantization_config": {
            "quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic", "weight_block_size": [12, 16],
        },
    }
    if fused:
        config["attention_projection_layout"] = "fused_qkv"
    rng = torch.Generator().manual_seed(1701)

    def dense(*shape):
        return (torch.randn(shape, generator=rng) * 0.08).bfloat16()

    fmt = torch.float8_e4m3fn
    tensors = {
        "model.embed_tokens.weight": dense(96, 64), "lm_head.weight": dense(96, 64),
        "model.norm.weight": torch.ones(64, dtype=torch.bfloat16),
        "model.mtp.layers.0.self_attn.k_proj.weight": torch.ones(16, 16).to(fmt),
    }

    def projection(name, rows, cols, *, row_segment=None):
        sections = 1 if row_segment is None else rows // row_segment
        row_blocks = ((rows // sections + 11) // 12) * sections
        tensors[name + ".weight"] = torch.randint(-7, 8, (rows, cols), generator=rng).to(fmt)
        scale = torch.linspace(0.008, 0.03, row_blocks * (cols // 16)).reshape(row_blocks, -1)
        tensors[name + ".weight_scale_inv"] = scale

    canonical = {}
    for i, (q_rows, k_rows, v_rows, out_width) in enumerate(((64, 32, 16, 32), (48, 48, 64, 64))):
        layer = f"model.layers.{i}"
        tensors[layer + ".input_layernorm.weight"] = torch.ones(64, dtype=torch.bfloat16)
        tensors[layer + ".post_attn_layernorm.weight"] = torch.ones(64, dtype=torch.bfloat16)
        attn = layer + ".self_attn"
        if fused:
            name = attn + ".qkv_proj"
            rank_widths = (q_rows // 2, k_rows // 2, v_rows // 2)
            rank_rows = sum(rank_widths)
            projection(name, 2 * rank_rows, 64, row_segment=rank_rows)
            weights = tensors[name + ".weight"].float().chunk(2)
            scales = tensors[name + ".weight_scale_inv"].chunk(2)
            parts = [
                (weight * scale.repeat_interleave(12, dim=0)[:rank_rows].repeat_interleave(16, dim=1)).split(rank_widths)
                for weight, scale in zip(weights, scales)
            ]
            canonical[attn + ".fused_qkv"] = torch.cat(
                [part for same_projection in zip(*parts) for part in same_projection]
            ).bfloat16()
        else:
            projection(attn + ".q_proj", q_rows, 64)
            projection(attn + ".k_proj", k_rows, 64, row_segment=16 if i == 0 else None)
            projection(attn + ".v_proj", v_rows, 64)
        tensors[attn + ".o_proj.weight"] = dense(64, out_width)
        if i:
            tensors[attn + ".attention_sink_bias"] = torch.linspace(-2, 2, 4, dtype=torch.bfloat16)
            tensors[layer + ".mlp.gate.weight"] = dense(4, 64).float()
            tensors[layer + ".mlp.gate.e_score_correction_bias"] = torch.tensor([0.1, -0.1, 0.15, 0.0])
        widths = ((layer + ".mlp", 96),) if i == 0 else tuple((layer + f".mlp.experts.{e}", 64) for e in range(4))
        for mlp, inner in widths:
            projection(mlp + ".gate_proj", inner, 64)
            projection(mlp + ".up_proj", inner, 64)
            projection(mlp + ".down_proj", 64, inner)

    (source / "config.json").write_text(json.dumps(config))
    SafeTensors.save(source / "model.safetensors", tensors)
    destination = source / "packed"
    _worker(mode, source, "cpu", destination)
    if canonical and not mode.startswith("calibrate"):
        from gptqmodel_torch.awq_quantize import quantize_awq_weight
        from gptqmodel_torch.gptq import quantize_gptq_weight

        packed = load_file(destination / "model.safetensors")
        for name, weight in canonical.items():
            expected = (
                quantize_awq_weight(weight, group_size=32) if mode == "convert"
                else quantize_gptq_weight(weight, group_size=32, checkpoint_format="gptq_v2")
            )
            for key, value in expected.items():
                torch.testing.assert_close(packed[f"{name}.{key}"], value, atol=0, rtol=0)
    return destination


@pytest.mark.parametrize("encoder", ["vision_config", "audio_config"])
def test_mimo_v2_text_decoder_rejects_encoder_configs(encoder):
    from gptqmodel_torch.mimo_v2 import StandaloneMiMoV2

    with pytest.raises(ValueError, match="without audio or vision encoders"):
        StandaloneMiMoV2({encoder: {}})


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
)])
@torch.inference_mode()
def test_mimo_v2_window_head_layout_and_dispatch(packed_mimo, tmp_path, device):
    from gptqmodel_torch import load_checkpoint

    output_path = tmp_path / "blocked-decode.json"
    _worker("standalone", packed_mimo, device, output_path)
    trace = load_file(output_path.with_suffix(".safetensors"))
    torch.testing.assert_close(trace["logits"], trace["streamed"], atol=2e-3, rtol=2e-3)

    model = load_checkpoint(packed_mimo, device=device, dtype=torch.bfloat16)
    assert model.layer_windows == (None, 5)
    assert model.model.layers[1].mlp.router.weight.dtype == torch.float32
    ids = (torch.arange(19, device=device) * 43 % 96)[None]
    positions = torch.arange(109, 128, device=device)[None]
    before = model(ids, position_ids=positions).logits
    prefix = model(ids[:, :9], position_ids=positions[:, :9], use_cache=True)
    tail = model(ids[:, 9:], position_ids=positions[:, 9:], cache=prefix.cache, use_cache=True)
    torch.testing.assert_close(tail.logits, before[:, 9:], rtol=0, atol=0)
    assert [pair.shape for pair in tail.cache.layers[0]] == [(1, 2, 19, 16), (1, 2, 19, 8)]
    assert [pair.shape for pair in tail.cache.layers[1]] == [(1, 4, 4, 12), (1, 4, 4, 16)]


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
)])
def test_unequal_width_attention_sinks_against_dense_reference(device):
    from gptqmodel_torch.attention import bounded_math_attn

    rng = torch.Generator(device=device).manual_seed(153)
    q = torch.randn((2, 4, 5, 12), device=device, generator=rng).bfloat16()
    k = torch.randn((2, 2, 5, 12), device=device, generator=rng).bfloat16()
    v = torch.randn((2, 2, 5, 8), device=device, generator=rng).bfloat16()
    sinks = torch.tensor([-3.0, 4.0, 1.0, -0.5], device=device)
    scale = 12 ** -0.5
    positions = torch.arange(5, device=device)
    mask = (positions[:, None] - positions).ge(0) & (positions[:, None] - positions).lt(3)
    scores = (q.double() @ k.double().repeat_interleave(2, 1).transpose(-1, -2)) * scale
    scores = scores.masked_fill(~mask, float("-inf"))
    scores = torch.cat((scores, sinks.view(1, 4, 1, 1).expand(2, 4, 5, 1)), dim=-1)
    expected = (scores.softmax(-1)[..., :5] @ v.double().repeat_interleave(2, 1)).bfloat16()
    actual = bounded_math_attn(q, k, v, mask, scale, sinks=sinks)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
)])
@pytest.mark.parametrize("batch,keys", [(0, 3), (1, 0)])
def test_bounded_attention_empty_spans_match_sdpa(device, batch, keys):
    from gptqmodel_torch.attention import bounded_math_attn

    q = torch.ones(batch, 4, 1, 8, device=device, dtype=torch.bfloat16)
    k = q.new_ones(batch, 2, keys, 8)
    v = q.new_ones(batch, 2, keys, 16)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1), scale=0.25,
    )
    actual = bounded_math_attn(q, k, v, None, 0.25)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
