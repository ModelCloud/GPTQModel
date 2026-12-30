# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""ZONOS3-Small sharded weights, context audio, and dual-head inference."""

import hashlib
import json
from pathlib import Path

import pytest
import torch

from gptqmodel.models.ports.runtime import DynamicCache
from gptqmodel.models.ports.zonos3_small.modeling import Zonos3Small, Zonos3SmallConfig
from gptqmodel.utils.safe import safetensors_save_file


def source():
    return json.loads((Path(__file__).parent / "fixtures/ports/zonos3_small/source_config.json").read_text())


def tiny():
    cfg = source()
    cfg.update(audio_stream_eos_id=32, audio_stream_bos_id=33, hidden_size=32, num_hidden_layers=5,
               layer_types=["linear_attention", "full_attention"] * 2 + ["linear_attention"],
               mlp_layer_types=["dense"] + ["sparse"] * 4, num_attention_heads=4, num_key_value_heads=2,
               head_dim=8, intermediate_size=64, moe_latent_size=16, moe_intermediate_size=32,
               num_experts=4, num_experts_per_tok=2, linear_num_key_heads=2, linear_num_value_heads=2,
               linear_key_head_dim=8, linear_value_head_dim=8, num_codebooks=3, codebook_size=32,
               codebook_sizes=[32] * 3, audio_pad_token_id=33, audio_eos_token_id=32, vocab_size=128,
               audio_token_id=127, text_pad_token_id=127, context_audio_token_id=126, audio_start_token_id=125,
               eos_token_id=124, attention_residual_block_size=4, block_attnres_block_size=4)
    cfg["audio_config"].update(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                               audio_latent_size=16)
    cfg["wave_encoder_config"].update(hidden_sizes=[16] * 6, depths=[1] * 6, head_dim=8, latent_size=16)
    return cfg


def test_release_inventory():
    with torch.device("meta"):
        model = Zonos3Small(Zonos3SmallConfig(**source()))
    inventory = {}
    for name, tensor in model.state_dict().items():
        published = name.replace(".post_attn_layernorm.", ".post_attention_layernorm.").replace(".fused_gate_up", ".gate_up")
        if name.startswith("audio.tower.layers."):
            published = published.replace(".input_layernorm.", ".attention_norm.")
            assert model.checkpoint_key(published) == name
        inventory[published] = list(tensor.shape)
    assert len(inventory) == 1105
    assert hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest() == (
        "eaca62bc76703b3da94eda507801d38abea7589dd74984ed6936dd72d4e2645e"
    )


@torch.no_grad()
def test_shards_and_cached_generation(tmp_path):
    cfg = tiny()
    model = Zonos3Small(Zonos3SmallConfig(**cfg)).eval()
    state = model.state_dict()
    state["model.refcomp_transformer.layers.0.attention_norm.weight"] = state.pop("audio.tower.layers.0.input_layernorm.weight")
    state["text_lm_head.weight"] = state.pop("lm_head.weight")
    state["lm_head.weight"] = state.pop("audio_lm_head.weight")
    state["model.embeddings.embed_tokens.weight"] = state.pop("token_embedding.weight")
    state["model.refcomp_transformer.layers.0.w13.weight"] = torch.cat(
        state.pop("audio.tower.layers.0.fused_gate_up.weight").chunk(2)[::-1]
    )
    qkv = state.pop("audio.tower.layers.0.fused_qkv.weight")
    q, k, v = qkv.chunk(3)
    state["model.refcomp_transformer.layers.0.wqkv.weight"] = torch.cat(
        [t.view(-1, 2, 4, 16).transpose(1, 2).reshape_as(t) for t in (q, k)] + [v]
    )
    names = {}
    for i in range(2):
        name = f"model-{i}.safetensors"
        shard = {k: state[k] for k in list(state)[i::2]}
        names.update(dict.fromkeys(shard, name))
        safetensors_save_file(shard, str(tmp_path / name))
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": names}))
    loaded = Zonos3Small.load(tmp_path)
    for key, weight in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[key], weight)
    ids = torch.tensor([[2, 7, 125]])
    frames = loaded.generate_frames(ids, max_new_tokens=3)
    assert frames[0, 0, 1:].tolist() == [33, 33]
    assert frames[0, 1, 2] == 33
    cache = DynamicCache(config=loaded.config)
    loaded(ids[:, :-1], cache=cache)
    cached = loaded(ids[:, -1:], cache=cache)
    expected = model(ids)
    for full, step in zip(expected, cached):
        torch.testing.assert_close(full[:, -1:], step, atol=1e-5, rtol=1e-4)
    with pytest.raises(ValueError, match="Missing waveform"):
        loaded(torch.tensor([[126]]))


@torch.no_grad()
def test_reference_dual_heads():
    ref = pytest.importorskip("transformers.models.zonos3_small")
    oracle = ref.Zonos3SmallForConditionalGeneration(ref.Zonos3SmallConfig(**tiny())).eval()
    local = Zonos3Small(Zonos3SmallConfig(**tiny())).eval()
    oracle.model.attention_residual_queries.normal_(std=0.15)
    state = local.state_dict()
    for key, tensor in oracle.state_dict().items():
        if key.startswith(("model.audio_tower.", "model.wave_encoder.", "model.audio_projector.")):
            continue
        key = key.replace("model.attention_residual_queries", "model.depth_queries")
        name = local.checkpoint_key(key) if key.startswith("model.") else key
        if name.endswith(("self_attn.q.weight", "self_attn.k.weight")):
            tensor = tensor.unflatten(0, (-1, 2, 4)).transpose(1, 2).reshape_as(tensor)
        state[name] = tensor
    local.load_state_dict(state)
    ids = torch.tensor([[2, 4, 8, 125, 127, 127]])
    codes = torch.tensor([[[1, 2, 3], [4, 5, 6]]])
    expected = oracle(input_ids=ids, audio_input_ids=codes[:, :, :2],
                      audio_input_ids_mask=torch.ones(1, 2, dtype=torch.bool), use_cache=False)
    actual = local(ids, codes)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.audio_logits, expected.audio_logits)


@torch.no_grad()
def test_context_projection():
    model = Zonos3Small(Zonos3SmallConfig(**tiny())).eval()
    audio = torch.randn(1, 2940 * 9)
    features = model.audio(audio, 4)
    assert features.shape == (3, 32)
    assert torch.isfinite(features).all()
    ids = torch.tensor([[2, 126, 126, 126, 7]])
    assert model.generate_text(ids, max_new_tokens=2, audio_values=audio).size(1) in (1, 2)
    with pytest.raises(ValueError, match="placeholder"):
        model(ids, audio_values=audio, audio_latents_stride=2)


@torch.no_grad()
def test_wave_attention_lookahead_across_chunks():
    model = Zonos3Small(Zonos3SmallConfig(**tiny())).eval()
    attn = model.audio.wave_encoder.stages[0].layers[0].self_attn
    attn.window = 6
    for projection in (attn.q, attn.k):
        projection.weight.zero_()
    for projection in (attn.v, attn.out):
        torch.nn.init.eye_(projection.weight)
    x = torch.arange(16, dtype=torch.float32)[None, :, None].expand(1, 16, 16)
    actual = attn(x)
    # Uniform scores make the attention output the average of the visible frames.
    expected = torch.stack([x[:, max(i - 5, 0):i + 5].mean(1) for i in range(16)], dim=1)
    torch.testing.assert_close(actual, expected)
