# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Zonos3 Mini speech-token inference with delayed acoustic streams."""

import hashlib
import json
from pathlib import Path

import pytest
import torch

from gptqmodel.models.ports.runtime import DynamicCache
from gptqmodel.models.ports.zonos3_mini.modeling import Zonos3Mini, Zonos3MiniConfig
from gptqmodel.utils.safe import safetensors_save_file


def source():
    return json.loads((Path(__file__).parent / "fixtures/ports/zonos3_mini/source_config.json").read_text())


def tiny():
    cfg = source()
    cfg.update(hidden_size=32, num_hidden_layers=2, layer_types=["linear_attention", "full_attention"],
               mlp_layer_types=["dense", "sparse"], num_attention_heads=4, num_key_value_heads=2,
               head_dim=8, intermediate_size=64, moe_latent_size=16, moe_intermediate_size=32, num_experts=4,
               linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8,
               num_codebooks=3, codebook_size=32, audio_stream_bos_id=33, audio_stream_eos_id=32,
               silence_frame=[1, 2, 3], vocab_size=128, audio_token_id=126, speaker_token_id=127)
    return cfg


def test_backbone_inventory():
    with torch.device("meta"):
        model = Zonos3Mini(Zonos3MiniConfig(**source()))
    inventory = {
        k.replace(".post_attn_layernorm.", ".post_attention_layernorm.").replace(".fused_gate_up", ".gate_up"): list(v.shape)
        for k, v in model.state_dict().items()
    }
    assert len(inventory) == 195
    assert hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest() == (
        "28872088af91bf594bd16543f389200d6d453c3e22de0f97ddc6a830b850d1ce"
    )


@torch.no_grad()
def test_checkpoint_cache_and_streams(tmp_path):
    cfg = tiny()
    model = Zonos3Mini(Zonos3MiniConfig(**cfg)).eval()
    state = model.state_dict()
    for key in ("model.layers.1.post_attention_layernorm.weight", "model.layers.1.self_attn.q_proj.weight", "model.layers.1.mlp.gate.balancing_biases",
                "model.embed_audio_tokens.embed_audio_tokens.weight", "model.layers.1.mlp.experts.gate_up_proj"):
        state[key] = state.pop(model.checkpoint_key(key))
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    safetensors_save_file(state, str(tmp_path / "model.safetensors"))
    loaded = Zonos3Mini.load(tmp_path)
    ids = torch.tensor([[2, 8, 7, 3]])
    cache = DynamicCache(config=loaded.config)
    loaded(ids[:, :-1], cache=cache)
    torch.testing.assert_close(loaded(ids[:, -1:], cache=cache), model(ids)[:, -1:], atol=1e-5, rtol=1e-4)
    delayed = torch.tensor([[[1, 33, 33], [2, 3, 33], [32, 4, 5], [32, 32, 6], [32, 32, 32]]])
    assert loaded.align_frames(delayed).tolist() == [[[1, 2], [3, 4], [5, 6]]]
    generated = loaded.generate_frames(ids, max_new_tokens=3)
    assert generated[0, :3].tolist() == [[1, 33, 33], [1, 2, 33], [1, 2, 3]]
    with pytest.raises(ValueError, match="placeholder"):
        loaded(ids, delayed)
    with pytest.raises(ValueError, match="codebook"):
        loaded.embed_frames(torch.tensor([[[34, 0, 0]]]))


@torch.no_grad()
def test_reference_logits():
    ref = pytest.importorskip("transformers.models.zonos3_mini")
    cfg = tiny()
    local = Zonos3Mini(Zonos3MiniConfig(**cfg)).eval()
    local.depth_queries.normal_(std=0.2)
    local.layers[1].mlp.router.balancing_biases.uniform_(-0.1, 0.1)
    oracle = ref.Zonos3MiniForConditionalGeneration(ref.Zonos3MiniConfig(**tiny())).eval()
    weights = local.state_dict()
    for key, tensor in oracle.state_dict().items():
        if key.startswith("model.speaker_encoder."):
            continue
        name = local.checkpoint_key(key.replace("attention_residual_queries", "depth_queries"))
        value = weights[name]
        if ".self_attn.q." in name or ".self_attn.k." in name:
            value = value.unflatten(0, (-1, 4, 2)).transpose(1, 2).reshape_as(value)
        tensor.copy_(value)
    ids = torch.tensor([[2, 7, 3, 126, 126]])
    frames = torch.tensor([[[1, 33, 33], [1, 2, 33]]])
    expected = oracle(input_ids=ids, audio_input_ids=frames, audio_input_ids_mask=torch.ones(1, 2, dtype=torch.bool),
                      use_cache=False)
    torch.testing.assert_close(local(ids, frames), expected.logits, atol=1e-5, rtol=1e-4)


def test_sampling_excludes_bos_and_penalizes_seen_codes():
    scores = torch.tensor([[[4.0, 3.0, -1.0, 20.0]]])
    history = [torch.tensor([[[3], [0]]])]
    for temp in (0.0, 0.75):
        result = Zonos3Mini.sample_frame(scores, history, temp, 1, 0.69, 2.4, None)
        assert result.item() == 1
    assert scores[0, 0, 0] == 4.0


def test_zonos_tokenizer_reads_local_vocabulary(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    from gptqmodel.models.ports.zonos3_small.modeling import Zonos3Small

    backend = Tokenizer(WordLevel({"<unk>": 0, "hello": 1}, unk_token="<unk>"))
    backend.save(str(tmp_path / "tokenizer.json"))
    for model in (Zonos3Mini, Zonos3Small):
        tokenizer = model.load_tokenizer(src=tmp_path)
        assert tokenizer.encode("hello", add_special_tokens=False) == [1]
