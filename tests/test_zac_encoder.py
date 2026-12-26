# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Speech analysis with the released ZAC-1 layout and reduced test widths."""

import hashlib
import json
from pathlib import Path

import pytest
import torch

from gptqmodel.models.ports.zac.encoding import ZacEncoder, speech_features
from gptqmodel.utils.safe import safetensors_save_file
from tests.test_zac_decoder import config, tiny


def encoder_config():
    return json.loads((Path(__file__).parent / "fixtures/ports/zac/encoder_config.json").read_text())


def small_config():
    cfg = tiny()
    c = encoder_config()
    c.update(hidden_sizes=[16] * 5, depths=[1] * 5, head_dim=4, latent_size=16,
             semantic_hidden_size=16, subsampling_conv_channels=4, semantic_adapter_num_layers=1,
             semantic_adapter_intermediate_size=32)
    c["semantic_model_config"].update(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=4)
    cfg["encoder_config"] = c
    return cfg


def test_release_geometry():
    cfg = config()
    cfg["encoder_config"] = encoder_config()
    with torch.device("meta"):
        model = ZacEncoder(cfg)
    inventory = {k: list(v.shape) for k, v in model.state_dict().items()}
    assert len(inventory) == 1648
    assert hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest() == (
        "c180ed6ff54e889a46d2aec502f0efa706745538c4709c3126bd43af2e34cf57"
    )


def test_checkpoint_and_overlap(tmp_path, monkeypatch):
    cfg = small_config()
    state = ZacEncoder(cfg).state_dict()
    key = "encoder.semantic_model.encoder.layers.0.self_attn.linear_q.weight"
    state[key] = state.pop(ZacEncoder.checkpoint_key(key)).bfloat16()
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    safetensors_save_file(state, str(tmp_path / "model.safetensors"))
    model = ZacEncoder.from_pretrained(tmp_path)
    weight = model.encoder.semantic_model.encoder.layers[0].self_attn.q.weight
    assert weight.dtype == torch.float32
    torch.testing.assert_close(weight, state[key].float())
    with pytest.raises(ValueError):
        model(torch.zeros(1, 22049))
    calls = []

    def encode(audio, features):
        assert features.shape == (1, 999, 160)
        assert audio.shape == (1, 883200)
        calls.append(1)
        return torch.arange(300)[None, None].expand(1, 10, 300)

    monkeypatch.setattr(model, "encode_window", encode)
    codes = model(torch.zeros(1, 882001))
    assert len(calls) == 2
    assert codes.shape == (1, 10, 301)
    assert codes[0, 0, -2:].tolist() == [299, 150]


@torch.no_grad()
def test_reference_encoder():
    pytest.importorskip("torchaudio")
    ref = pytest.importorskip("transformers.models.zac")
    cfg = small_config()
    oracle = ref.ZacModel(ref.ZacConfig(**cfg)).eval()
    local = ZacEncoder(cfg).eval()
    expected = local.state_dict()
    local.load_state_dict({local.checkpoint_key(k): v for k, v in oracle.state_dict().items()
                           if local.checkpoint_key(k) in expected})
    wave = torch.randn(22050, generator=torch.Generator().manual_seed(7)) * 0.1
    values = ref.ZacFeatureExtractor()(wave, sampling_rate=44100, return_tensors="pt")
    torch.testing.assert_close(speech_features(values.input_values), values.input_features, atol=1e-4, rtol=1e-4)
    result = oracle.encode(**values)
    codes = local(wave[None])
    assert codes.shape == (1, 10, 8)
    torch.testing.assert_close(codes, result.audio_codes[:, :, :8])
