# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Regression coverage for the YuE2 stereo codec."""

import hashlib
import json

import pytest
import torch

from gptqmodel.models.ports.yue2_vae.modeling import YuE2VAE
from gptqmodel.utils.safe import safetensors_save_file


def _released_weights(model):
    for name, value in model.state_dict().items():
        if name.endswith(".weight"):
            yield name + "_v", value
            yield name + "_g", torch.linalg.vector_norm(value, dim=(1, 2), keepdim=True)
        else:
            yield name, value


def test_checkpoint_geometry():
    with torch.device("meta"):
        model = YuE2VAE()
        inventory = {k: list(v.shape) for k, v in _released_weights(model)}
    assert len(inventory) == 435
    assert hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest() == (
        "b1552f4029fa6136907e01c9e9ccb5d0c94dcfbc9e01dfa1cfd37f46eb982a8c"
    )


@torch.no_grad()
def test_weight_norm_reload(tmp_path):
    model = YuE2VAE(4, (1, 2), (2, 5), 2)
    config = {
        "model_type": "yue2_vae", "audio_channels": 2, "latent_dim": 2, "sample_rate": 48000,
        "encoder_config": {"channels": 4, "c_mults": [1, 2], "strides": [2, 5]},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    weights = dict(_released_weights(model))
    for name in weights:
        if name.endswith("_v"):
            weights[name] = weights[name] * 2
    safetensors_save_file(weights, str(tmp_path / "model.safetensors"))
    loaded = YuE2VAE.load(model_id_or_path=tmp_path)
    audio = torch.randn(1, 2, 100)
    assert loaded.encode(audio).shape == (1, 10, 2)
    assert loaded(audio).shape == (1, 2, 98)
    for key, value in loaded.state_dict().items():
        expected = model.state_dict()[key]
        torch.testing.assert_close(value, expected)


@torch.no_grad()
def test_reference_codec():
    ref = pytest.importorskip("transformers.models.yue2_acoustic_tokenizer")
    decoder = {"hidden_sizes": [4, 4, 8], "downsampling_ratios": [2, 5], "latent_dim": 2, "audio_channels": 2}
    config = ref.YuE2AcousticTokenizerConfig(encoder_config={**decoder, "latent_dim": 4}, decoder_config=decoder)
    reference = ref.YuE2AcousticTokenizerModel(config).eval()
    model = YuE2VAE(4, (1, 2), (2, 5), 2)
    for parameter in model.parameters():
        parameter.uniform_(-0.2, 0.2)
    reference.load_state_dict(dict(zip(reference.state_dict(), model.state_dict().values(), strict=True)))
    audio = torch.randn(2, 2, 100)
    latents = model.encode(audio)
    torch.testing.assert_close(latents, reference.encode(audio).latents)
    torch.testing.assert_close(model.decode(latents), reference.decode(latents).audio_values)
