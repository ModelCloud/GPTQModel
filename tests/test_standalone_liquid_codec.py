# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
from pathlib import Path

import pytest
import torch
from datashoal import SafeTensors

from gptqmodel_torch.liquid_codec import LiquidCodec


def _published_key(name):
    from gptqmodel_torch.attention_keys import default_checkpoint_attention_key
    from gptqmodel_torch.lfm2 import export_lfm_mlp_key

    name = export_lfm_mlp_key(default_checkpoint_attention_key(name))
    return name.replace(".mlp.", ".feed_forward.").replace(".self_attn.g_proj.", ".self_attn.gate_proj.")


def test_codec_released_tensor_inventory():
    fixture = Path(__file__).parent / "fixtures/ports/lfm3_omni/codec-config.json"
    with torch.device("meta"):
        model = LiquidCodec(json.loads(fixture.read_text(encoding="utf-8")))
    specs = {
        _published_key(name): list(tensor.shape)
        for name, tensor in model.state_dict().items()
    }
    digest = hashlib.sha256(json.dumps(specs, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert len(specs) == 203
    assert digest == "8cf8486423a504c5cc516117179def353093d6398079f3744ce0e604b06b153a"


@torch.inference_mode()
def test_codec_checkpoint_and_interleaved_streams(tmp_path):
    from gptqmodel.models.ports.lfm3_omni.configuration_liquid_codec import LiquidCodecConfig
    from gptqmodel.models.ports.lfm3_omni.modeling_liquid_codec import LiquidCodecModel

    config = LiquidCodecConfig(
        encoder_dim=16, encoder_conv_dim=8, stft_n_fft=16, stft_win_length=16,
        stft_hop_length=8, stft_frame_stack=2, n_q=2, quantizer_dim=16,
        fsq_levels=[4, 3], decoder_window=4, attn_implementation="sdpa",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(142)
        reference = LiquidCodecModel(config).eval()
    settings = {**config.to_dict(), "auto_map": {"AutoModel": "unexpected.Model"}}
    (tmp_path / "config.json").write_text(json.dumps(settings), encoding="utf-8")
    weights = {
        _published_key(name).replace("frontend.", "_frontend.", 1).replace("quantizer.project_", "quantizer.fsq.project_"): tensor.contiguous()
        for name, tensor in reference.state_dict().items()
    }
    SafeTensors.save(tmp_path / "model.safetensors", weights)
    candidate = LiquidCodec.load(src=tmp_path)

    time = torch.arange(61).float()
    signal = torch.stack((torch.sin(time * 0.27), torch.cos(time * 0.42))) * 0.1
    expected = reference.encode(signal).audio_codes
    actual = candidate.encode(signal)
    assert actual.shape == (2, 2, 4)
    torch.testing.assert_close(actual, expected)
    # Exercise both codebook axes with independently selected codes.
    codes = (torch.arange(20).reshape(2, 2, 5) * 11) % 12
    full = candidate.decode(codes)
    assert full.shape == (2, 80)
    assert full.dtype == torch.float32
    torch.testing.assert_close(full, reference.decode(codes).audio_values, atol=2e-6, rtol=2e-5)
    streams = [candidate.new_stream(), candidate.new_stream()]
    chunked = [[], []]
    assert candidate.decode(codes[:1, :, :0], stream=streams[0], finalize=False).shape == (1, 0)
    with pytest.raises(ValueError, match="codes must be"):
        candidate.decode(codes[:1, :, :1] - 12, stream=streams[0], finalize=False)
    for start, end in ((0, 1), (1, 3), (3, 5), (5, 5)):
        for row in (0, 1):
            state = streams[row]
            chunked[row].append(candidate.decode(codes[row : row + 1, :, start:end], stream=state, finalize=start == 5))
    decoded = torch.cat([torch.cat(chunks, dim=-1) for chunks in chunked], dim=0)
    torch.testing.assert_close(decoded, full, atol=2e-6, rtol=2e-5)
    assert all(stream.cache is None and stream.audio is None for stream in streams)
    with pytest.raises(ValueError, match="finalized"):
        candidate.decode(codes[:1, :, :1], stream=streams[0])
    with pytest.raises(ValueError, match="Non-finite"):
        candidate.encode(signal.fill_(float("nan")))
