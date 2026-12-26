# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch

from gptqmodel.models.ports.cohere_asr_v2.encoder import CohereAsrV2Encoder, encoder_key


@pytest.fixture
def config():
    return {
        "num_mel_bins": 16, "subsampling_factor": 8, "subsampling_conv_channels": 4,
        "subsampling_conv_kernel_size": 3, "subsampling_conv_stride": 2, "subsampling_act": "silu",
        "num_hidden_layers": 2, "hidden_size": 16, "intermediate_size": 24, "num_attention_heads": 2,
        "hidden_act": "silu", "mlp_bias": True, "attention_bias": False, "attention_output_bias": True,
        "qk_norm": True, "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        "rms_norm_eps": 2.44140625e-10, "feed_forward_residual_scale": 0.5,
        "conv_kernel_size": 9, "convolution_bias": True,
    }


@pytest.fixture
def encoder(config):
    return CohereAsrV2Encoder(config).eval()


def test_right_padding_is_invisible(encoder):
    features = torch.randn(2, 41, 16)
    mask = torch.arange(41)[None] < torch.tensor([[41], [17]])
    features[~mask] = float("nan")
    output, valid = encoder(features, mask)
    assert valid.sum(1).tolist() == [6, 3]
    assert torch.isfinite(output).all()
    for i, length in enumerate((41, 17)):
        single, _ = encoder(features[i:i + 1, :length])
        torch.testing.assert_close(output[i, valid[i]], single[0], atol=1e-5, rtol=1e-5)


def test_empty_clip(encoder):
    with pytest.raises(ValueError, match="valid frame"):
        encoder(torch.zeros(2, 16, 16), torch.zeros(2, 16))


def test_checkpoint_names(encoder):
    weights = encoder.state_dict()
    for key in ("pre_encode.conv.5.weight", "pre_encode.out.bias", "layers.0.conv.batch_norm.running_var",
                "layers.1.self_attn.linear_out.bias", "layers.1.feed_forward2.gate_proj.weight", "final_norm.weight"):
        assert encoder_key(key) in weights


@pytest.mark.parametrize("sharded", [True, False])
def test_load_encoder_only(tmp_path, config, encoder, sharded):
    from gptqmodel.utils.safe import safetensors_save_file

    (tmp_path / "config.json").write_text(json.dumps({"encoder_config": config}))
    state = {"encoder." + k: v for k, v in encoder.state_dict().items()}
    state["encoder.final_norm.weight"] = state.pop("encoder.final_layernorm.weight")
    state["decoder.unused"] = torch.ones(1)
    name = "part.safetensors" if sharded else "model.safetensors"
    safetensors_save_file(state, str(tmp_path / name))
    if sharded:
        index = {"weight_map": dict.fromkeys(state, name)}
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    loaded = CohereAsrV2Encoder.from_pretrained(tmp_path)
    assert not loaded.training
    torch.testing.assert_close(loaded.state_dict(), encoder.state_dict())
