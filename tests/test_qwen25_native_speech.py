# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import Qwen2_5OmniToken2WavConfig as ReferenceConfig
from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniToken2WavModel as ReferenceToken2Wav

from gptqmodel.models.ports.native.qwen2_5_omni.configuration_qwen2_5_omni import Qwen2_5OmniToken2WavConfig
from gptqmodel.models.ports.native.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniToken2WavModel


_TINY_CONFIG = {
    "dit_config": {
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "head_dim": 8,
        "emb_dim": 8,
        "mel_dim": 4,
        "num_embeds": 16,
        "max_position_embeddings": 64,
        "enc_dim": 4,
        "enc_emb_dim": 8,
        "enc_channels": [8, 8, 8, 8, 24],
        "enc_attention_channels": 4,
        "enc_se_channels": 4,
        "look_ahead_layers": [],
        "look_backward_layers": [],
        "dropout": 0.0,
    },
    "bigvgan_config": {
        "mel_dim": 4,
        "upsample_initial_channel": 16,
        "resblock_kernel_sizes": [3],
        "resblock_dilation_sizes": [[1, 3, 5]],
        "upsample_rates": [2],
        "upsample_kernel_sizes": [4],
    },
}


@pytest.mark.parametrize("guidance_scale", [0.0, 0.5])
def test_tiny_token_to_waveform_sampler_matches_transformers(guidance_scale):
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(31)
        reference = ReferenceToken2Wav(ReferenceConfig(**_TINY_CONFIG)).eval()
        model = Qwen2_5OmniToken2WavModel(Qwen2_5OmniToken2WavConfig(**_TINY_CONFIG)).eval()
        model.load_state_dict(reference.state_dict(), strict=True)
        inputs = (torch.randint(0, 16, (1, 5)), torch.randn(1, 8), torch.randn(1, 20, 4))
        torch.manual_seed(91)
        expected = reference(*inputs, num_steps=3, guidance_scale=guidance_scale)
        torch.manual_seed(91)
        actual = model(*inputs, num_steps=3, guidance_scale=guidance_scale)
    assert actual.shape == (20,)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_token2wav_registers_canonical_attention_and_exports_transformers_schema():
    from gptqmodel.models.definitions.base_qwen2_5_omni import BaseQwen2_5_OmniGPTQ

    reference = ReferenceToken2Wav(ReferenceConfig(**_TINY_CONFIG)).eval()
    port = Qwen2_5OmniToken2WavModel(Qwen2_5OmniToken2WavConfig(**_TINY_CONFIG)).eval()

    port_keys = set(port.state_dict())
    assert not any(marker in key for key in port_keys for marker in (".to_q.", ".to_k.", ".to_v.", ".to_out."))
    assert any(key.endswith(".self_attn.q.weight") for key in port_keys)
    assert any(key.endswith(".self_attn.k.weight") for key in port_keys)
    assert any(key.endswith(".self_attn.v.weight") for key in port_keys)
    assert any(key.endswith(".self_attn.out.0.weight") for key in port_keys)

    port.load_state_dict(reference.state_dict(), strict=True)
    saved = {
        BaseQwen2_5_OmniGPTQ.checkpoint_key_for_save(f"token2wav.{name}"): tensor
        for name, tensor in port.state_dict().items()
    }
    expected = {f"token2wav.{name}" for name in reference.state_dict()}
    assert set(saved) == expected
    reference.load_state_dict(
        {name[len("token2wav."):]: tensor for name, tensor in saved.items()},
        strict=True,
    )
