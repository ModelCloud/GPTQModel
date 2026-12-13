# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch

from gptqmodel.models.ports.native.glmasr.configuration_glmasr import GlmAsrConfig
from gptqmodel.models.ports.native.glmasr.modeling_glmasr import GlmAsrForConditionalGeneration


@torch.inference_mode()
def test_glmasr_cached_generation_uses_audio_mask():
    config = GlmAsrConfig(
        audio_token_id=90,
        audio_config={
            "hidden_size": 16, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
            "num_key_value_heads": 2, "num_mel_bins": 8,
        },
        text_config={
            "vocab_size": 96, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
        },
    )
    torch.manual_seed(9373)
    model = GlmAsrForConditionalGeneration(config).eval()
    model.generation_config.eos_token_id = None
    model.generation_config.pad_token_id = 0
    ids = torch.tensor([[5, 90, 90, 7, 90, 90, 90, 8, 9]])
    audio = {
        "input_features": torch.randn(2, 8, 32, generator=torch.Generator().manual_seed(420)),
        "input_features_mask": torch.arange(32)[None] < torch.tensor([[17], [29]]),
    }

    expected = ids
    for _ in range(3):
        target = model(expected, **audio, use_cache=False).logits[:, -1].argmax(dim=-1, keepdim=True)
        expected = torch.cat((expected, target), dim=1)
    actual = model.generate(ids, **audio, use_cache=True, max_new_tokens=3, do_sample=False)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
