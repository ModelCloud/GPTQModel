# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Exercise the Qwen3 Omni speech path through its public generation entry point."""

import json
from pathlib import Path

import pytest
import torch
from transformers import Qwen3OmniMoeConfig as ReferenceConfig
from transformers import Qwen3OmniMoeForConditionalGeneration as ReferenceModel

from gptqmodel.models.ports.native.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeConfig
from gptqmodel.models.ports.native.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeForConditionalGeneration


def _config():
    fixture = Path(__file__).parent / "fixtures/ports/native_parity/qwen3_omni_moe.json"
    thinker = json.loads(fixture.read_text())["config"]
    decoder = {
        "hidden_size": 32,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_hidden_layers": 2,
        "intermediate_size": 48,
    }
    text = dict(
        **decoder,
        vocab_size=1056,
        num_experts=3,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        rope_parameters={"rope_type": "default", "mrope_section": [1, 1, 2]},
    )
    predictor = dict(**decoder, vocab_size=64, head_dim=8, num_code_groups=4)
    talker = {
        "text_config": text,
        "code_predictor_config": predictor,
        "thinker_hidden_size": 32,
        "num_code_groups": 4,
        "spatial_merge_size": 2,
        "codec_eos_token_id": 59,
        "codec_nothink_id": 55,
        "codec_think_bos_id": 54,
        "codec_think_eos_id": 53,
        "codec_pad_id": 52,
        "codec_bos_id": 51,
        "accept_hidden_layer": 1,
        "speaker_id": {"ethan": 50},
    }
    wave = {
        "codebook_size": 64,
        "num_quantizers": 4,
        "hidden_size": 32,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "intermediate_size": 48,
        "num_hidden_layers": 1,
        "decoder_dim": 32,
        "upsample_rates": [2],
        "upsampling_ratios": [2],
    }
    return {
        "thinker_config": thinker,
        "talker_config": talker,
        "code2wav_config": wave,
        "enable_audio_output": True,
        "im_start_token_id": 90,
        "im_end_token_id": 91,
        "tts_pad_token_id": 92,
        "tts_bos_token_id": 93,
        "tts_eos_token_id": 94,
        "system_token_id": 79,
        "user_token_id": 78,
        "assistant_token_id": 77,
    }


@pytest.mark.parametrize("sample", [False, True], ids=["greedy", "sampled"])
@torch.inference_mode()
def test_qwen3_omni_generates_codec_groups_and_waveform(tmp_path, sample):
    torch.manual_seed(291)
    reference = ReferenceModel._from_config(ReferenceConfig(**_config()), attn_implementation="eager").eval()
    # Fused expert tensors can be allocated empty when constructing synthetic configs.
    for name, parameter in reference.named_parameters():
        if ".experts." in name:
            torch.nn.init.normal_(parameter, std=0.02)
    reference.save_pretrained(tmp_path)
    model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
        tmp_path, config=Qwen3OmniMoeConfig.from_pretrained(tmp_path), attn_implementation="eager"
    ).eval()
    prompt = torch.tensor([[90, 79, 12, 13, 91, 90, 78, 12, 13, 14, 91, 90, 77, 12]])
    options = {
        "input_ids": prompt,
        "attention_mask": torch.ones_like(prompt),
        "thinker_max_new_tokens": 3,
        "talker_max_new_tokens": 4,
        "thinker_eos_token_id": 98,
        "thinker_do_sample": False,
        "talker_do_sample": sample,
        "talker_suppress_tokens": [*range(32, 1056)],
        "return_audio": True,
    }
    torch.manual_seed(300)
    expected_text, expected_audio = reference.generate(**options)
    torch.manual_seed(300)
    text, audio = model.generate(**options)
    assert audio.shape == (1, 1, 10)
    assert torch.equal(text, expected_text)
    torch.testing.assert_close(audio, expected_audio, rtol=0, atol=0)
