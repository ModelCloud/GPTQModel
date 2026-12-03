# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch
from transformers import AutoConfig as UpstreamAutoConfig
from transformers import AutoModel as UpstreamAutoModel

from gptqmodel.models.ports.native import auto
from gptqmodel.models.ports.wavtokenizer import WavTokenizerConfig, WavTokenizerModel


def test_independent_audio_checkpoint_dispatch(tmp_path, monkeypatch):
    def reject_remote_dispatch(*args, **kwargs):
        pytest.fail("requested a global Transformers Auto class")
    monkeypatch.setattr(UpstreamAutoConfig, "from_pretrained", reject_remote_dispatch)
    monkeypatch.setattr(UpstreamAutoModel, "from_pretrained", reject_remote_dispatch)
    tiny = WavTokenizerConfig(
        num_filters=4, num_lstm_layers=1, upsampling_ratios=[2], codebook_dim=8, hidden_size=8,
        decoder_hidden_size=8, decoder_attention_num_groups=2, codebook_size=8,
        decoder_num_layers=1, decoder_intermediate_size=12,
    )
    expected = WavTokenizerModel(tiny).eval()
    expected.save_pretrained(tmp_path)
    config_path = tmp_path / "config.json"
    payload = json.loads(config_path.read_text())
    payload["auto_map"] = {"AutoModel": "hostile.Model"}
    config_path.write_text(json.dumps(payload))

    assert type(auto.NativeConfig.from_pretrained(tmp_path)) is WavTokenizerConfig
    waveform = torch.linspace(-1, 1, 41).reshape(1, 1, -1)
    with torch.inference_mode():
        for loader in (auto.AutoModel, auto.NativeForAudioTokenization):
            actual = loader.from_pretrained(tmp_path, trust_remote_code=True)
            assert type(actual) is WavTokenizerModel
            torch.testing.assert_close(actual(waveform).audio_values, expected(waveform).audio_values)
    with pytest.raises(ValueError, match="causal LM"):
        auto.NativeForCausalLM.from_pretrained(tmp_path)
