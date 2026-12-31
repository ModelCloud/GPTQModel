# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

import pytest
import torch

from gptqmodel import AWQConfig, GPTQConfig
from gptqmodel.models.definitions.hubert import HubertEncoderQModel
from gptqmodel.models.ports.hubert.configuration import HubertConfig
from gptqmodel.models.ports.hubert.modeling import HubertModel

from .test_wav2vec2_ctc_port import settings, waveforms
from .test_wav2vec2_encoder_port import check_encoder_round_trip


def test_hubert_encoder_release_inventory():
    # Encoder tensors in superb/hubert-base-superb-er at bac0e14e92f7f9fd56671c5060e572e883cad667.
    with torch.device("meta"):
        model = HubertModel(HubertConfig(architectures=["HubertModel"]))
    shapes = {name: list(weight.shape) for name, weight in model.state_dict().items()}
    assert len(shapes) == 211
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == (
        "0d02156be223d5b8e3c9165fadc61674e37c7d5683166bb83ff2c835ed6a9a02"
    )


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_hubert_encoder_round_trip(tmp_path, method):
    config = HubertConfig(**settings(architectures=["HubertModel"]))
    check_encoder_round_trip(tmp_path, method, HubertModel, HubertEncoderQModel, "hubert", config)


@pytest.mark.parametrize("prefix", ["", "hubert."])
def test_hubert_encoder_checkpoint_keys(prefix):
    for translate in (
        HubertEncoderQModel.loader.checkpoint_key_for_load,
        HubertEncoderQModel.checkpoint_key_for_load,
        HubertEncoderQModel.checkpoint_key_for_lazy_load,
    ):
        assert translate(prefix + "masked_spec_embed") == "mask_embedding.weight"
        assert translate(prefix + "encoder.layer_norm.weight") == "encoder.layernorm.weight"
        assert translate(prefix + "encoder.layers.0.layer_norm.bias") == "encoder.layers.0.self_attn_layer_norm.bias"


@torch.no_grad()
def test_hubert_features_omit_convolution_output():
    model = HubertModel(HubertConfig(**settings(architectures=["HubertModel"]))).eval()
    signal = waveforms()[0].unsqueeze(0)
    result = model(signal, output_hidden_states=True)
    assert result.last_hidden_state.shape == (1, 39, 32)
    assert len(result.hidden_states) == 3
    torch.testing.assert_close(model(signal, return_dict=False), (result.last_hidden_state,))
