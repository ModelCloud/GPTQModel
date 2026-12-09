# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.models.ports.native.parakeet.configuration_parakeet import ParakeetRNNTConfig, ParakeetTDTConfig
from gptqmodel.models.ports.native.parakeet.modeling_parakeet import ParakeetRNNTJointNetwork


@pytest.mark.parametrize(("config_cls", "options", "extra_outputs"), [
    (ParakeetRNNTConfig, {}, 0),
    (ParakeetTDTConfig, {}, 5),
    (ParakeetRNNTConfig, {"durations": [0, 1]}, 2),
    (ParakeetTDTConfig, {"durations": [1, 2, 4]}, 3),
])
def test_checkpoint_duration_outputs(config_cls, options, extra_outputs, tmp_path):
    config_cls(vocab_size=7, decoder_hidden_size=4, **options).save_pretrained(tmp_path)
    network = ParakeetRNNTJointNetwork(config_cls.from_pretrained(tmp_path))
    inputs = torch.ones(1, 3, 4)
    assert network(inputs, inputs).shape == (1, 3, 3, 7 + extra_outputs)
