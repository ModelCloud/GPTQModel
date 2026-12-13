# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch.nn import functional as F

from gptqmodel.models.ports.native.parakeet.configuration_parakeet import ParakeetCTCConfig
from gptqmodel.models.ports.native.parakeet.modeling_parakeet import ParakeetForCTC


@torch.inference_mode()
def test_parakeet_ctc_loss_uses_valid_lengths_when_encoder_mask_is_hidden():
    config = ParakeetCTCConfig(vocab_size=9, pad_token_id=0, encoder_config={
        "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 4,
        "num_mel_bins": 8, "subsampling_conv_channels": 4, "conv_kernel_size": 3,
    })
    torch.manual_seed(19)
    model = ParakeetForCTC(config).eval()
    features = torch.randn(2, 64, 8)
    mask = (torch.arange(64)[None] < torch.tensor([[32], [64]])).long()
    labels = torch.tensor([[1, 2], [2, 3]])
    ordinary = model(features, attention_mask=mask, labels=labels)
    hidden_mask = model(features, attention_mask=mask, labels=labels, output_attention_mask=False)
    assert torch.equal(hidden_mask.logits, ordinary.logits)
    expected = F.ctc_loss(ordinary.logits.log_softmax(-1).transpose(0, 1), labels,
                          torch.tensor([4, 8]), torch.tensor([2, 2]), blank=0,
                          reduction=config.ctc_loss_reduction, zero_infinity=config.ctc_zero_infinity)
    torch.testing.assert_close(ordinary.loss, expected)
    torch.testing.assert_close(hidden_mask.loss, expected)

