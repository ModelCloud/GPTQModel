# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import numpy as np
import torch

from gptqmodel.models.ports.native.whisper import modeling_whisper as whisper


def test_time_and_channel_masks_use_their_own_config(monkeypatch):
    config = whisper.WhisperConfig(apply_spec_augment=True, mask_time_prob=0.5, mask_time_length=2,
                                   mask_time_min_masks=1, mask_feature_prob=0.25, mask_feature_length=3,
                                   mask_feature_min_masks=2)
    owner = SimpleNamespace(training=True, config=config)
    attention_mask = torch.ones(2, 6)
    calls = []

    def select(shape, probability, length, valid, minimum):
        calls.append((shape, probability, length, valid is attention_mask, minimum))
        mask = np.zeros(shape, dtype=bool)
        mask[:, len(calls)] = True
        return mask

    monkeypatch.setattr(whisper, "_compute_mask_indices", select)
    features = torch.ones(2, 4, 6)
    result = whisper.WhisperModel._mask_input_features(owner, features.clone(), attention_mask)
    expected = features.clone()
    expected[:, :, 1] = 0
    expected[:, 2, :] = 0
    torch.testing.assert_close(result, expected)
    assert calls == [((2, 6), 0.5, 2, True, 1), ((2, 4), 0.25, 3, False, 2)]
    owner.training = False
    torch.testing.assert_close(whisper.WhisperModel._mask_input_features(owner, features), torch.ones_like(features))
    assert len(calls) == 2
