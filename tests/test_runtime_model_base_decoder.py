# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Multimodal ports can replace their decoder through the model base API."""

from test_locateanything_cleanroom_fixtures import load


def test_locateanything_set_decoder_delegates_to_its_language_model():
    model = load("qwen2_gqa", "eager")
    decoder = model.get_decoder()
    model.set_decoder(decoder)
    assert model.get_decoder() is decoder
