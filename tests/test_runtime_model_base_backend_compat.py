# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package model base reports attention backend compatibility."""

from gptqmodel.models.ports.runtime import PreTrainedModel
from gptqmodel.models.ports.xverse import XverseForCausalLM


def test_is_backend_compatible_reflects_the_attention_backend_flag():
    assert PreTrainedModel.is_backend_compatible() is False
    assert XverseForCausalLM.is_backend_compatible() is True
