# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Pattern rotary embedding for Dory/Ergo layer schedules."""

from .native.gemma3.modeling_gemma3 import Gemma3RotaryEmbedding


class LayerRotaryEmbedding(Gemma3RotaryEmbedding):
    pass
