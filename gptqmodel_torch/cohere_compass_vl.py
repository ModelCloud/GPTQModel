# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""North Micro Vision uses the shared patch tower and layer-wise Compass text rotary."""

from .cohere_compass import StandaloneCohereCompassText
from .qwen3_vl import DeepStackDecoder, StandaloneQwen3VL


class _CompassMediaText(DeepStackDecoder, StandaloneCohereCompassText):
    pass


class StandaloneCohereCompass(StandaloneQwen3VL):
    family = "cohere_compass"
    architecture = "CohereCompassForConditionalGeneration"
    text_class = _CompassMediaText
    text_type = "cohere_compass_text"
    media_token_ids = (255031, 255032)
    # Compass text reads a per-layer rope map, including position-free layers.
    default_theta = None
    vision_uses_family_type = True
    text_defaults = {
        "vocab_size": 256000,
        "hidden_size": 8192,
        "intermediate_size": 22528,
        "num_hidden_layers": 40,
        "num_attention_heads": 64,
        "num_key_value_heads": None,
        "head_dim": None,
    }
