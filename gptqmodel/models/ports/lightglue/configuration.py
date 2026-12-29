# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..configuration import ModelingConfig


class LightGlueConfig(ModelingConfig):
    model_type = "lightglue"
    hidden_size: int = 256
    descriptor_dim: int = 256
    intermediate_size: int = 512
    num_attention_heads: int = 4
    num_key_value_heads: int = 4
    num_hidden_layers: int = 9
    keypoint_detector_config: dict | None = None
    depth_confidence: float = 0.95
    width_confidence: float = 0.99
    filter_threshold: float = 0.1
    initializer_range: float = 0.02
    hidden_act: str = "gelu"
    attention_dropout: float = 0.0
    attention_bias: bool = True

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        detector = self.keypoint_detector_config or {}
        expected = {
            "model_type": "superpoint",
            "encoder_hidden_sizes": [64, 64, 128, 128],
            "decoder_hidden_size": 256,
            "keypoint_decoder_dim": 65,
            "descriptor_decoder_dim": 256,
            "border_removal_distance": 4,
            "nms_radius": 4,
            "keypoint_threshold": 0.005,
            "max_keypoints": -1,
        }
        if any(detector.get(k, v) != v for k, v in expected.items()):
            raise ValueError("LightGlue requires the standard SuperPoint detector")
        if (
            (self.hidden_size, self.descriptor_dim, self.attention_heads, self.intermediate_size) != (256, 256, 4, 512)
            or self.key_value_heads != 4
            or self.layers_hidden < 1
            or not self.attention_bias
            or self.hidden_act != "gelu"
        ):
            raise ValueError("Unsupported LightGlue graph layout")
