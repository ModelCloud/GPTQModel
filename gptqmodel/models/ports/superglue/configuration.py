# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..configuration import ModelingConfig


class SuperGlueConfig(ModelingConfig):
    model_type = "superglue"
    hidden_size: int = 256
    num_attention_heads: int = 4
    keypoint_detector_config: dict | None = None
    keypoint_encoder_sizes: list | tuple = (32, 64, 128, 256)
    gnn_layers_types: list | tuple = ("self", "cross") * 9
    sinkhorn_iterations: int = 100
    matching_threshold: float = 0.0
    initializer_range: float = 0.02

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if (
            self.hidden_size != 256
            or self.attention_heads != 4
            or self.keypoint_detector_config not in (None, {}, {"model_type": "superpoint"})
        ):
            raise ValueError("SuperGlue requires the standard 256-channel SuperPoint detector")
        if not self.gnn_layers_types or set(self.gnn_layers_types) - {"self", "cross"} or self.sinkhorn_iterations < 1:
            raise ValueError("Invalid SuperGlue graph or transport iteration count")
