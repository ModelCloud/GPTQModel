# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..depth_anything.configuration import DepthAnythingDinoV2Config


class Dinov2Config(DepthAnythingDinoV2Config):
    _feature_architecture = "Dinov2Model"

    def __post_init__(self, **kwargs):
        self.out_indices = (self.layers_hidden,)
        self.out_features = None
        classifier = self.model_type == "dinov2" and self.architectures == ["Dinov2ForImageClassification"]
        if classifier:
            # The classifier pools normalized tokens even when the backbone advertises spatial maps.
            self.reshape_hidden_states = False
        super().__post_init__(**kwargs)
        if self.architectures and not classifier and self.architectures != [self._feature_architecture]:
            raise ValueError(f"DINOv2 feature extraction requires a standalone {self._feature_architecture}")


class Dinov2WithRegistersConfig(Dinov2Config):
    model_type = "dinov2_with_registers"
    _feature_architecture = "Dinov2WithRegistersModel"
    num_register_tokens: int = 4
    interpolate_antialias: bool = True
    interpolate_offset: float = 0.0

    def __post_init__(self, **kwargs):
        # The feature model returns tokens even when the backbone advertises spatial maps.
        self.reshape_hidden_states = False
        super().__post_init__(**kwargs)
        if self.num_register_tokens < 1 or self.interpolate_offset != 0:
            raise ValueError("DINOv2 registers require a positive token count and zero interpolation offset")
