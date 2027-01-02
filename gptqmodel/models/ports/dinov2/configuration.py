# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..backbone import backbone_indices
from ..depth_anything.configuration import DepthAnythingDinoV2Config


class Dinov2Config(DepthAnythingDinoV2Config):
    _backbone_architecture = "Dinov2Backbone"
    out_indices: list[int] | tuple[int, ...] | None = None
    reshape_hidden_states: bool | None = None
    _feature_architecture = "Dinov2Model"
    _classifier_architecture = "Dinov2ForImageClassification"

    @property
    def _is_backbone(self):
        return self.architectures == [self._backbone_architecture]

    def _validate_outputs(self):
        if not self._is_backbone:
            return super()._validate_outputs()
        names = ["stem", *(f"stage{i}" for i in range(1, self.layers_hidden + 1))]
        self.out_indices = backbone_indices(names, self.out_features, self.out_indices)
        self.out_features = [names[i] for i in self.out_indices]

    def __post_init__(self, **kwargs):
        if self._is_backbone:
            if self.reshape_hidden_states is None:
                self.reshape_hidden_states = True
            super().__post_init__(**kwargs)
            return
        self.reshape_hidden_states = bool(self.reshape_hidden_states)
        self.out_indices = (self.layers_hidden,)
        self.out_features = None
        classifier = self.architectures == [self._classifier_architecture]
        if classifier:
            # The classifier pools normalized tokens even when the backbone advertises spatial maps.
            self.reshape_hidden_states = False
        super().__post_init__(**kwargs)
        if self.architectures and not classifier and self.architectures != [self._feature_architecture]:
            raise ValueError(f"DINOv2 feature extraction requires a standalone {self._feature_architecture}")


class Dinov2WithRegistersConfig(Dinov2Config):
    model_type = "dinov2_with_registers"
    _backbone_architecture = "Dinov2WithRegistersBackbone"
    _feature_architecture = "Dinov2WithRegistersModel"
    _classifier_architecture = "Dinov2WithRegistersForImageClassification"
    num_register_tokens: int = 4
    interpolate_antialias: bool = True
    interpolate_offset: float = 0.0

    def __post_init__(self, **kwargs):
        # The feature model returns tokens even when the backbone advertises spatial maps.
        if not self._is_backbone:
            self.reshape_hidden_states = False
        super().__post_init__(**kwargs)
        if self.num_register_tokens < 1 or self.interpolate_offset != 0:
            raise ValueError("DINOv2 registers require a positive token count and zero interpolation offset")
