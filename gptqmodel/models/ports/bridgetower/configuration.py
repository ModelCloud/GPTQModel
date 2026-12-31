# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..configuration import ModelingConfig
from ..native.clip.configuration_clip import CLIPVisionConfig
from ..native.roberta.configuration_roberta import RobertaConfig


class BridgeTowerConfig(ModelingConfig):
    model_type = "bridgetower"
    text_config: dict | RobertaConfig | None = None
    vision_config: dict | CLIPVisionConfig | None = None
    sub_configs_defaults = {"text_config": RobertaConfig, "vision_config": CLIPVisionConfig}
    num_hidden_layers: int = 6
    hidden_size: int = 768
    layer_norm_eps: float = 1e-5
    link_tower_type: str = "add"
    share_link_tower_layers: bool = False
    share_cross_modal_transformer_layers: bool = True

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        v, t = self.vision_config, self.text_config
        if (
            v.layers_hidden != t.layers_hidden
            or not 0 < self.layers_hidden <= v.layers_hidden
            or self.link_tower_type != "add"
            or self.share_link_tower_layers
            or not self.share_cross_modal_transformer_layers
            or t.hidden_size != self.hidden_size
            or v.hidden_size % 64
        ):
            raise ValueError("BridgeTower requires equal encoder depths and additive links")
        v.intermediate_size = v.hidden_size * 4
