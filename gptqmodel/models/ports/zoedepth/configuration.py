# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..beit.configuration import BeitConfig
from ..configuration import ModelingConfig
from ..runtime import SubConfigSpec


class ZoeDepthConfig(ModelingConfig):
    model_type = "zoedepth"
    sub_configs_defaults = {"backbone_config": SubConfigSpec(BeitConfig)}
    backbone_config: BeitConfig | dict | None = None
    neck_hidden_sizes: list[int] | tuple[int, ...] = (256, 512, 1024, 1024)
    reassemble_factors: list[float] | tuple[float, ...] = (4, 2, 1, 0.5)
    fusion_hidden_size: int = 256
    num_relative_features: int = 32
    bin_embedding_dim: int = 128
    num_attractors: list[int] | tuple[int, ...] = (16, 8, 4, 1)
    bin_configurations: list[dict] | None = None
    bin_centers_type: str = "softplus"
    min_temp: float = 0.0212
    max_temp: float = 50.0
    initializer_range: float = 0.02
    use_cache: bool = False
    tie_word_embeddings: bool = False

    def __post_init__(self, **kwargs):
        if self.backbone_config is None:
            self.backbone_config = BeitConfig(
                hidden_size=1024,
                image_size=384,
                num_attention_heads=16,
                intermediate_size=4096,
                num_hidden_layers=24,
                out_indices=[6, 12, 18, 24],
            )
        elif isinstance(self.backbone_config, dict):
            if self.backbone_config.get("model_type", "beit") != "beit":
                raise ValueError("ZoeDepth requires BEiT")
            self.backbone_config = BeitConfig.from_dict(self.backbone_config)
        if self.bin_configurations is None:
            self.bin_configurations = [{"name": "nyu", "n_bins": 64}]
        super().__post_init__(**kwargs)
        if len(self.bin_configurations) != 1 or self.bin_centers_type != "softplus":
            raise ValueError("ZoeDepth supports single-domain softplus bins")
        if self.backbone_config.patch_size != 16 or tuple(self.reassemble_factors) != (4, 2, 1, 0.5):
            raise ValueError("ZoeDepth requires 16-pixel patches and four pyramid scales")
        if self.min_temp <= 0 or self.min_temp > self.max_temp or self.bin_configurations[0]["n_bins"] < 2:
            raise ValueError("Invalid ZoeDepth temperature or bin count")
        if min(self.num_attractors, default=0) < 1:
            raise ValueError("Each ZoeDepth level needs an attractor")
        stages = tuple(self.backbone_config.out_indices)
        if (
            len(stages) != 4
            or tuple(sorted(set(stages))) != stages
            or stages[0] < 1
            or stages[-1] > self.backbone_config.layers_hidden
            or len(self.num_attractors) != 4
            or len(self.neck_hidden_sizes) != 4
        ):
            raise ValueError("ZoeDepth requires four ordered backbone features")

    @property
    def reassemble_hidden_size(self):
        return self.backbone_config.hidden_size

    @property
    def head_hidden_size(self):
        return self.num_relative_features

    max_depth = 1.0
