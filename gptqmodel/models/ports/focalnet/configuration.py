# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..configuration import ModelingConfig


TINY_DEPTHS = (2, 2, 6, 2)


class FocalNetConfig(ModelingConfig):
    model_type = "focalnet"
    attribute_map = {"activation_function": "hidden_act"}
    dropout = 0.0
    embed_dim: int = 96
    depths: list | tuple = TINY_DEPTHS
    focal_levels: list | tuple = (2, 2, 2, 2)
    focal_windows: list | tuple = (3, 3, 3, 3)
    mlp_ratio: float = 4.0
    hidden_act: str = "gelu"
    layer_norm_eps: float = 1e-5
    num_channels: int = 3
    image_size: int = 224
    patch_size: int = 4
    encoder_stride: int = 32
    out_features: list | tuple | None = None
    out_indices: list | tuple | None = None
    use_conv_embed: bool = False
    use_layerscale: bool = False
    use_post_layernorm: bool = False
    use_post_layernorm_in_modulation: bool = False
    normalize_modulator: bool = False

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.architectures and "FocalNetForImageClassification" not in self.architectures and self.architectures not in (
            ["FocalNetBackbone"], ["FocalNetModel"], ["FocalNetForMaskedImageModeling"],
        ):
            raise ValueError("FocalNet requires FocalNetBackbone, FocalNetModel, FocalNetForMaskedImageModeling or FocalNetForImageClassification")
        if tuple(self.depths) != TINY_DEPTHS or tuple(self.focal_levels) != (2,) * 4:
            raise ValueError("FocalNet Tiny requires depths 2, 2, 6 and 2 with two focal levels")
        self.hidden_size = self.embed_dim << (len(self.depths) - 1)
        if tuple(self.focal_windows) != (3,) * 4 or self.hidden_act != "gelu" or self.patch_size < 1:
            raise ValueError("FocalNet Tiny requires 3x3 initial windows, GELU and a positive patch size")
        if (self.use_conv_embed or self.use_layerscale or self.use_post_layernorm
                or self.use_post_layernorm_in_modulation or self.normalize_modulator):
            raise ValueError("Only the pre-normalized short-range FocalNet Tiny layout is supported")
