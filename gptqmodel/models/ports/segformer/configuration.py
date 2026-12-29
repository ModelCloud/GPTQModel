# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..configuration import ModelingConfig


class SegformerConfig(ModelingConfig):
    model_type = "segformer"
    num_channels: int = 3
    num_encoder_blocks: int = 4
    hidden_sizes: tuple | list = (32, 64, 160, 256)
    num_attention_heads: tuple | list = (1, 2, 5, 8)
    patch_sizes: tuple | list = (7, 3, 3, 3)
    depths: tuple | list = (2, 2, 2, 2)
    strides: tuple | list = (4, 2, 2, 2)
    sr_ratios: tuple | list = (8, 4, 2, 1)
    mlp_ratios: tuple | list = (4, 4, 4, 4)
    decoder_hidden_size: int = 256
    hidden_act: str = "gelu"
    reshape_last_stage: bool = True
    classifier_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.0

    @property
    def encoder_norm_eps(self):
        # SegFormer uses the torch default even when layer_norm_eps is present.
        return 1e-5

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        geometry = (self.hidden_sizes, self.attention_heads, self.patch_sizes, self.depths, self.strides,
                    self.sr_ratios, self.mlp_ratios)
        if self.encoder_blocks != 4 or any(len(values) != 4 or min(values) < 1 for values in geometry):
            raise ValueError("SegFormer requires four stages with positive dimensions")
        if self.sr_ratios[-1] != 1 or not self.reshape_last_stage:
            raise ValueError("SegFormer requires a spatial final stage with full attention")
        if any(width % heads for width, heads in zip(self.hidden_sizes, self.attention_heads, strict=True)):
            raise ValueError("SegFormer stage widths must be divisible by their attention head counts")
