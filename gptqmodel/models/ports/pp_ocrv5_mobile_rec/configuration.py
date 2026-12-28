# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""PP-LCNetV3 and SVTR geometry for mobile text line recognition."""

from ..configuration import ModelingConfig
from ..runtime import SubConfigSpec


class PPLCNetV3Config(ModelingConfig):
    model_type = "pp_lcnet_v3"
    stem_channels: int = 16
    stem_stride: int = 2
    scale: float = 0.95
    divisor: int = 16
    reduction: int = 4
    hidden_act: str = "hardswish"
    conv_symmetric_num: int = 4
    out_indices: list[int] | tuple[int, ...] = (2, 3, 4, 5)
    out_features: list[str] | tuple[str, ...] = ("stage2", "stage3", "stage4", "stage5")
    block_configs: list | tuple = (
        ((3, 16, 32, 1, False),),
        ((3, 32, 64, 1, False), (3, 64, 64, 1, False)),
        ((3, 64, 128, (2, 1), False), (3, 128, 128, 1, False)),
        ((3, 128, 256, (1, 2), False),) + ((5, 256, 256, 1, False),) * 4,
        ((5, 256, 512, (2, 1), True), (5, 512, 512, 1, True),
         (5, 512, 512, (2, 1), False), (5, 512, 512, 1, False)),
    )

    def channels_at(self, channels):
        scaled = channels * self.scale
        rounded = max(self.divisor, int(scaled + self.divisor / 2) // self.divisor * self.divisor)
        return rounded + self.divisor if rounded < scaled * 0.9 else rounded

    @property
    def output_channels(self):
        return self.channels_at(self.block_configs[-1][-1][2])


class PPOCRV5MobileRecConfig(ModelingConfig):
    model_type = "pp_ocrv5_mobile_rec"
    attribute_map = {"num_hidden_layers": "depth", "vocab_size": "head_out_channels"}
    sub_configs_defaults = {"backbone_config": SubConfigSpec(PPLCNetV3Config)}

    backbone_config: PPLCNetV3Config | dict | None = None
    hidden_size: int = 120
    hidden_act: str = "silu"
    mlp_ratio: float = 2.0
    depth: int = 2
    head_out_channels: int = 18385
    conv_kernel_size: list[int] | tuple[int, int] = (1, 3)
    qkv_bias: bool = True
    num_attention_heads: int = 8
    attention_dropout: float = 0.0
    layer_norm_eps: float = 1e-6
    use_cache: bool = False
    tie_word_embeddings: bool = False

    @property
    def intermediate_size(self):
        return int(self.hidden_size * self.mlp_ratio)

    def __post_init__(self, **kwargs):
        if isinstance(self.backbone_config, dict) and "model_type" not in self.backbone_config:
            self.backbone_config = {"model_type": PPLCNetV3Config.model_type, **self.backbone_config}
        super().__post_init__(**kwargs)
        if self.attention_heads < 1 or self.hidden_size % self.attention_heads:
            raise ValueError("PP-OCRv5 mobile SVTR heads must divide the hidden width")
