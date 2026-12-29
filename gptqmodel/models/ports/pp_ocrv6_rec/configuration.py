# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""PP-LCNetV4 geometry and recognition neck configurations."""

from ..configuration import ModelingConfig
from ..runtime import SubConfigSpec


class PPLCNetV4Config(ModelingConfig):
    model_type = "pp_lcnet_v4"

    stem_type: str = "large"
    stem_channels: list[int] | tuple[int, ...] = (3, 48, 96)
    stem_strides: list | tuple = (2, 1, 1, 2, 1)
    hidden_act: str = "relu"
    use_learnable_affine_block: bool = False
    reduction: int = 4
    out_indices: list[int] | tuple[int, ...] = (1, 2, 3, 4)
    out_features: list[str] | tuple[str, ...] = ("stage1", "stage2", "stage3", "stage4")
    block_configs: list | tuple = (
        ((3, 96, 96, 1, True),),
        ((3, 96, 96, 1, False),) * 2,
        ((3, 96, 192, (2, 1), False),)
        + ((3, 192, 192, 1, True), (3, 192, 192, 1, False)) * 3,
        ((3, 192, 384, (2, 1), False), (3, 384, 384, 1, True), (3, 384, 384, 1, False)),
    )

    @property
    def output_channels(self):
        return self.block_configs[self.out_indices[-1] - 1][-1][2]

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.stem_type not in ("large", "small"):
            raise ValueError("PP-LCNetV4 stem_type must be large or small")
        if not self.out_indices or not 1 <= self.out_indices[-1] <= len(self.block_configs):
            raise ValueError("PP-LCNetV4 recognition requires a valid output stage")


class _PPOCRV6RecConfig(ModelingConfig):
    attribute_map = {"num_hidden_layers": "depth", "vocab_size": "head_out_channels"}

    backbone_config: PPLCNetV4Config | dict | None = None
    use_cache: bool = False
    tie_word_embeddings: bool = False

    def __post_init__(self, **kwargs):
        if isinstance(self.backbone_config, dict) and "model_type" not in self.backbone_config:
            self.backbone_config = {"model_type": PPLCNetV4Config.model_type, **self.backbone_config}
        super().__post_init__(**kwargs)


class PPOCRV6SmallRecConfig(_PPOCRV6RecConfig):
    model_type = "pp_ocrv6_small_rec"
    sub_configs_defaults = {"backbone_config": SubConfigSpec(PPLCNetV4Config)}

    hidden_size: int = 120
    hidden_act: str = "silu"
    mlp_ratio: float = 2.0
    depth: int = 2
    head_out_channels: int = 18710
    conv_kernel_size: list[int] | tuple[int, int] = (1, 7)
    qkv_bias: bool = True
    num_attention_heads: int = 8
    attention_dropout: float = 0.0
    layer_norm_eps: float = 1e-6

    @property
    def intermediate_size(self):
        return int(self.hidden_size * self.mlp_ratio)

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.attention_heads < 1 or self.hidden_size % self.attention_heads:
            raise ValueError("PP-OCRv6 small SVTR heads must divide the hidden width")


class PPOCRV6TinyRecConfig(_PPOCRV6RecConfig):
    model_type = "pp_ocrv6_tiny_rec"
    sub_configs_defaults = {
        "backbone_config": SubConfigSpec(PPLCNetV4Config, init_kwargs={
            "stem_type": "small",
            "stem_channels": (3, 24, 48),
            "block_configs": (
                ((3, 48, 48, 1, True),),
                ((3, 48, 48, 1, False),),
                ((3, 48, 96, (2, 1), False), (3, 96, 96, 1, True), (3, 96, 96, 1, False)),
                ((3, 96, 160, (2, 1), False), (3, 160, 160, 1, True), (3, 160, 160, 1, False), (3, 160, 160, 1, False)),
            ),
        }),
    }

    hidden_size: int = 80
    depth: int = 1
    head_out_channels: int = 6906
