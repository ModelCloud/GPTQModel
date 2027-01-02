# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..vit.configuration import ViTConfig


class VJEPA2Config(ViTConfig):
    model_type = "vjepa2"
    layer_norm_eps: float = 1e-6
    attribute_map = {**ViTConfig.attribute_map, "in_chans": "channels", "num_pooler_layers": "pooler_layers_hidden"}
    pooler_layers_hidden: int = 3
    image_size: int = 256
    frames_per_clip: int = 64
    tubelet_size: int = 2
    hidden_size: int = 1024
    num_attention_heads: int = 16
    num_hidden_layers: int = 24
    mlp_ratio: float = 4.0
    pred_hidden_size: int = 384
    pred_num_attention_heads: int = 12
    pred_num_hidden_layers: int = 12
    pred_num_mask_tokens: int = 10
    pred_mlp_ratio: float = 4.0
    use_SiLU: bool = False

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        self.intermediate_size = int(self.hidden_size * self.mlp_ratio)
        if self.tubelet_size < 1 or self.frames_per_clip < 1 or self.frames_per_clip % self.tubelet_size:
            raise ValueError("V-JEPA 2 requires whole temporal tubelets")
        if self.use_SiLU or self.pred_num_mask_tokens < 2:
            raise ValueError("V-JEPA 2 requires the ungated predictor with at least two mask tokens")

    def predictor_config(self):
        return ViTConfig(
            hidden_size=self.pred_hidden_size, intermediate_size=int(self.pred_hidden_size * self.pred_mlp_ratio),
            num_hidden_layers=self.pred_num_hidden_layers, num_attention_heads=self.pred_num_attention_heads,
            hidden_act=self.hidden_act, qkv_bias=self.qkv_bias, layer_norm_eps=self.layer_norm_eps,
            attention_dropout=self.attention_dropout, attn_implementation=self.resolved_attn,
        )
