# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..vit.configuration import ViTConfig


class ViTMAEConfig(ViTConfig):
    model_type = "vit_mae"
    decoder_hidden_size: int = 512
    decoder_intermediate_size: int = 2048
    decoder_num_attention_heads: int = 16
    decoder_num_hidden_layers: int = 8
    mask_ratio: float = 0.75
    norm_pix_loss: bool = False

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if not 0 <= self.mask_ratio <= 1:
            raise ValueError("ViT-MAE mask ratio must be between zero and one")
        if self.mask_ratio == 0 and self.architectures != ["ViTMAEModel"]:
            raise ValueError("ViT-MAE reconstruction requires a positive mask ratio")
        if self.hidden_size % 4 or self.decoder_hidden_size % 4:
            raise ValueError("ViT-MAE position widths must be multiples of four")
        if self.architectures and self.architectures not in (["ViTMAEForPreTraining"], ["ViTMAEModel"]):
            raise ValueError("ViT-MAE requires ViTMAEModel or ViTMAEForPreTraining")

    def decoder_config(self):
        return ViTConfig(
            hidden_size=self.decoder_hidden_size, intermediate_size=self.decoder_intermediate_size,
            num_attention_heads=self.decoder_num_attention_heads, num_hidden_layers=self.decoder_num_hidden_layers,
            hidden_act=self.hidden_act, qkv_bias=self.qkv_bias, layer_norm_eps=self.layer_norm_eps,
            attention_dropout=self.attention_dropout, attn_implementation=self._attn_implementation,
        )
