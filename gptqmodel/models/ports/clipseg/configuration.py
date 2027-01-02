# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from torch.nn.modules.utils import _pair

from ..native.clip.configuration_clip import CLIPConfig, CLIPTextConfig, CLIPVisionConfig


class CLIPSegTextConfig(CLIPTextConfig):
    model_type = "clipseg_text_model"
    bos_token_id: int = 0
    eos_token_id: int = 2


class CLIPSegVisionConfig(CLIPVisionConfig):
    model_type = "clipseg_vision_model"
    patch_size: int = 16


class CLIPSegConfig(CLIPConfig):
    model_type = "clipseg"
    sub_configs_defaults = {"text_config": CLIPSegTextConfig, "vision_config": CLIPSegVisionConfig}
    attribute_map = {"num_decoder_attn_heads": "decoder_num_attention_heads"}

    extract_layers: list[int] | tuple[int, ...] = (3, 6, 9)
    conditional_layer: int = 0
    reduce_dim: int = 64
    decoder_num_attention_heads: int = 4
    decoder_intermediate_size: int = 2048
    decoder_attention_dropout: float = 0.0
    use_complex_transposed_convolution: bool = False

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.architectures == ["CLIPSegModel"]:
            return
        if self.architectures and self.architectures != ["CLIPSegForImageSegmentation"]:
            raise ValueError("CLIPSeg requires an image segmentation checkpoint")
        if not 0 <= self.conditional_layer < len(self.extract_layers):
            raise ValueError("CLIPSeg conditional_layer must index a decoder block")
        if any(i < 0 or i >= self.vision_config.layers_hidden for i in self.extract_layers):
            raise ValueError("CLIPSeg extract_layers must index vision encoder blocks")
        if self.decoder_attn_heads <= 0 or self.reduce_dim <= 0 or self.reduce_dim % self.decoder_attn_heads:
            raise ValueError("CLIPSeg decoder heads must divide reduce_dim")
        if self.use_complex_transposed_convolution and _pair(self.vision_config.patch_size) != (16, 16):
            raise ValueError("The refined CLIPSeg decoder requires 16-pixel patches")
