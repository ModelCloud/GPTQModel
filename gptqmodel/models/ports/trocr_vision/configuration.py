# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalize a released ViT and TrOCR decoder checkpoint."""

from torch.nn.modules.utils import _pair

from ...local import is_trocr_vision_checkpoint
from ..configuration import ModelingConfig
from ..runtime import SubConfigSpec
from ..seq_decoders.configuration import TrOCRConfig
from ..vision_encoder_decoder import VisionEncoderDecoderConfig


class TrOCRVisionConfig(ModelingConfig):
    model_type = "vit"
    attribute_map = {
        "dropout": "hidden_dropout_prob",
        "attention_dropout": "attention_probs_dropout_prob",
    }
    image_size: int | list | tuple = 384
    patch_size: int | list | tuple = 16
    num_channels: int = 3
    hidden_size: int = 768
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    intermediate_size: int = 3072
    hidden_act: str = "gelu"
    hidden_dropout_prob: float = 0.0
    attention_probs_dropout_prob: float = 0.0
    layer_norm_eps: float = 1e-12
    initializer_range: float = 0.02
    qkv_bias: bool = False

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        self.image_size = tuple(_pair(self.image_size))
        self.patch_size = tuple(_pair(self.patch_size))
        if (len(self.image_size) != 2 or len(self.patch_size) != 2 or min(*self.image_size, *self.patch_size) < 1
                or any(size % patch for size, patch in zip(self.image_size, self.patch_size, strict=True))):
            raise ValueError("TrOCR image dimensions must be positive multiples of the patch dimensions")


class TrOCRImageTextConfig(VisionEncoderDecoderConfig):
    model_type = "trocr_vision"
    sub_configs_defaults = {
        "encoder": SubConfigSpec(TrOCRVisionConfig),
        "decoder": SubConfigSpec(TrOCRConfig),
    }
    encoder: TrOCRVisionConfig | dict | None = None
    decoder: TrOCRConfig | dict | None = None
    _matches_checkpoint = staticmethod(is_trocr_vision_checkpoint)

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        decoder = self.decoder
        if decoder.cross_attention_hidden_size is not None and decoder.cross_attention_hidden_size != self.encoder.hidden_size:
            raise ValueError("TrOCR cross-attention width must match the ViT encoder output")
