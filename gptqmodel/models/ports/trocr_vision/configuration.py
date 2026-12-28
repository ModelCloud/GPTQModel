# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalize a released ViT and TrOCR decoder checkpoint."""

from torch.nn.modules.utils import _pair

from ...local import is_trocr_vision_checkpoint
from ..configuration import ModelingConfig
from ..runtime import SubConfigSpec
from ..seq_decoders.configuration import TrOCRConfig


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


class TrOCRImageTextConfig(ModelingConfig):
    model_type = "trocr_vision"
    sub_configs_defaults = {
        "encoder": SubConfigSpec(TrOCRVisionConfig),
        "decoder": SubConfigSpec(TrOCRConfig),
    }
    encoder: TrOCRVisionConfig | dict | None = None
    decoder: TrOCRConfig | dict | None = None
    is_encoder_decoder: bool = True
    tie_word_embeddings: bool | None = None
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = None
    pad_token_id: int | None = None
    decoder_start_token_id: int | None = None
    use_cache: bool | None = None

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        decoder = self.decoder
        if self.tie_word_embeddings is None:
            self.tie_word_embeddings = decoder.tie_word_embeddings
        if decoder.cross_attention_hidden_size is not None and decoder.cross_attention_hidden_size != self.encoder.hidden_size:
            raise ValueError("TrOCR cross-attention width must match the ViT encoder output")
        for key in ("bos_token_id", "eos_token_id", "pad_token_id", "decoder_start_token_id", "use_cache"):
            if getattr(self, key) is None:
                setattr(self, key, getattr(decoder, key))

    @classmethod
    def _normalized_checkpoint(cls, payload):
        if is_trocr_vision_checkpoint(payload):
            return {**payload, "model_type": cls.model_type,
                    "tie_word_embeddings": payload["decoder"].get("tie_word_embeddings")}
        return payload

    @classmethod
    def _read_config_dict(cls, src, **kwargs):
        payload, remaining = super()._read_config_dict(src, **kwargs)
        return cls._normalized_checkpoint(payload), remaining

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        return super().from_dict(cls._normalized_checkpoint(config_dict), **kwargs)
