# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..configuration import ModelingConfig
from ..native.roberta.configuration_roberta import RobertaConfig
from ..swin.configuration import SwinConfig


class ClapAudioConfig(SwinConfig):
    model_type = "clap_audio_model"
    image_size: int = 256
    num_channels: int = 1
    num_heads: list | tuple = (4, 8, 16, 32)
    window_size: int = 8
    enable_fusion: bool = False
    projection_dim: int = 512
    projection_hidden_act: str = "relu"
    num_mel_bins: int = 64
    patch_stride: list | tuple = (4, 4)

    @classmethod
    def _normalize_subconfigs(cls, options):
        for old, new in (("spec_size", "image_size"), ("patch_embeds_hidden_size", "embed_dim"),
                         ("patch_embed_input_channels", "num_channels"), ("num_attention_heads", "num_heads")):
            if old in options:
                options[new] = options.pop(old)
        super()._normalize_subconfigs(options)

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.channels != 1 or self.image_size != 256 or self.num_mel_bins != 64:
            raise ValueError("CLAP requires the 256-square HTSAT encoder with 64 mel bins")
        if tuple(self.patch_stride) != self.patch_size:
            raise ValueError("CLAP requires non-overlapping audio patches")


class ClapTextConfig(RobertaConfig):
    projection_dim: int = 512
    projection_hidden_act: str = "relu"
    model_type = "clap_text_model"
    max_position_embeddings: int = 514
    type_vocab_size: int = 1
    use_cache: bool = False

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.is_decoder or self.add_cross_attention:
            raise ValueError("CLAP requires bidirectional text encoding")


class ClapConfig(ModelingConfig):
    model_type = "clap"
    sub_configs_defaults = {"text_config": ClapTextConfig, "audio_config": ClapAudioConfig}
    audio_config: dict | ClapAudioConfig | None = None
    text_config: dict | ClapTextConfig | None = None
    projection_dim: int = 512
