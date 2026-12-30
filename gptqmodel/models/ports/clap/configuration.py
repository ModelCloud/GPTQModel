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
    num_mel_bins: int = 64
    patch_stride: list | tuple = (4, 4)


class ClapTextConfig(RobertaConfig):
    model_type = "clap_text_model"
    max_position_embeddings: int = 514
    type_vocab_size: int = 1
    use_cache: bool = False


class ClapConfig(ModelingConfig):
    model_type = "clap"
    sub_configs_defaults = {"text_config": ClapTextConfig, "audio_config": ClapAudioConfig}
    audio_config: dict | ClapAudioConfig | None = None
    text_config: dict | ClapTextConfig | None = None
    projection_dim: int = 512

    @classmethod
    def _normalize_subconfigs(cls, options):
        audio = options.get("audio_config")
        if isinstance(audio, dict):
            audio = audio.copy()
            for old, new in (("spec_size", "image_size"), ("patch_embeds_hidden_size", "embed_dim"),
                             ("patch_embed_input_channels", "num_channels"), ("num_attention_heads", "num_heads")):
                if old in audio:
                    audio[new] = audio.pop(old)
            options["audio_config"] = audio
        super()._normalize_subconfigs(options)

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        audio = self.audio_config
        if audio.enable_fusion or audio.channels != 1 or audio.image_size != 256 or audio.num_mel_bins != 64:
            raise ValueError("CLAP requires the unfused 256-square HTSAT encoder with 64 mel bins")
        if tuple(audio.patch_stride) != audio.patch_size:
            raise ValueError("CLAP requires non-overlapping audio patches")
        if self.text_config.is_decoder or self.text_config.add_cross_attention:
            raise ValueError("CLAP requires bidirectional text encoding")
