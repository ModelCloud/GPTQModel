# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Configuration for the original IDEFICS Flamingo architecture."""

from huggingface_hub.dataclasses import strict

from ..configuration import ModelingConfig
from ..native.clip.configuration_clip import CLIPVisionConfig
from ..native.llama.configuration_llama import LlamaConfig


@strict
class IdeficsVisionConfig(CLIPVisionConfig):
    model_type = "idefics_vision"
    attribute_map = {"embed_dim": "hidden_size"}
    hidden_size: int = 768
    intermediate_size: int = 5120
    num_hidden_layers: int = 32
    num_attention_heads: int = 16
    patch_size: int = 14
    hidden_act: str = "gelu"

    def __init__(self, *, embed_dim=None, **kwargs):
        if embed_dim is not None:
            if "hidden_size" in kwargs and kwargs["hidden_size"] != embed_dim:
                raise ValueError("IDEFICS vision embed_dim and hidden_size must agree")
            kwargs["hidden_size"] = embed_dim
        super().__init__(**kwargs)

    def to_dict(self):
        values = super().to_dict()
        values["embed_dim"] = values.pop("hidden_size")
        return values


class IdeficsPerceiverConfig(ModelingConfig):
    model_type = "idefics_perceiver"
    attribute_map = {
        "resampler_depth": "num_hidden_layers",
        "resampler_n_heads": "num_attention_heads",
        "resampler_n_latents": "num_latents",
        "resampler_head_dim": "head_dim",
    }

    num_hidden_layers: int = 6
    num_attention_heads: int = 16
    num_latents: int = 64
    head_dim: int = 96
    qk_layer_norms_perceiver: bool = False

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if min(self.layers_hidden, self.attention_heads, self.latents, self.head_dim) <= 0:
            raise ValueError("IDEFICS Perceiver depth, latent count and attention dimensions must be positive")

    def to_dict(self):
        values = super().to_dict()
        for release, configured in self._checkpoint_aliases.items():
            values[release] = values.pop(configured)
        return values


@strict
class IdeficsConfig(LlamaConfig):
    model_type = "idefics"
    base_model_tp_plan = None
    base_model_pp_plan = None
    attribute_map = {"additional_vocab_size": "additional_vocab"}
    sub_configs_defaults = {
        "vision_config": IdeficsVisionConfig,
        "perceiver_config": IdeficsPerceiverConfig,
    }

    _subconfig_type_aliases = {"perceiver_config": {"idefics_perciever": "idefics_perceiver"}}

    vision_config: IdeficsVisionConfig | dict | None = None
    perceiver_config: IdeficsPerceiverConfig | dict | None = None
    additional_vocab: int = 0
    cross_layer_interval: int = 1
    qk_layer_norms: bool = False
    dropout: float = 0.0
    alpha_type: str = "float"
    alpha_initializer: str = "zeros"
    alphas_initializer_range: float = 0.0
    use_resampler: bool = False
    pad_token_id: int | None = 0

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.architectures and "IdeficsForVisionText2Text" not in self.architectures:
            raise ValueError("GPT-QModel requires an IDEFICS image-to-text generation checkpoint")
        if self.cross_layer_interval <= 0 or self.layers_hidden % self.cross_layer_interval:
            raise ValueError("IDEFICS cross-attention interval must divide the number of decoder layers")
        if self.key_value_heads != self.attention_heads or self.head_dim * self.attention_heads != self.hidden_size:
            raise ValueError("IDEFICS requires full-width multihead self-attention")
        if self.additional_vocab < 0:
            raise ValueError("IDEFICS additional vocabulary must be nonnegative")
        if self.alpha_type not in {"float", "vector"}:
            raise ValueError("IDEFICS alpha_type must be float or vector")
        if self.alpha_initializer not in {"zeros", "ones", "normal", "gaussian", "random"}:
            raise ValueError("Invalid IDEFICS gate initializer")
        self.attention_dropout = self.dropout

    def to_dict(self):
        values = super().to_dict()
        values["additional_vocab_size"] = values.pop("additional_vocab")
        return values
