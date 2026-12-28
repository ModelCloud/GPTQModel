# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalize the Donut Swin and mBART checkpoint composition."""

from ...local import is_donut_vision_checkpoint
from ..configuration import ModelingConfig
from ..runtime import SubConfigSpec
from ..seq_decoders.configuration import MBartConfig


class DonutVisionConfig(ModelingConfig):
    model_type = "donut-swin"
    attribute_map = {
        "activation_function": "hidden_act", "dropout": "hidden_dropout_prob",
        "attention_dropout": "attention_probs_dropout_prob",
    }
    image_size: int | list | tuple = (2560, 1920)
    patch_size: int | list | tuple = 4
    embed_dim: int = 128
    depths: list | tuple = (2, 2, 14, 2)
    num_heads: list | tuple = (4, 8, 16, 32)
    num_channels: int = 3
    window_size: int = 10
    mlp_ratio: float = 4.0
    qkv_bias: bool = True
    hidden_act: str = "gelu"
    hidden_dropout_prob: float = 0.0
    attention_probs_dropout_prob: float = 0.0
    drop_path_rate: float = 0.1
    layer_norm_eps: float = 1e-5
    initializer_range: float = 0.02
    use_absolute_embeddings: bool = False

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.use_absolute_embeddings:
            raise ValueError("Donut document checkpoints use relative window positions")
        if (not self.depths or len(self.depths) != len(self.heads) or min(self.depths) < 1
                or min(self.heads) < 1 or self.window_size < 1 or self.embed_dim < 1):
            raise ValueError("Invalid Donut vision stage geometry")
        if any((self.embed_dim << stage) % heads for stage, heads in enumerate(self.heads)):
            raise ValueError("Donut stage width must be divisible by its attention head count")
        if not 0 <= self.drop_path_rate < 1:
            raise ValueError("Donut drop path rate must be in [0, 1)")
        patch = (self.patch_size, self.patch_size) if isinstance(self.patch_size, int) else tuple(self.patch_size)
        if len(patch) != 2 or min(patch) < 1:
            raise ValueError("Donut expects two positive patch dimensions")
        self.patch_size = patch
        self.hidden_size = self.embed_dim << (len(self.depths) - 1)


class DonutConfig(ModelingConfig):
    model_type = "donut"
    sub_configs_defaults = {
        "encoder": SubConfigSpec(DonutVisionConfig),
        "decoder": SubConfigSpec(MBartConfig, init_kwargs={"decoder_layers": 4, "d_model": 1024}),
    }
    encoder: DonutVisionConfig | dict | None = None
    decoder: MBartConfig | dict | None = None
    is_encoder_decoder: bool = True
    tie_word_embeddings: bool | None = None
    use_cache: bool | None = None
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = None
    pad_token_id: int | None = None
    decoder_start_token_id: int | None = None

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        decoder = self.decoder
        if decoder.cross_attention_hidden_size is not None:
            raise ValueError("Donut's mBART decoder expects cross-attention at its hidden width")
        # The generic released wrapper disables top-level tying while its mBART
        # owner shares the embeddings and LM head. Move that policy with the head.
        if self.tie_word_embeddings is None:
            self.tie_word_embeddings = decoder.tie_word_embeddings
        if self.use_cache is None:
            self.use_cache = decoder.use_cache
        self.bos_token_id = decoder.bos_token_id if self.bos_token_id is None else self.bos_token_id
        self.eos_token_id = decoder.eos_token_id if self.eos_token_id is None else self.eos_token_id
        self.pad_token_id = decoder.pad_token_id if self.pad_token_id is None else self.pad_token_id

    @classmethod
    def _normalize_subconfigs(cls, options):
        decoder = options.get("decoder")
        if isinstance(decoder, dict):
            decoder = decoder.copy()
            # mBART serializes its unused encoder depth in the generic layer-count alias.
            if "decoder_layers" in decoder:
                decoder.pop("num_hidden_layers", None)
            if "decoder_attention_heads" in decoder:
                decoder.pop("num_attention_heads", None)
            options["decoder"] = decoder
        super()._normalize_subconfigs(options)

    @classmethod
    def _normalized_checkpoint(cls, payload):
        if not is_donut_vision_checkpoint(payload):
            return payload
        return {**payload, "model_type": cls.model_type,
                "tie_word_embeddings": payload["decoder"].get("tie_word_embeddings")}

    @classmethod
    def _read_config_dict(cls, src, **kwargs):
        payload, remaining = super()._read_config_dict(src, **kwargs)
        return cls._normalized_checkpoint(payload), remaining

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        return super().from_dict(cls._normalized_checkpoint(config_dict), **kwargs)
