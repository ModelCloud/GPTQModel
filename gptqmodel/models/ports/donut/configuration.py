# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalize the Donut Swin and mBART checkpoint composition."""

from ...local import is_donut_vision_checkpoint
from ..configuration import ModelingConfig
from ..runtime import SubConfigSpec
from ..seq_decoders.configuration import MBartConfig
from ..vision_encoder_decoder import VisionEncoderDecoderConfig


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


class DonutConfig(VisionEncoderDecoderConfig):
    model_type = "donut"
    sub_configs_defaults = {
        "encoder": SubConfigSpec(DonutVisionConfig),
        "decoder": SubConfigSpec(MBartConfig, init_kwargs={"decoder_layers": 4, "d_model": 1024}),
    }
    encoder: DonutVisionConfig | dict | None = None
    decoder: MBartConfig | dict | None = None
    _matches_checkpoint = staticmethod(is_donut_vision_checkpoint)

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        decoder = self.decoder
        if decoder.cross_attention_hidden_size is not None:
            raise ValueError("Donut's mBART decoder expects cross-attention at its hidden width")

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
