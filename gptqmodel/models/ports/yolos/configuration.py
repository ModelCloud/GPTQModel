# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..configuration import ModelingConfig


class YolosConfig(ModelingConfig):
    model_type = "yolos"
    attribute_map = {"attention_probs_dropout_prob": "attention_dropout"}
    hidden_size: int = 192
    intermediate_size: int = 768
    num_hidden_layers: int = 12
    num_attention_heads: int = 3
    num_channels: int = 3
    hidden_act: str = "gelu"
    attention_dropout: float = 0.0
    hidden_dropout_prob: float = 0.0
    layer_norm_eps: float = 1e-12
    initializer_range: float = 0.02
    image_size: tuple[int, int] | list[int] = (800, 1333)
    patch_size: int = 16
    num_detection_tokens: int = 100
    qkv_bias: bool = True
    use_mid_position_embeddings: bool = False
    auxiliary_loss: bool = False

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.use_mid_position_embeddings or not self.qkv_bias or self.auxiliary_loss:
            raise ValueError("YOLOS Tiny requires biased attention, input positions only and a single output stage")
        if self.patch_size < 1 or len(self.image_size) != 2 or min(self.image_size) < self.patch_size:
            raise ValueError("YOLOS requires a positive two-dimensional patch grid")
        if self.num_detection_tokens < 1:
            raise ValueError("YOLOS requires detection tokens")
