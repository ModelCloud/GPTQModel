# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..configuration import ModelingConfig


class SegGptConfig(ModelingConfig):
    model_type = "seggpt"
    hidden_size: int = 1024
    decoder_hidden_size: int = 64
    num_attention_heads: int = 16
    num_hidden_layers: int = 24
    image_size: tuple | list = (896, 448)
    patch_size: int = 16
    pretrain_image_size: int = 224
    intermediate_hidden_state_indices: tuple | list = (5, 11, 17, 23)
    merge_index: int = 2
    layer_norm_eps: float = 1e-6
    initializer_range: float = 0.02
    num_channels: int = 3
    qkv_bias: bool = True
    use_relative_position_embeddings: bool = True
    hidden_act: str = "gelu"
    mlp_ratio: float = 4.0
    mlp_dim: int | None = None

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        h, w = self.image_size
        if (
            self.patch_size < 1
            or h != 2 * w
            or w < self.patch_size
            or w % self.patch_size
            or self.pretrain_image_size % self.patch_size
            or self.attn_heads < 1
            or self.hidden_size % self.attn_heads
            or self.layer_norm_eps != 1e-6
            or self.num_channels != 3
            or not self.qkv_bias
            or not self.use_relative_position_embeddings
            or self.hidden_act != "gelu"
            or self.mlp_ratio != 4
            or self.mlp_dim not in (None, 4 * self.hidden_size)
        ):
            raise ValueError("Expected SegGPT RGB geometry and fused relative attention")
        taps = self.intermediate_hidden_state_indices
        if (
            not taps
            or sorted(set(taps)) != list(taps)
            or not 0 <= self.merge_index <= taps[0] <= taps[-1] < self.num_hidden_layers
        ):
            raise ValueError("SegGPT decoder taps must follow the stream merge")
