# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..backbone import backbone_indices
from ..vit.configuration import ViTConfig


class DINOv3ViTConfig(ViTConfig):
    model_type = "dinov3_vit"
    hidden_size: int = 384
    num_attention_heads: int = 6
    intermediate_size: int = 1536
    layer_norm_eps: float = 1e-5
    num_register_tokens: int = 4
    rope_theta: float = 100.0
    layerscale_value: float = 1.0
    use_gated_mlp: bool = False
    query_bias: bool = True
    key_bias: bool = False
    value_bias: bool = True
    proj_bias: bool = True
    mlp_bias: bool = True
    out_indices: list | None = None
    out_features: list | None = None
    apply_layernorm: bool = True
    reshape_hidden_states: bool = True

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.architectures and self.architectures not in (["DINOv3ViTModel"], ["DINOv3ViTBackbone"]):
            raise ValueError("DINOv3 ViT requires the standalone image feature model or backbone")
        if self.use_gated_mlp or not self.mlp_bias or not self.proj_bias or not self.query_bias or not self.value_bias or not self.qkv_bias:
            raise ValueError("DINOv3 ViT requires an ungated MLP and biased query, value, output and MLP projections")
        if self.hidden_size % (4 * self.attn_heads) or self.rope_theta <= 0 or self.num_register_tokens < 0:
            raise ValueError("DINOv3 ViT requires four rotary lanes per frequency and nonnegative register count")
        names = ["stem", *(f"stage{i + 1}" for i in range(self.layers_hidden))]
        self.out_indices = list(backbone_indices(names, self.out_features, self.out_indices))
        self.out_features = [names[i] for i in self.out_indices]
