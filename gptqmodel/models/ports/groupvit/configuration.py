# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..native.clip.configuration_clip import CLIPConfig, CLIPTextConfig, CLIPVisionConfig


class GroupViTVisionConfig(CLIPVisionConfig):
    model_type = "groupvit_vision_model"
    depths: list[int] | tuple[int, ...] = (6, 3, 3)
    num_group_tokens: list[int] | tuple[int, ...] = (64, 8, 0)
    num_output_groups: list[int] | tuple[int, ...] = (64, 8, 8)
    assign_mlp_ratio: list[float] | tuple[float, ...] = (0.5, 4)
    assign_eps: float = 1.0
    hidden_act: str = "gelu"
    hidden_size: int = 384
    intermediate_size: int = 1536
    patch_size: int = 16
    num_attention_heads: int = 6

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if (
            len(self.depths) != 3
            or min(self.depths) < 1
            or len(self.num_group_tokens) != 3
            or min(self.num_group_tokens[:2]) <= 0
            or self.assign_eps <= 0
            or len(self.assign_mlp_ratio) != 2
            or int(self.hidden_size * self.assign_mlp_ratio[1]) != self.intermediate_size
            or self.num_group_tokens[-1] != 0
            or list(self.num_output_groups) != [*self.num_group_tokens[:2], self.num_group_tokens[1]]
        ):
            raise ValueError("GroupViT requires two grouping stages and one pooling stage")


class GroupViTTextConfig(CLIPTextConfig):
    model_type = "groupvit_text_model"
    hidden_size: int = 256
    intermediate_size: int = 1024
    num_attention_heads: int = 4
    eos_token_id: int = 2


class GroupViTConfig(CLIPConfig):
    model_type = "groupvit"
    sub_configs_defaults = {"text_config": GroupViTTextConfig, "vision_config": GroupViTVisionConfig}
    projection_dim: int = 256
    projection_intermediate_dim: int = 4096
