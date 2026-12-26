# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Configuration classes for the Intern-S2-Mobius native port."""

from __future__ import annotations

from huggingface_hub.dataclasses import strict

from gptqmodel_torch.deltanet_config import DeltaNetConfig

from ..configuration import ModelingConfig
from ..configuration_group import GroupedConfigMixin
from ..native.configuration_vision_geometry import AxialVisionConfig
from ..rope_parameters import RopeParameters
from ..runtime import PreTrainedConfig, SubConfigSpec, auto_docstring


@auto_docstring(checkpoint="internlm/Intern-S2-Mobius")
@strict
class InternS2MobiusTextConfig(GroupedConfigMixin, ModelingConfig):
    """Text decoder configuration for Intern-S2-Mobius."""

    DeltaNetConfig = DeltaNetConfig
    config_groups = {"delta_net": DeltaNetConfig}

    model_type = "interns2_mobius_text"
    base_config_key = "text_config"
    default_theta = 10_000_000.0
    ignore_keys_at_rope_validation = {"mrope_section", "mrope_interleaved"}

    vocab_size: int = 248320
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    hidden_act: str = "silu"
    max_position_embeddings: int = 32768
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-6
    use_cache: bool = True
    tie_word_embeddings: bool = False
    rope_parameters: RopeParameters | dict | None = None
    partial_rotary_factor: float = 0.25
    attention_bias: bool = False
    attention_dropout: float | int = 0.0
    attn_output_gate: bool = True
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    num_experts_per_tok: int = 8
    num_experts: int = 256
    num_blocks: int = 4
    full_attention_interval: int = 4
    decoder_sparse_step: int = 1
    norm_topk_prob: bool = True
    output_router_logits: bool = False
    router_aux_loss_coef: float = 0.001
    layer_types: list[str] | None = None
    mlp_only_layers: list[int] | tuple[int, ...] = ()
    mtp_num_hidden_layers: int = 1
    mtp_use_dedicated_embeddings: bool = False
    mtp_num_experts: int = 256
    mtp_num_experts_per_tok: int = 8
    mamba_ssm_dtype: str | None = "float32"
    pad_token_id: int | None = None
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = None

    def __post_init__(self, **kwargs):
        if self.layer_types is None:
            interval = self.full_attention_interval
            if type(interval) is not int or interval <= 0:
                raise ValueError("full_attention_interval must be a positive integer")
            self.layer_types = [
                "full_attention" if (index + 1) % interval == 0 else "linear_attention"
                for index in range(self.num_hidden_layers)
            ]
        else:
            self.layer_types = list(self.layer_types)
            if len(self.layer_types) != self.num_hidden_layers:
                raise ValueError(
                    "layer_types must contain one entry per hidden layer: "
                    f"{len(self.layer_types)} != {self.num_hidden_layers}"
                )
            if any(layer_type not in {"linear_attention", "full_attention"} for layer_type in self.layer_types):
                raise ValueError(
                    "layer_types entries must be 'linear_attention' or 'full_attention', "
                    f"got {self.layer_types!r}"
                )

        if type(self.num_blocks) is not int or self.num_blocks <= 0:
            raise ValueError("num_blocks must be a positive integer")
        if type(self.num_experts) is not int or self.num_experts <= 0:
            raise ValueError("num_experts must be a positive integer")
        if type(self.num_experts_per_tok) is not int or not 0 < self.num_experts_per_tok <= self.num_experts:
            raise ValueError("num_experts_per_tok must be positive and no greater than num_experts")

        if self.rope_parameters is None:
            rope_parameters = {}
        else:
            rope_parameters = dict(self.rope_parameters)
        rope_parameters.setdefault("rope_type", "default")
        rope_parameters.setdefault("rope_theta", self.default_theta)
        rope_parameters.setdefault("partial_rotary_factor", self.partial_rotary_factor)
        rope_parameters.setdefault("mrope_section", [11, 11, 10])
        rope_parameters.setdefault("mrope_interleaved", True)
        if "mrope_section" in rope_parameters:
            rope_parameters["mrope_section"] = list(rope_parameters["mrope_section"])
        self.rope_parameters = rope_parameters
        super().__post_init__(**kwargs)


@auto_docstring(checkpoint="internlm/Intern-S2-Mobius")
@strict
class InternS2MobiusVisionConfig(AxialVisionConfig, ModelingConfig):
    """Vision tower configuration for Intern-S2-Mobius."""

    model_type = "interns2_mobius"
    base_config_key = "vision_config"
    default_rope_type = "axial"
    attribute_map = {"num_attention_heads": "num_heads", "num_hidden_layers": "depth"}

    depth: int = 27
    deepstack_visual_indexes: list[int] | tuple[int, ...] = ()
    hidden_size: int = 1152
    hidden_act: str = "gelu_pytorch_tanh"
    intermediate_size: int = 4304
    num_heads: int = 16
    in_channels: int = 3
    patch_size: int | list[int] | tuple[int, int] = 16
    spatial_merge_size: int = 2
    temporal_patch_size: int | list[int] | tuple[int, int] = 2
    out_hidden_size: int = 3584
    num_position_embeddings: int = 2304
    initializer_range: float = 0.02
    rope_parameters: dict | None = None


@auto_docstring(checkpoint="internlm/Intern-S2-Mobius")
@strict
class InternS2MobiusConfig(ModelingConfig):
    """Composite configuration for Intern-S2-Mobius."""

    model_type = "interns2_mobius"
    sub_configs_defaults = {
        "text_config": SubConfigSpec(InternS2MobiusTextConfig),
        "vision_config": SubConfigSpec(InternS2MobiusVisionConfig, optional=True),
    }

    text_config: dict | PreTrainedConfig | None = None
    vision_config: dict | PreTrainedConfig | None = None

    image_token_id: int = 248056
    video_token_id: int = 248057
    vision_start_token_id: int = 248053
    vision_end_token_id: int = 248054
    tie_word_embeddings: bool = False

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        config_dict, _ = cls.get_config_dict(pretrained_model_name_or_path, **kwargs)
        if config_dict.get("model_type") == "interns2_mobius_text":
            return InternS2MobiusTextConfig.from_pretrained(
                pretrained_model_name_or_path, **kwargs
            )
        return super().from_pretrained(pretrained_model_name_or_path, **kwargs)


__all__ = [
    "InternS2MobiusConfig",
    "InternS2MobiusTextConfig",
    "InternS2MobiusVisionConfig",
]
