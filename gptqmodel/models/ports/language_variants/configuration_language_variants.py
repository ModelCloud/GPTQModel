# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint configurations for families sharing existing package-owned decoders."""

from ..native.deepseek_v3.configuration_deepseek_v3 import DeepseekV3Config
from ..native.glm4_moe.configuration_glm4_moe import Glm4MoeConfig
from ..native.llama.configuration_llama import LlamaConfig


class InternLM3Config(LlamaConfig):
    model_type = "internlm3"
    attribute_map = {"qkv_bias": "attention_bias", "bias": "mlp_bias"}

    vocab_size: int = 128512
    intermediate_size: int = 10240
    num_hidden_layers: int = 48
    num_key_value_heads: int = 2
    head_dim: int = 128
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-5
    pad_token_id: int = 2

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.attention_bias != self.mlp_bias:
            raise ValueError("InternLM3 requires qkv_bias and bias to agree")


class IQuestCoderConfig(LlamaConfig):
    model_type = "iquestcoder"
    vocab_size: int = 76800
    hidden_size: int = 5120
    intermediate_size: int = 27648
    num_hidden_layers: int = 80
    num_attention_heads: int = 40
    num_key_value_heads: int = 8
    head_dim: int = 128
    max_position_embeddings: int = 131072
    rms_norm_eps: float = 1e-5


class _GroupedMoEConfig(Glm4MoeConfig):
    attribute_map = {
        **Glm4MoeConfig._checkpoint_aliases,
        "num_experts": "n_routed_experts",
        "num_shared_experts": "n_shared_experts",
        "use_qkv_bias": "attention_bias",
    }
    head_dim: int = 64
    num_experts_per_tok: int = 6
    routed_scaling_factor: float = 2.5
    rms_norm_eps: float = 1e-6
    use_qk_norm: bool = True
    num_mtp_layers: int = 0
    pad_token_id: int = 0

    def __post_init__(self, **kwargs):
        kwargs.setdefault("partial_rotary_factor", 1.0)
        super().__post_init__(**kwargs)


class Param2MoeConfig(_GroupedMoEConfig):
    model_type = "param2moe"
    default_theta = 500000.0
    vocab_size: int = 128000
    hidden_size: int = 2048
    intermediate_size: int = 9216
    num_hidden_layers: int = 21
    num_attention_heads: int = 32
    max_position_embeddings: int = 32768
    tie_word_embeddings: bool = True
    moe_intermediate_size: int = 2048
    n_shared_experts: int = 2
    n_routed_experts: int = 64
    eos_token_id: int = 3


class SarvamMoEConfig(_GroupedMoEConfig):
    model_type = "sarvam_moe"
    default_theta = 8000000.0
    vocab_size: int = 262144
    intermediate_size: int = 8192
    num_hidden_layers: int = 19
    num_attention_heads: int = 64
    num_key_value_heads: int = 4
    initializer_range: float = 0.006
    moe_intermediate_size: int = 1024
    eos_token_id: int = 1


class SarvamMLAConfig(DeepseekV3Config):
    model_type = "sarvam_mla"
    attribute_map = {
        **DeepseekV3Config._checkpoint_aliases,
        "num_experts": "n_routed_experts",
        "num_shared_experts": "n_shared_experts",
    }
    vocab_size: int = 262144
    hidden_size: int = 4096
    intermediate_size: int = 16384
    num_hidden_layers: int = 32
    num_attention_heads: int = 64
    n_routed_experts: int = 128
    num_key_value_heads: int | None = None
    q_lora_rank: int | None = None
    n_group: int = 1
    topk_group: int = 1
    first_k_dense_replace: int = 1
    initializer_range: float = 0.006
    num_mtp_layers: int = 0

    def __post_init__(self, **kwargs):
        # The release's head_dim includes the compressed KV representation. RoPE
        # uses only qk_rope_head_dim, which the local DeepSeek decoder derives.
        kwargs.pop("head_dim", None)
        scaling = kwargs.get("rope_scaling")
        if scaling and scaling.get("type") == "deepseek_yarn":
            scaling = dict(scaling)
            del scaling["type"]
            kwargs["rope_scaling"] = {**scaling, "rope_type": "yarn"}
        super().__post_init__(**kwargs)
