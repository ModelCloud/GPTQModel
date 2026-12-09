# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from transformers import PreTrainedConfig

from ..kolibri1_1.configuration import Kolibri1_1Config
from ..native.deepseek_v3.configuration_deepseek_v3 import DeepseekV3Config
from ..native.gemma2.configuration_gemma2 import Gemma2Config
from ..native.llama.configuration_llama import LlamaConfig


class ArceeConfig(LlamaConfig):
    model_type = "arcee"
    hidden_size: int = 2560
    intermediate_size: int = 18432
    hidden_act: str = "relu2"
    max_position_embeddings: int = 4096
    rms_norm_eps: float = 1e-5
    bos_token_id: int = 128000
    eos_token_id: int = 128001


class MinistralConfig(LlamaConfig):
    model_type = "ministral"
    intermediate_size: int = 14336
    num_key_value_heads: int = 8
    max_position_embeddings: int = 131072
    sliding_window: int | None = 4096
    layer_types: list | None = None

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        from ...local import is_legacy_ministral

        if is_legacy_ministral(config_dict):
            config_dict = {**config_dict, "model_type": cls.model_type}
        return super().from_dict(config_dict, **kwargs)

    def __post_init__(self, **kwargs):
        if self.layer_types is None:
            kind = "sliding_attention" if self.sliding_window else "full_attention"
            self.layer_types = [kind] * self.num_hidden_layers
        super().__post_init__(**kwargs)


class VaultGemmaConfig(Gemma2Config):
    model_type = "vaultgemma"


class HyperCLOVAXConfig(LlamaConfig):
    model_type = "hyperclovax"
    embedding_multiplier: float = 1.0
    logits_scaling: float = 1.0
    residual_multiplier: float = 1.0
    use_post_norm: bool = True
    attention_multiplier: float | None = None

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.attention_multiplier is None:
            self.attention_multiplier = self.head_dim**-0.5


class NemotronConfig(LlamaConfig):
    model_type = "nemotron"
    vocab_size: int = 256000
    hidden_size: int = 6144
    intermediate_size: int = 24576
    num_attention_heads: int = 48
    hidden_act: str = "relu2"
    max_position_embeddings: int = 4096
    initializer_range: float = 0.0134
    norm_eps: float = 1e-5
    bos_token_id: int = 2
    eos_token_id: int = 3

    def __post_init__(self, **kwargs):
        if not self.rope_parameters or "partial_rotary_factor" not in self.rope_parameters:
            kwargs.setdefault("partial_rotary_factor", 0.5)
        super().__post_init__(**kwargs)


class AXK1Config(DeepseekV3Config):
    model_type = "axk1"
    vocab_size: int = 163840
    num_attention_heads: int = 64
    num_key_value_heads: int | None = None
    n_routed_experts: int = 192
    max_position_embeddings: int = 32768
    bos_token_id: int = 163691
    eos_token_id: int = 163691
    num_mtp_layers: int = 0
    first_k_dense_replace: int = 1
    mlp_layer_types: list | None = None

    def __post_init__(self, **kwargs):
        kwargs.pop("head_dim", None)
        if self.mlp_layer_types is None:
            self.mlp_layer_types = [
                "dense" if i < self.first_k_dense_replace else "sparse" for i in range(self.num_hidden_layers)
            ]
        super().__post_init__(**kwargs)


class YoutuConfig(PreTrainedConfig):
    model_type = "youtu"
    mlp_bias: bool | None = False
    pad_token_id: int | None = None
    kv_lora_rank: int = 512
    q_lora_rank: int | None = 1536
    qk_rope_head_dim: int = 64
    qk_nope_head_dim: int = 128
    v_head_dim: int = 128
    hidden_act: str = "silu"
    rms_norm_eps: float = 1e-6
    use_cache: bool = True
    rope_parameters: dict | None = None
    rope_interleave: bool = True
    attention_bias: bool = False
    attention_dropout: float = 0.0
    vocab_size: int = 128256
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 32
    num_attention_heads: int = 16
    num_key_value_heads: int | None = None
    max_position_embeddings: int = 131072
    bos_token_id: int = 128000
    eos_token_id: int = 128001
    initializer_range: float | None = None
    embedding_initializer_range: float | None = None
    tie_word_embeddings: bool = True
    num_mtp_layers: int = 0

    def __post_init__(self, **kwargs):
        if self.initializer_range is None:
            self.initializer_range = (self.hidden_size * 1.25) ** -0.5
        if self.embedding_initializer_range is None:
            self.embedding_initializer_range = 2 * self.initializer_range
        kwargs.pop("head_dim", None)
        self.head_dim = self.qk_rope_head_dim
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        self.first_k_dense_replace = kwargs.pop("first_k_dense_replace", self.num_hidden_layers)
        self.mlp_layer_types = kwargs.pop("mlp_layer_types", None) or [
            "dense" if i < self.first_k_dense_replace else "sparse" for i in range(self.num_hidden_layers)
        ]
        super().__post_init__(**kwargs)


class Kolibri1Config(Kolibri1_1Config):
    model_type = "kolibri1"

    def __post_init__(self, **kwargs):
        if self.layer_types is None:
            self.layer_types = [
                "full_attention" if i % 5 == 4 else "sliding_attention" for i in range(self.num_hidden_layers)
            ]
        self.mlp_only_layers = []
        super().__post_init__(**kwargs)
