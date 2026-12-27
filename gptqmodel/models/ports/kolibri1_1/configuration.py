
from ..configuration import ModelingConfig


# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0


class Kolibri1_1Config(ModelingConfig):
    model_type = "kolibri1_1"
    attribute_map = {
        "num_experts": "num_local_experts",
        "n_routed_experts": "num_local_experts",
    }
    mlp_bias: bool | None = False
    pad_token_id: int | None = None
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = None
    vocab_size: int = 128000
    hidden_size: int = 2560
    num_hidden_layers: int = 50
    num_attention_heads: int = 48
    num_key_value_heads: int = 4
    head_dim: int = 128
    hidden_act: str = "silu"
    max_position_embeddings: int = 262144
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-6
    use_cache: bool = True
    tie_word_embeddings: bool = False
    rope_parameters: dict | None = None
    sliding_window: int = 513
    attention_dropout: float = 0.0
    num_experts: int = 384
    num_experts_per_tok: int = 6
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    norm_topk_prob: bool = False
    output_router_logits: bool = False
    layer_types: list | None = None
    index_layers: list | None = None
    kv_source_layers: list | None = None
    index_topk: int = 2048
    index_pool_size: int = 16384
    index_compression: int = 16
    index_num_heads: int = 12
    index_num_local_tokens: int = 128
    index_num_sink_tokens: int = 8
    mlp_only_layers: list | None = None
    mlp_only_intermediate_size: int = 3584

    def __post_init__(self, **kwargs):
        layers = range(self.num_hidden_layers)
        if self.layer_types is None:
            self.layer_types = ["indexed_attention" if i % 5 == 4 else "sliding_attention" for i in layers]
        if self.mlp_only_layers is None:
            self.mlp_only_layers = list(layers[:2])
        if self.index_layers is None:
            self.index_layers = [i for i in (4, 14, 19, 29) if i in layers]
        if self.kv_source_layers is None:
            source = None
            self.kv_source_layers = []
            for i, kind in enumerate(self.layer_types):
                if kind == "indexed_attention":
                    if i in (4, 19, 24, 29) or source is None:
                        source = i
                    self.kv_source_layers.append(4 if i == 49 else source)
                else:
                    self.kv_source_layers.append(i)
        if self.rope_parameters is None:
            self.rope_parameters = {"rope_type": "default", "rope_theta": 10000.0}
        super().__post_init__(**kwargs)
