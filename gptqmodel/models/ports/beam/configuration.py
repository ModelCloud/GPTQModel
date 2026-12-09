# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from transformers.configuration_utils import PreTrainedConfig


class BeamConfig(PreTrainedConfig):
    model_type = "beam"
    keys_to_ignore_at_inference = ["cache"]

    vocab_size: int = 151936
    hidden_size: int = 5120
    intermediate_size: int = 20480
    num_hidden_layers: int = 52
    num_attention_heads: int = 48
    num_key_value_heads: int = 8
    head_dim: int = 128
    hidden_act: str = "silu"
    rms_norm_eps: float = 1e-6
    max_position_embeddings: int = 8192
    initializer_range: float = 0.02
    attention_dropout: float = 0.0
    classifier_dropout: float | None = None
    hidden_dropout: float | None = None
    token_classification_bias: bool = True
    attention_bias: bool = False
    sliding_window: int = 512
    layer_types: list[str] | None = None
    mlp_layer_types: list[str] | None = None
    rope_parameters: dict | None = None
    use_cache: bool = True
    tie_word_embeddings: bool = False
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 2560
    n_group: int = 8
    topk_group: int = 4
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 2.5
    output_router_logits: bool = False
    final_logit_softcapping: float | None = 30.0
    pad_token_id: int | None = None
    bos_token_id: int | None = None
    eos_token_id: int | None = None

    def __post_init__(self, **kwargs):
        if self.classifier_dropout is None:
            self.classifier_dropout = 0.1 if self.hidden_dropout is None else self.hidden_dropout
        if self.layer_types is None:
            self.layer_types = ["full_attention" if (i + 1) % 6 == 0 or i == self.num_hidden_layers - 1
                                else "sliding_attention" for i in range(self.num_hidden_layers)]
        if self.mlp_layer_types is None:
            self.mlp_layer_types = ["dense" if i < 3 else "sparse" for i in range(self.num_hidden_layers)]
        if self.rope_parameters is None:
            self.rope_parameters = {"sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                                    "full_attention": None}
        super().__post_init__(**kwargs)

    @property
    def _rope_type_labels(self):
        return tuple(k for k, v in self.rope_parameters.items() if v is not None)
