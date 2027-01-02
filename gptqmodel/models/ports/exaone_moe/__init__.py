# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""EXAONE's hybrid local-RoPE/global-NoPE decoder with shared experts."""

from torch import nn

from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..native.cohere2_moe.modeling_cohere2_moe import Cohere2MoeModel
from ..native.deepseek_v3.modeling_deepseek_v3 import (
    DeepseekV3MLP,
    DeepseekV3ModelBase,
    DeepseekV3MoE,
    DeepseekV3TopkRouter,
)
from ..native.exaone4.configuration_exaone4 import Exaone4Config
from ..native.exaone4.modeling_exaone4 import Exaone4Attn, Exaone4RMSNorm, Exaone4RotaryEmbedding
from ..native.qwen3_moe.modeling_qwen3_moe import Qwen3MoeDecoderLayer, Qwen3MoeForCausalLM, Qwen3MoeModelBase
from ..runtime import GradientCheckpointingLayer, OutputRecorder, capture_outputs


class ExaoneMoeConfig(Exaone4Config):
    model_type = "exaone_moe"
    attribute_map = {
        "num_local_experts": "num_experts",
        "n_shared_experts": "num_shared_experts",
        "n_routed_experts": "num_experts",
    }
    mlp_bias: bool | None = False
    bos_token_id: int | None = 1
    eos_token_id: int | list[int] | None = 53
    pad_token_id: int | None = 0
    first_k_dense_replace: int = 1
    mlp_layer_types: list[str] | None = None
    moe_intermediate_size: int = 1024
    num_experts: int = 64
    num_shared_experts: int = 1
    num_experts_per_tok: int = 8
    routed_scaling_factor: float = 2.5
    norm_topk_prob: bool = True
    n_group: int = 1
    topk_group: int = 1
    output_router_logits: bool = False

    def __post_init__(self, **kwargs):
        if self.mlp_layer_types is None:
            self.mlp_layer_types = [
                "dense" if i < self.first_k_dense_replace else "sparse" for i in range(self.num_hidden_layers)
            ]
        if self.layer_types is None and self.sliding_window is None:
            self.layer_types = ["full_attention"] * self.num_hidden_layers
        super().__post_init__(**kwargs)


class ExaoneMoeDecoderLayer(GradientCheckpointingLayer):
    forward = Qwen3MoeDecoderLayer.forward

    def __init__(self, config, idx):
        super().__init__()
        self.self_attn = Exaone4Attn(config, idx)
        self.input_layernorm = Exaone4RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attn_layernorm = Exaone4RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = DeepseekV3MLP(config) if config.mlp_layer_types[idx] == "dense" else DeepseekV3MoE(config)


class ExaoneMoeModel(DeepseekV3ModelBase):
    config_class = ExaoneMoeConfig
    output_class = Cohere2MoeModel.output_class
    forward = Cohere2MoeModel.forward
    no_split_modules = ["ExaoneMoeDecoderLayer"]
    _can_record_outputs = {
        "router_logits": OutputRecorder(DeepseekV3TopkRouter, index=0),
        "hidden_states": ExaoneMoeDecoderLayer,
        "attentions": Exaone4Attn,
    }

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(ExaoneMoeDecoderLayer(config, i) for i in range(config.layers_hidden))
        self.norm = Exaone4RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = Exaone4RotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()


class ExaoneMoeForCausalLM(Qwen3MoeForCausalLM):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = ExaoneMoeConfig
    no_split_modules = ExaoneMoeModel.no_split_modules
    _can_record_outputs = ExaoneMoeModel._can_record_outputs
    # Experts come from DeepseekV3Experts, decorated in modeling_deepseek_v3.
    supports_experts = True

    def __init__(self, config):
        Qwen3MoeModelBase.__init__(self, config)
        self.model = ExaoneMoeModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.vocab = config.vocab
        self.router_aux_loss_coef = 0.0
        self.routed_experts = config.experts
        self.experts_per_token = config.experts_per_token
        self.post_init()
