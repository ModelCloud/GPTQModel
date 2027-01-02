# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MiniCPM5's gated attention and mixed dense/routed decoder."""

from dataclasses import field

import torch
from torch import nn

from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..configuration import ModelingConfig
from ..native.glm4_moe.modeling_glm4_moe import (
    Glm4MoeDecoderLayer,
    Glm4MoeForCausalLM,
    Glm4MoeMLP,
    Glm4MoeModel,
    Glm4MoeModelBase,
    Glm4MoeMoE,
    Glm4MoeRMSNorm,
    Glm4MoeTopkRouter,
)
from ..native.llama.modeling_llama import LlamaRotaryEmbedding, apply_rotary_pos_emb, eager_attn_forward
from ..runtime import GradientCheckpointingLayer, OutputRecorder, capture_outputs


class MiniCPM5MoeConfig(ModelingConfig):
    model_type = "minicpm5_moe"
    attribute_map = {"num_local_experts": "n_routed_experts"}
    vocab_size: int = 130560
    hidden_size: int = 2048
    intermediate_size: int = 8192
    num_hidden_layers: int = 28
    num_attention_heads: int = 32
    num_key_value_heads: int = 2
    head_dim: int = 128
    hidden_act: str = "silu"
    max_position_embeddings: int = 524288
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-6
    use_cache: bool = True
    tie_word_embeddings: bool = False
    rope_parameters: dict | None = None
    default_theta = 5000000.0
    attention_bias: bool = False
    attention_dropout: float = 0.0
    moe_intermediate_size: int = 512
    mlp_bias: bool | None = False
    n_routed_experts: int = 160
    n_shared_experts: int = 1
    num_experts_per_tok: int = 16
    n_group: int = 1
    topk_group: int = 1
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 3.66
    output_router_logits: bool = False
    mlp_layer_types: list[str] | None = None
    pad_token_id: int = 1
    bos_token_id: int = 0
    eos_token_id: list[int] | int | None = field(default_factory=lambda: [1, 130073])

    def __post_init__(self, **kwargs):
        dense = kwargs.pop("first_k_dense_replace", 1)
        if not kwargs.pop("use_gated_attention", True):
            raise ValueError("MiniCPM5 MoE requires gated attention")
        if self.mlp_layer_types is None:
            self.mlp_layer_types = ["dense" if i < dense else "sparse" for i in range(self.num_hidden_layers)]
        if len(self.mlp_layer_types) != self.num_hidden_layers or set(self.mlp_layer_types) - {"dense", "sparse"}:
            raise ValueError("mlp_layer_types must specify dense or sparse for every decoder layer")
        super().__post_init__(**kwargs)


class MiniCPM5Attn(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.kv_groups = config.attn_heads // config.kv_heads
        self.scaling = self.head_dim**-0.5
        self.is_causal = True
        query_width = self.head_dim * config.attn_heads
        kv_width = self.head_dim * config.kv_heads
        self.q_gate_proj = nn.Linear(config.hidden_size, query_width * 2, bias=config.attention_bias)
        self.k = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.v = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.out = nn.Linear(query_width, config.hidden_size, bias=config.attention_bias)

    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        batch, length, _ = hidden_states.shape
        q, gate = self.q_gate_proj(hidden_states).view(batch, length, -1, 2 * self.head_dim).chunk(2, dim=-1)
        kv_shape = (batch, length, -1, self.head_dim)
        k = self.k(hidden_states).view(kv_shape).transpose(1, 2)
        v = self.v(hidden_states).view(kv_shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q.transpose(1, 2), k, *position_embeddings)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        attn = self.config.attention_plan.kernel or eager_attn_forward
        result, weights = attn(
            self,
            q,
            k,
            v,
            attention_mask,
            scaling=self.scaling,
            dropout=self.config.attention_dropout if self.training else 0.0,
            **kwargs,
        )
        return self.out((result * gate.sigmoid()).reshape(batch, length, -1)), weights


class MiniCPM5MoeTopkRouter(Glm4MoeTopkRouter):
    def forward(self, hidden_states):
        device_type = hidden_states.device.type if isinstance(hidden_states.device.type, str) else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            return super().forward(hidden_states)


class MiniCPM5MoeMoE(Glm4MoeMoE):
    router_class = MiniCPM5MoeTopkRouter


class MiniCPM5DecoderLayer(Glm4MoeDecoderLayer):
    def __init__(self, config, layer_idx):
        GradientCheckpointingLayer.__init__(self)
        self.self_attn = MiniCPM5Attn(config, layer_idx)
        self.mlp = MiniCPM5MoeMoE(config) if config.mlp_layer_types[layer_idx] == "sparse" else Glm4MoeMLP(config)
        self.input_layernorm = Glm4MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attn_layernorm = Glm4MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class MiniCPM5MoeModel(Glm4MoeModel):
    _keys_to_ignore_on_load_unexpected = []
    config_class = MiniCPM5MoeConfig
    no_split_modules = ["MiniCPM5DecoderLayer"]
    _can_record_outputs = {
        "hidden_states": MiniCPM5DecoderLayer,
        "attentions": MiniCPM5Attn,
        "router_logits": OutputRecorder(MiniCPM5MoeTopkRouter, index=0),
    }

    def __init__(self, config):
        Glm4MoeModelBase.__init__(self, config)
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(MiniCPM5DecoderLayer(config, i) for i in range(config.layers_hidden))
        self.norm = Glm4MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = LlamaRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()


class MiniCPM5MoeForCausalLM(Glm4MoeForCausalLM):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = MiniCPM5MoeConfig
    no_split_modules = MiniCPM5MoeModel.no_split_modules
    _can_record_outputs = MiniCPM5MoeModel._can_record_outputs
    _keys_to_ignore_on_load_unexpected = []

    def __init__(self, config):
        Glm4MoeModelBase.__init__(self, config)
        self.model = MiniCPM5MoeModel(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()
