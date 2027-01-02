# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Mellum's alternating-window, per-layer dense or routed decoder."""

from torch import nn

from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..native.laguna.modeling_laguna import LagunaModel, LagunaModelBase, LagunaRotaryEmbedding
from ..native.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
from ..native.qwen3_moe.modeling_qwen3_moe import (
    Qwen3MoeDecoderLayer,
    Qwen3MoeForCausalLM,
    Qwen3MoeModelBase,
    Qwen3MoeRMSNorm,
)


class MellumConfig(Qwen3MoeConfig):
    model_type = "mellum"
    vocab_size: int = 98304
    hidden_size: int = 2304
    intermediate_size: int = 7168
    num_hidden_layers: int = 28
    max_position_embeddings: int = 131072
    moe_intermediate_size: int = 896
    num_experts: int = 64
    head_dim: int = 128
    use_sliding_window: bool = True
    sliding_window: int | None = 1024
    norm_topk_prob: bool = True
    layer_types: list[str] | None = None
    mlp_layer_types: list[str] | None = None
    num_nextn_predict_layers: int | None = None

    def __post_init__(self, **kwargs):
        if self.layer_types is None:
            self.layer_types = ["full_attention"] * self.num_hidden_layers
        if self.mlp_layer_types is None:
            self.mlp_layer_types = ["sparse"] * self.num_hidden_layers
        self.mlp_only_layers = [i for i, kind in enumerate(self.mlp_layer_types) if kind == "dense"]
        if self.rope_parameters is None:
            self.rope_parameters = {
                "full_attention": {"rope_theta": 500000.0, "rope_type": "default"},
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
            }
        super().__post_init__(**kwargs)


class MellumModelBase(Qwen3MoeModelBase, LagunaModelBase):
    """Initialize both the Qwen-style experts and per-window rotary buffers on meta reload."""

    config_class = MellumConfig


class MellumModel(MellumModelBase):
    config_class = MellumConfig
    forward = LagunaModel.forward

    def final_norm(self, x):
        # The reused LFM2 forward calls this hook; LagunaModel owns it but
        # Mellum only borrows the forward.
        return self.norm(x)

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(Qwen3MoeDecoderLayer(config, i) for i in range(config.layers_hidden))
        for kind, layer in zip(config.layer_types, self.layers, strict=True):
            if kind == "full_attention":
                layer.self_attn.sliding_window = None
        self.norm = Qwen3MoeRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = LagunaRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()


class MellumForCausalLM(Qwen3MoeForCausalLM, MellumModelBase):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = MellumConfig

    def __init__(self, config):
        MellumModelBase.__init__(self, config)
        self.model = MellumModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.vocab = config.vocab
        self.router_aux_loss_coef = config.router_aux_loss_coef
        self.routed_experts = config.local_experts
        self.experts_per_token = config.experts_per_token
        self.post_init()
