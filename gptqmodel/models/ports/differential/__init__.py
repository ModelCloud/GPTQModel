# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Differential attention and BitNet dense-weight decoders."""

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import FEATURE, FLASH
from gptqmodel_torch.bitnet_ops import bitnet_input, normalize_online_source, ternary_weights
from gptqmodel_torch.diffllama_attention import DifferentialMaps
from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..native.llama.configuration_llama import LlamaConfig
from ..native.llama.modeling_llama import (
    LlamaAttn,
    LlamaDecoderLayer,
    LlamaForCausalLM,
    LlamaMLP,
    LlamaModel,
    LlamaModelBase,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
    apply_rotary_pos_emb,
    eager_attn_forward,
)
from ..runtime import GenerationMixin, GradientCheckpointingLayer
from ..runtime.parallel_plan import ParallelPlan


class DiffLlamaConfig(LlamaConfig):
    model_type = "diffllama"
    hidden_size: int = 2048
    intermediate_size: int = 8192
    num_hidden_layers: int = 16
    rms_norm_eps: float = 1e-5
    lambda_std_dev: float = 0.1


class BitNetConfig(LlamaConfig):
    model_type = "bitnet"
    vocab_size: int = 128256
    hidden_size: int = 2560
    intermediate_size: int = 6912
    num_hidden_layers: int = 30
    num_attention_heads: int = 20
    num_key_value_heads: int = 5
    hidden_act: str = "relu2"
    rms_norm_eps: float = 1e-5
    bos_token_id: int | None = 128000
    eos_token_id: int | list[int] | None = 128001
    default_theta = 500000.0
    bitnet_online: bool = False

    def __post_init__(self, **kwargs):
        metadata = kwargs.get("quantization_config")
        if isinstance(metadata, dict) and metadata.get("quant_method") == "bitnet":
            normalize_online_source(kwargs)
            self.bitnet_online = kwargs.pop("bitnet_online")
        super().__post_init__(**kwargs)


def bitnet_linear(layer, x, online):
    if not online or not isinstance(layer, nn.Linear) or getattr(layer, "_bitnet_prepared", False):
        return layer(x)
    with torch.no_grad():
        rounded = ternary_weights(layer.weight)
    if torch.is_grad_enabled() and layer.weight.requires_grad:
        # The zero residual carries the straight-through weight gradient.
        rounded.add_(layer.weight - layer.weight.detach())
    return F.linear(x, rounded, layer.bias)


class DifferentialAttn(DifferentialMaps, LlamaAttn):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.initialize_lambda(layer_idx, config.lambda_std_dev)

    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        batch, length = hidden_states.shape[:2]
        shape = (batch, length, -1, self.head_dim)
        q = self.q(hidden_states).view(shape).transpose(1, 2)
        k = self.k(hidden_states).view(shape).transpose(1, 2)
        v = self.v(hidden_states).view(shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        context, probs = self.differential_context(
            q, k, v, attention_mask, groups=self.kv_groups, eps=self.config.rms_norm_eps,
            implementation=self.config.resolved_attn,
        )
        return self.out(context.transpose(1, 2).reshape(batch, length, -1)), probs


class BitNetMLP(LlamaMLP):
    def __init__(self, config):
        super().__init__(config)
        self.online = config.bitnet_online
        self.ffn_sub_norm = LlamaRMSNorm(config.intermediate_size, config.rms_norm_eps)

    def forward(self, x):
        x = bitnet_input(x, self.online)
        x = self.act_fn(bitnet_linear(self.gate, x, self.online)) * bitnet_linear(self.up, x, self.online)
        return bitnet_linear(self.down, bitnet_input(self.ffn_sub_norm(x), self.online), self.online)


class BitNetAttn(LlamaAttn):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.online = config.bitnet_online
        self.attn_sub_norm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        batch, length = hidden_states.shape[:2]
        shape = (batch, length, -1, self.head_dim)
        x = bitnet_input(hidden_states, self.online)
        q = bitnet_linear(self.q, x, self.online).view(shape).transpose(1, 2)
        k = bitnet_linear(self.k, x, self.online).view(shape).transpose(1, 2)
        v = bitnet_linear(self.v, x, self.online).view(shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        attn = self.config.attention_plan.kernel or eager_attn_forward
        context, weights = attn(self, q, k, v, attention_mask, scaling=self.scaling,
                                     dropout=self.attention_dropout if self.training else 0.0, **kwargs)
        x = bitnet_input(self.attn_sub_norm(context.reshape(batch, length, -1)), self.online)
        return bitnet_linear(self.out, x, self.online), weights


class DecoderBlock(GradientCheckpointingLayer):
    forward = LlamaDecoderLayer.forward

    def __init__(self, config, index, attn, mlp):
        super().__init__()
        self.self_attn = attn(config, index)
        self.mlp = mlp(config)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attn_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)


class DiffLlamaModel(LlamaModelBase):
    forward = LlamaModel.forward
    config_class = DiffLlamaConfig
    attn_features = LlamaModelBase.attn_features - FLASH - {FEATURE.ATTN_FLEX}
    attn_class = DifferentialAttn
    mlp = LlamaMLP
    no_split_modules = ["DecoderBlock"]

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(DecoderBlock(config, i, self.attn_class, self.mlp) for i in range(config.layers_hidden))
        self.norm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = LlamaRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()


class BitNetModel(DiffLlamaModel):
    config_class = BitNetConfig
    attn_class = BitNetAttn
    mlp = BitNetMLP


class DiffLlamaForCausalLM(LlamaModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    forward = LlamaForCausalLM.forward
    _tied_weights_keys = LlamaForCausalLM._tied_weights_keys
    parallel_defaults = ParallelPlan.lm_head(fsdp=False)
    config_class = DiffLlamaConfig
    attn_features = LlamaModelBase.attn_features - FLASH - {FEATURE.ATTN_FLEX}
    backbone = DiffLlamaModel
    no_split_modules = ["DecoderBlock"]

    def __init__(self, config):
        super().__init__(config)
        self.model = self.backbone(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()


class BitNetForCausalLM(DiffLlamaForCausalLM):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = BitNetConfig
    backbone = BitNetModel
