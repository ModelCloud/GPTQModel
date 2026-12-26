# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CodeGen decoder and task heads implemented for GPTQModel."""

import torch
from torch import nn
from ...runtime import GenerationMixin

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.gptj_ops import apply_rotary_pos_emb as apply_rotary_pos_emb
from gptqmodel_torch.gptj_ops import create_sinusoidal_positions as create_sinusoidal_positions
from gptqmodel_torch.gptj_ops import eager_attention_forward as eager_attention_forward
from gptqmodel_torch.gptj_ops import rotate_every_two as rotate_every_two

from ...runtime import ALL_ATTENTION_FUNCTIONS, GradientCheckpointingLayer
from ..auto import NativePreTrainedModel
from ..gptj.modeling_gptj import GPTJBlock, GPTJForCausalLM, GPTJModel
from .configuration_codegen import CodeGenConfig
from ...runtime import initialization as init


class CodeGenRotaryEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.max_positions = config.n_positions
        self.pos_embd_dim = config.rotary_dim or config.n_embd
        self.register_buffer(
            "embed_positions", create_sinusoidal_positions(self.max_positions, self.pos_embd_dim), persistent=False
        )

    def rebuild_non_persistent_buffers(self):
        return {
            "embed_positions": create_sinusoidal_positions(
                self.max_positions, self.pos_embd_dim
            ),
        }

    def forward(self, x, position_ids):
        return self.embed_positions[position_ids].chunk(2, dim=-1)


class CodeGenAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.is_causal = True
        self.embed_dim = config.n_embd
        self.num_attention_heads = config.attention_heads
        self.head_dim = self.embed_dim // config.attention_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attn_pdrop
        self.rotary_dim = config.rotary_dim
        self.out = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.resid_dropout = nn.Dropout(config.resid_pdrop)
        self.mp_num = 4
        self.fused_qkv = nn.Linear(self.embed_dim, 3 * self.embed_dim, bias=False)

    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        batch, length, width = hidden_states.shape
        packed = self.fused_qkv(hidden_states).reshape(batch, length, self.mp_num, -1)
        shard_parts = packed.chunk(3, dim=-1)
        query, value, key = [
            part.reshape(batch, length, self.num_attention_heads, self.head_dim) for part in shard_parts
        ]

        def rotate(states):
            n = self.rotary_dim or self.head_dim
            prefix = apply_rotary_pos_emb(states[..., :n], *position_embeddings)
            return torch.cat((prefix, states[..., n:]), dim=-1).transpose(1, 2)

        query, key = rotate(query), rotate(key)
        value = value.transpose(1, 2)
        if cache is not None:
            key, value = cache.update(key, value, self.layer_idx)
        backend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        context, weights = backend(
            self,
            query.to(value.dtype),
            key.to(value.dtype),
            value,
            attention_mask,
            scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0,
            **kwargs,
        )
        return self.resid_dropout(self.out(context.reshape(batch, length, width))), weights


class CodeGenMLP(nn.Module):
    def __init__(self, intermediate_size, config):
        super().__init__()
        self.up = nn.Linear(config.n_embd, intermediate_size)
        self.down = nn.Linear(intermediate_size, config.n_embd)
        self.act = ACT2FN[config.activation_function]
        self.dropout = nn.Dropout(config.resid_pdrop)

    def forward(self, hidden_states):
        return self.dropout(self.down(self.act(self.up(hidden_states))))


class CodeGenBlock(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.self_attn = CodeGenAttention(config, layer_idx)
        self.mlp = CodeGenMLP(config.n_inner or 4 * config.n_embd, config)

    forward = GPTJBlock.forward


class CodeGenPreTrainedModel(NativePreTrainedModel):
    config_class = CodeGenConfig
    base_model_prefix = "transformer"
    supports_gradient_checkpointing = True
    _keys_to_ignore_on_load_unexpected = {"attn.causal_mask"}

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, CodeGenRotaryEmbedding):
            init.copy_(module.embed_positions, create_sinusoidal_positions(module.max_positions, module.pos_embd_dim))

    _no_split_modules = ["CodeGenBlock"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _can_compile_fullgraph = True
    _supports_attention_backend = True
    _can_record_outputs = {"hidden_states": CodeGenBlock, "attentions": CodeGenAttention}


class CodeGenModel(CodeGenPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.vocab_size = config.vocab
        self.embed_dim = config.n_embd
        self.token_embedding = nn.Embedding(self.vocab_size, self.embed_dim)
        self.drop = nn.Dropout(config.embd_pdrop)
        self.h = nn.ModuleList(CodeGenBlock(config, i) for i in range(config.layers_hidden))
        self.final_layernorm = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_epsilon)
        self.rotary_emb = CodeGenRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self):
        return self.token_embedding

    def set_input_embeddings(self, value):
        self.token_embedding = value

    forward = GPTJModel.forward


class CodeGenForCausalLM(CodeGenPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "transformer.token_embedding.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}

    def __init__(self, config):
        super().__init__(config)
        self.transformer = CodeGenModel(config)
        self.vocab_size = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=True)
        self.post_init()

    forward = GPTJForCausalLM.forward


__all__ = ["CodeGenForCausalLM", "CodeGenModel", "CodeGenPreTrainedModel"]
