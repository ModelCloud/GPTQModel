# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""xLSTM Large from the stabilized matrix-memory recurrence."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers import GenerationMixin, PreTrainedConfig
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast

from ..native.auto import NativePreTrainedModel


class xLSTMConfig(PreTrainedConfig):
    model_type = "xlstm"
    vocab_size: int = 50304
    hidden_size: int = 4096
    num_hidden_layers: int = 32
    embedding_dim: int | None = None
    num_blocks: int | None = None
    num_heads: int = 8
    use_bias: bool = False
    norm_reduction_force_float32: bool = True
    tie_word_embeddings: bool = False
    add_out_norm: bool = True
    norm_eps: float = 1e-6
    qk_dim_factor: float = 0.5
    v_dim_factor: float = 1.0
    eps: float = 1e-6
    inference_state_dtype: str = "float32"
    ffn_proj_factor: float = 2.667
    ffn_round_up_to_multiple_of: int = 64
    gate_soft_cap: float = 15.0
    output_logit_soft_cap: float = 30.0
    weight_mode: str = "single"
    return_last_states: bool = True
    use_cache: bool = True
    pad_token_id: int = 1
    bos_token_id: int = 0
    eos_token_id: int = 2

    def __post_init__(self, **kwargs):
        self.embedding_dim = self.hidden_size if self.embedding_dim is None else self.embedding_dim
        self.num_blocks = self.num_hidden_layers if self.num_blocks is None else self.num_blocks
        super().__post_init__(**kwargs)


class xLSTMCache:
    def __init__(self):
        self.rnn_state = {}
        self.seqlen_offset = 0

    def get_seq_length(self, layer_idx=0):
        return self.seqlen_offset

    def reorder_cache(self, beam_idx):
        for idx, state in self.rnn_state.items():
            self.rnn_state[idx] = tuple(x.index_select(0, beam_idx.to(x.device)) for x in state)


class Norm(nn.Module):
    def __init__(self, size, config, heads=1, center=False):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.bias = nn.Parameter(torch.zeros(size)) if config.use_bias else None
        self.eps = config.norm_eps
        self.heads = heads
        self.center = center
        self.upcast = config.norm_reduction_force_float32

    def forward(self, x):
        y = x.float() if self.upcast else x
        y = y.unflatten(-1, (self.heads, -1))
        if self.center:
            y = y - y.mean(-1, keepdim=True)
        y = (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)).flatten(-2).to(x.dtype) * self.weight
        return y if self.bias is None else y + self.bias


def soft_cap(x, limit):
    return (x / limit).tanh() * limit if limit else x


class MatrixMemory(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.embedding_dim
        self.heads = config.num_heads
        self.qk = int(d * config.qk_dim_factor)
        self.values = int(d * config.v_dim_factor)
        self.limit = config.gate_soft_cap
        self.eps = config.eps
        self.state_dtype = getattr(torch, config.inference_state_dtype)
        self.fused = config.weight_mode == "fused"
        if self.fused:
            self.qkv_opreact = nn.Linear(d, 2 * (self.qk + self.values), bias=config.use_bias)
            self.ifgate_preact = nn.Linear(d, 2 * self.heads, bias=True)
        else:
            self.q = nn.Linear(d, self.qk, bias=config.use_bias)
            self.k = nn.Linear(d, self.qk, bias=config.use_bias)
            self.v = nn.Linear(d, self.values, bias=config.use_bias)
            self.ogate_preact = nn.Linear(d, self.values, bias=config.use_bias)
            self.igate_preact = nn.Linear(d, self.heads, bias=True)
            self.fgate_preact = nn.Linear(d, self.heads, bias=True)
        self.multihead_norm = Norm(self.values, config, self.heads, center=True)
        self.out_proj = nn.Linear(self.values, d, bias=config.use_bias)

    def forward(self, x, state):
        if self.fused:
            q, k, v, o = self.qkv_opreact(x).split((self.qk, self.qk, self.values, self.values), -1)
            i, f = self.ifgate_preact(x).chunk(2, dim=-1)
        else:
            q, k, v, o = self.q(x), self.k(x), self.v(x), self.ogate_preact(x)
            i, f = self.igate_preact(x), self.fgate_preact(x)
        q, k, v = (t.to(self.state_dtype).unflatten(-1, (self.heads, -1)) for t in (q, k, v))
        i = soft_cap(i.to(self.state_dtype), self.limit)
        f = F.logsigmoid(soft_cap(f.to(self.state_dtype), self.limit))
        if state is None:
            batch = x.shape[0]
            mat = q.new_zeros(batch, self.heads, q.shape[-1], v.shape[-1])
            normalizer = q.new_zeros(batch, self.heads, q.shape[-1])
            scale = q.new_zeros(batch, self.heads, 1)
        else:
            mat, normalizer, scale = state
        output = []
        for qi, ki, vi, ig, fg in zip(q.unbind(1), k.unbind(1), v.unbind(1), i.unbind(1), f.unbind(1)):
            forgotten = scale + fg.unsqueeze(-1)
            scale = torch.maximum(forgotten, ig.unsqueeze(-1))
            a, b = (forgotten - scale).exp(), (ig.unsqueeze(-1) - scale).exp()
            mat = mat * a.unsqueeze(-1) + (ki * b).unsqueeze(-1) * vi.unsqueeze(-2)
            normalizer = normalizer * a + ki * b
            query = qi * (qi.shape[-1] ** -0.5)
            numerator = (query.unsqueeze(-2) @ mat).squeeze(-2)
            divisor = torch.maximum((query * normalizer).sum(-1, keepdim=True).abs(), (-scale).exp())
            output.append(numerator / (divisor + self.eps))
        y = torch.stack(output, 1).flatten(-2).to(x.dtype)
        return self.out_proj(self.multihead_norm(y) * o.sigmoid()), (mat, normalizer, scale)


class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.embedding_dim
        multiple = config.ffn_round_up_to_multiple_of
        inner = multiple * math.ceil(config.ffn_proj_factor * d / multiple)
        self.fused = config.weight_mode == "fused"
        if self.fused:
            self.proj_up_gate_z = nn.Linear(d, 2 * inner, bias=config.use_bias)
        else:
            self.proj_up_gate = nn.Linear(d, inner, bias=config.use_bias)
            self.proj_up = nn.Linear(d, inner, bias=config.use_bias)
        self.proj_down = nn.Linear(inner, d, bias=config.use_bias)

    def forward(self, x):
        if self.fused:
            gate, value = self.proj_up_gate_z(x).chunk(2, -1)
        else:
            gate, value = self.proj_up_gate(x), self.proj_up(x)
        return self.proj_down(F.silu(gate) * value)


class xLSTMBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.norm_mlstm = Norm(config.embedding_dim, config)
        self.mlstm_layer = MatrixMemory(config)
        self.norm_ffn = Norm(config.embedding_dim, config)
        self.ffn = FeedForward(config)

    def forward(self, x, state=None):
        y, state = self.mlstm_layer(self.norm_mlstm(x), state)
        x = x + y
        return x + self.ffn(self.norm_ffn(x)), state


class xLSTMModel(NativePreTrainedModel):
    config_class = xLSTMConfig
    base_model_prefix = "backbone"
    _no_split_modules = ["xLSTMBlock"]

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = nn.Embedding(config.vocab_size, config.embedding_dim)
        self.blocks = nn.ModuleList(xLSTMBlock(config) for _ in range(config.num_blocks))
        self.out_norm = Norm(config.embedding_dim, config) if config.add_out_norm else nn.Identity()
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings

    def forward(self, input_ids=None, inputs_embeds=None, cache=None, use_cache=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds.")
        x = self.embeddings(input_ids) if inputs_embeds is None else inputs_embeds
        if cache is None and (self.config.use_cache if use_cache is None else use_cache):
            cache = xLSTMCache()
        for index, block in enumerate(self.blocks):
            x, state = block(x, state=cache.rnn_state.get(index) if cache is not None else None)
            if cache is not None:
                cache.rnn_state[index] = state
        if cache is not None:
            cache.seqlen_offset += x.shape[1]
        return BaseModelOutputWithPast(last_hidden_state=self.out_norm(x), cache=cache)


class xLSTMForCausalLM(NativePreTrainedModel, GenerationMixin):
    config_class = xLSTMConfig
    base_model_prefix = "backbone"
    _no_split_modules = ["xLSTMBlock"]
    _tied_weights_keys = {"lm_head.weight": "backbone.embeddings.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.backbone = xLSTMModel(config)
        self.lm_head = nn.Linear(config.embedding_dim, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.backbone.embeddings

    def forward(self, input_ids=None, inputs_embeds=None, cache=None, use_cache=None, labels=None, logits_to_keep=0, **kwargs):
        out = self.backbone(input_ids, inputs_embeds=inputs_embeds, cache=cache, use_cache=use_cache, **kwargs)
        indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = soft_cap(self.lm_head(out.last_hidden_state[:, indices]), self.config.output_logit_soft_cap)
        loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size) if labels is not None else None
        return CausalLMOutputWithPast(logits=logits, loss=loss, cache=out.cache)
