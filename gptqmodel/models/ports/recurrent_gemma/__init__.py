# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Griffin decoder using RG-LRU blocks interleaved with sliding-window attention."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..native.falcon_mamba.modeling_falcon_mamba import causal_conv1d_forward
from ..native.gemma.modeling_gemma import GemmaRMSNorm
from ..native.llama.configuration_llama import LlamaConfig
from ..native.llama.modeling_llama import LlamaForCausalLM, LlamaModelBase
from ..native.stablelm.modeling_stablelm import StableLmAttn, StableLmRotaryEmbedding
from ..runtime import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
    DynamicCache,
    GenerationMixin,
    create_sliding_window_causal_mask,
)
from ..runtime.parallel_plan import ParallelPlan


class RecurrentGemmaConfig(LlamaConfig):
    model_type = "recurrent_gemma"
    vocab_size: int = 256000
    hidden_size: int = 2560
    intermediate_size: int = 7680
    num_hidden_layers: int = 26
    num_attention_heads: int = 10
    lru_width: int | None = None
    attention_window_size: int = 2048
    conv1d_width: int = 4
    logits_soft_cap: float = 30.0
    rms_norm_eps: float = 1e-6
    pad_token_id: int = 0
    eos_token_id: int = 1
    bos_token_id: int = 2
    hidden_activation: str = "gelu_pytorch_tanh"
    block_types: tuple | list = ("recurrent", "recurrent", "attention")
    tie_word_embeddings: bool = True
    w_init_variance_scale: float = 0.01
    qk_layernorm = False

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        self.rope_parameters.setdefault("partial_rotary_factor", 0.5)
        self.lru_width = self.lru_width or self.hidden_size

    @property
    def sliding_window(self):
        return self.attention_window_size

    @property
    def use_qkv_bias(self):
        return self.attention_bias

    @property
    def layer_types(self):
        return ["linear_attention" if self.block_types[i % len(self.block_types)] == "recurrent" else "sliding_attention"
                for i in range(self.num_hidden_layers)]


class RGLRU(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.attn_heads
        inner = config.lru_width // self.heads
        self.recurrent_param = nn.Parameter(torch.full((config.lru_width,), -3.0))
        for gate in ("input", "recurrent"):
            weight = torch.empty(self.heads, inner, inner)
            nn.init.normal_(weight, std=inner**-0.5)
            setattr(self, gate + "_gate_weight", nn.Parameter(weight))
            setattr(self, gate + "_gate_bias", nn.Parameter(torch.zeros(self.heads, inner)))

    def gate(self, x, weight, bias):
        return (torch.einsum("bthi,hij->bthj", x, weight) + bias).sigmoid().flatten(-2)

    def forward(self, x, positions, past):
        heads = x.unflatten(-1, (self.heads, -1))
        inputs = x * self.gate(heads, self.input_gate_weight, self.input_gate_bias)
        recurrent = self.gate(heads, self.recurrent_gate_weight, self.recurrent_gate_bias)
        log_decay = -8 * F.softplus(self.recurrent_param) * recurrent
        clear = positions.eq(0).unsqueeze(-1)
        a = log_decay.exp().masked_fill(clear, 0)
        b = (-torch.expm1(2 * log_decay)).sqrt().masked_fill(clear, 1)
        updates = inputs * b
        state = torch.zeros_like(x[:, 0], dtype=torch.float32) if past is None else past
        values = []
        for factor, value in zip(a.unbind(1), updates.unbind(1)):
            state = factor.float() * state + value.float()
            values.append(state.to(x.dtype))
        return torch.stack(values, 1), state


class RecurrentBlock(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        d = config.lru_width
        self.index = index
        self.linear_x = nn.Linear(config.hidden_size, d)
        self.linear_y = nn.Linear(config.hidden_size, d)
        self.linear_out = nn.Linear(d, config.hidden_size)
        self.conv_1d = nn.Conv1d(d, d, config.conv1d_width, groups=d, padding=config.conv1d_width - 1)
        self.rg_lru = RGLRU(config)
        self.act = ACT2FN[config.hidden_activation]

    def forward(self, x, positions, cache):
        y = self.act(self.linear_y(x))
        u = self.linear_x(x).transpose(1, 2)
        u = causal_conv1d_forward(self.conv_1d, u, cache, self.index, activation=None).transpose(1, 2)
        previous = cache.get_recurrent_state(self.index) if cache is not None else None
        u, state = self.rg_lru(u, positions, previous)
        if cache is not None:
            cache.update_recurrent_state(state, self.index)
        return self.linear_out(u * y)


class GriffinMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.intermediate_size // 2
        self.gate = nn.Linear(config.hidden_size, width)
        self.up = nn.Linear(config.hidden_size, width)
        self.down = nn.Linear(width, config.hidden_size)
        self.act = ACT2FN[config.hidden_activation]

    def forward(self, x):
        return self.down(self.act(self.gate(x)) * self.up(x))


class GriffinLayer(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        self.temporal_pre_norm = GemmaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.recurrent = config.layer_types[index] == "linear_attention"
        if self.recurrent:
            self.temporal_block = RecurrentBlock(config, index)
        else:
            self.temporal_block = StableLmAttn(config, index)
            self.temporal_block.out = nn.Linear(config.hidden_size, config.hidden_size)
            self.temporal_block.rotary_emb = StableLmRotaryEmbedding(config)
        self.channel_pre_norm = GemmaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = GriffinMLP(config)

    def forward(self, hidden_states, position_ids, attention_mask=None, cache=None, **kwargs):
        x = self.temporal_pre_norm(hidden_states)
        if self.recurrent:
            x = self.temporal_block(x, position_ids, cache)
        else:
            rope = self.temporal_block.rotary_emb(x, position_ids)
            x, _ = self.temporal_block(x, attention_mask=attention_mask, position_ids=position_ids,
                                       position_embeddings=rope, cache=cache, **kwargs)
        x = hidden_states + x
        return x + self.mlp(self.channel_pre_norm(x))


class RecurrentGemmaModel(LlamaModelBase):
    config_class = RecurrentGemmaConfig
    no_split_modules = ["GriffinLayer"]

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(GriffinLayer(config, i) for i in range(config.layers_hidden))
        self.final_norm = GemmaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                use_cache=None, output_hidden_states=False, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds.")
        x = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        if cache is None and (self.config.use_cache if use_cache is None else use_cache):
            cache = DynamicCache(config=self.config)
        seen = cache.get_seq_length() if cache is not None else 0
        if position_ids is None:
            position_ids = (torch.arange(x.shape[1], device=x.device) + seen)[None, :]
        mask = create_sliding_window_causal_mask(config=self.config, inputs_embeds=x, attention_mask=attention_mask,
                                                 cache=cache, position_ids=position_ids)
        x = x * x.new_tensor(math.sqrt(self.config.hidden_size), dtype=torch.bfloat16).to(x.dtype)
        hiddens = []
        for layer in self.layers:
            if output_hidden_states:
                hiddens.append(x)
            x = layer(x, position_ids=position_ids, attention_mask=mask, cache=cache, **kwargs)
        x = self.final_norm(x)
        if output_hidden_states:
            hiddens.append(x)
        return BaseModelOutputWithPast(last_hidden_state=x, hidden_states=tuple(hiddens) or None, cache=cache)


class RecurrentGemmaForCausalLM(LlamaModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    _tied_weights_keys = LlamaForCausalLM._tied_weights_keys
    parallel_defaults = ParallelPlan.lm_head(fsdp=False)
    config_class = RecurrentGemmaConfig
    no_split_modules = ["GriffinLayer"]

    def __init__(self, config):
        super().__init__(config)
        self.model = RecurrentGemmaModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                labels=None, use_cache=None, logits_to_keep=0, **kwargs):
        output = self.model(input_ids, attention_mask=attention_mask, position_ids=position_ids, cache=cache,
                            inputs_embeds=inputs_embeds, use_cache=use_cache, **kwargs)
        indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(output.last_hidden_state[:, indices])
        cap = self.config.logits_soft_cap
        logits = cap * (logits / cap).tanh() if cap else logits
        loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab, **kwargs) if labels is not None else None
        return CausalLMOutputWithPast(logits=logits, loss=loss, cache=output.cache, hidden_states=output.hidden_states)
