# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CPM-Ant's prompt-conditioned decoder and segment-relative attention bias."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache
from transformers.configuration_utils import PreTrainedConfig
from transformers.generation import GenerationMixin
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from ..native.auto import NativePreTrainedModel
from ..native.llama.modeling_llama import LlamaForCausalLM, LlamaRMSNorm


class CpmAntConfig(PreTrainedConfig):
    model_type = "cpmant"
    vocab_size: int = 30720
    hidden_size: int = 4096
    num_attention_heads: int = 32
    dim_head: int = 128
    dim_ff: int = 10240
    num_hidden_layers: int = 48
    dropout_p: float = 0.0
    position_bias_num_buckets: int = 512
    position_bias_max_distance: int = 2048
    eps: float = 1e-6
    init_std: float = 1.0
    prompt_types: int = 32
    prompt_length: int = 32
    segment_types: int = 32
    use_cache: bool = True
    tie_word_embeddings: bool = True


class SegmentPositionBias(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.buckets = config.position_bias_num_buckets
        self.max_distance = config.position_bias_max_distance
        self.segment_types = config.segment_types
        self.relative_attention_bias = nn.Parameter(torch.empty(
            self.buckets + self.segment_types**2, config.num_attention_heads
        ))
        nn.init.normal_(self.relative_attention_bias, std=config.init_std)

    def forward(self, segment, past):
        length = segment.shape[-1]
        positions = torch.arange(length, device=segment.device)
        distance = positions[None, :] - positions[past:, None]
        half = self.buckets // 2
        exact = half // 2
        offsets = distance.abs()
        log_bucket = exact + (
            (offsets.clamp_min(exact).float() / exact).log()
            * (half - exact) / math.log(self.max_distance / exact)
        ).long()
        near = torch.where(offsets < exact, offsets, log_bucket.clamp_max(half - 1))
        relative = near + (distance > 0).long() * half
        source, target = segment[:, None], segment[:, past:, None]
        cross = self.buckets + target * self.segment_types + source
        indices = torch.where(target == source, relative, cross)
        return F.embedding(indices, self.relative_attention_bias).permute(0, 3, 1, 2)


class CpmAntAttention(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        self.index = index
        self.dim_head = config.dim_head
        size = config.num_attention_heads * config.dim_head
        self.project_q = nn.Linear(config.hidden_size, size, bias=False)
        self.project_k = nn.Linear(config.hidden_size, size, bias=False)
        self.project_v = nn.Linear(config.hidden_size, size, bias=False)
        self.attention_out = nn.Linear(size, config.hidden_size, bias=False)
        self.dropout = nn.Dropout(config.dropout_p)

    def forward(self, x, attention_mask, position_bias, cache=None):
        shape = (*x.shape[:2], -1, self.dim_head)
        query, key, value = (proj(x).view(shape).transpose(1, 2)
                             for proj in (self.project_q, self.project_k, self.project_v))
        if cache is not None:
            key, value = cache.update(key, value, self.index)
        scores = (query @ key.transpose(-1, -2)) / math.sqrt(self.dim_head) + position_bias
        masked = ~attention_mask[:, None]
        weights = scores.masked_fill(masked, float("-inf")).softmax(-1).masked_fill(masked, 0.0)
        context = self.dropout(weights) @ value
        return self.attention_out(context.transpose(1, 2).reshape(*x.shape[:2], -1)), weights


class CpmAntSelfAttentionBlock(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        self.layernorm_before_attention = LlamaRMSNorm(config.hidden_size, config.eps)
        self.self_attention = CpmAntAttention(config, index)
        self.dropout = nn.Dropout(config.dropout_p)

    def forward(self, x, **kwargs):
        delta, _ = self.self_attention(self.layernorm_before_attention(x), **kwargs)
        return x + self.dropout(delta)


class CpmAntGatedInput(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.w_0 = nn.Linear(config.hidden_size, config.dim_ff, bias=False)
        self.w_1 = nn.Linear(config.hidden_size, config.dim_ff, bias=False)

    def forward(self, x):
        return F.gelu(self.w_0(x)) * self.w_1(x)


class CpmAntMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.w_in = CpmAntGatedInput(config)
        self.w_out = nn.Linear(config.dim_ff, config.hidden_size, bias=False)
        self.dropout = nn.Dropout(config.dropout_p)

    def forward(self, x):
        return self.w_out(self.dropout(self.w_in(x)))


class CpmAntFFNBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layernorm_before_ffn = LlamaRMSNorm(config.hidden_size, config.eps)
        self.ffn = CpmAntMLP(config)
        self.dropout = nn.Dropout(config.dropout_p)

    def forward(self, x):
        return x + self.dropout(self.ffn(self.layernorm_before_ffn(x)))


class CpmAntDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, index):
        super().__init__()
        self.self_att = CpmAntSelfAttentionBlock(config, index)
        self.ffn = CpmAntFFNBlock(config)

    def forward(self, hidden_states, attention_mask=None, position_bias=None, cache=None, **kwargs):
        return self.ffn(self.self_att(hidden_states, attention_mask=attention_mask,
                                      position_bias=position_bias, cache=cache))


class CpmAntEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layers = nn.ModuleList(CpmAntDecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.output_layernorm = LlamaRMSNorm(config.hidden_size, config.eps)


class CpmAntModel(NativePreTrainedModel):
    config_class = CpmAntConfig
    base_model_prefix = "cpmant"
    _no_split_modules = ["CpmAntDecoderLayer"]
    _can_record_outputs = {"hidden_states": CpmAntDecoderLayer, "attentions": CpmAntAttention}

    def __init__(self, config):
        super().__init__(config)
        self.encoder = CpmAntEncoder(config)
        self.segment_embedding = nn.Embedding(config.segment_types, config.hidden_size)
        self.input_embedding = nn.Embedding(config.vocab_size + config.prompt_types * config.prompt_length,
                                           config.hidden_size)
        self.position_bias = SegmentPositionBias(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.input_embedding

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, cache=None, use_cache=None, **kwargs):
        if input_ids is None:
            raise ValueError("CPM-Ant requires token IDs to select prompt and segment embeddings.")
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        past = cache.get_seq_length() if cache is not None else 0
        prompt_length = self.config.prompt_length
        batch, length = input_ids.shape
        prompt = self.config.vocab_size + 2 * prompt_length + torch.arange(prompt_length, device=input_ids.device)
        tokens = torch.cat((prompt.expand(batch, -1), input_ids), dim=-1)
        segment = torch.cat((input_ids.new_zeros(batch, prompt_length), 2 * input_ids.ne(0).long()), dim=-1)
        # CPM-Ant caches a bidirectionally encoded prompt and appends generated
        # tokens one at a time. Full token IDs preserve segment identity and padding.
        valid_text = torch.arange(length, device=input_ids.device) >= input_ids.eq(0).sum(-1, keepdim=True)
        valid = torch.cat((valid_text.new_ones(batch, prompt_length), valid_text), dim=-1)
        mask = valid[:, past:, None] & valid[:, None, :]
        bias = self.position_bias(segment, past)
        x = self.input_embedding(tokens[:, past:]) + self.segment_embedding(segment[:, past:])
        for layer in self.encoder.layers:
            x = layer(x, attention_mask=mask, position_bias=bias, cache=cache)
        x = self.encoder.output_layernorm(x)
        if past == 0:
            x = x[:, prompt_length:]
        return BaseModelOutputWithPast(last_hidden_state=x, cache=cache)


class CpmAntForCausalLM(NativePreTrainedModel, GenerationMixin):
    config_class = CpmAntConfig
    base_model_prefix = "cpmant"
    _no_split_modules = CpmAntModel._no_split_modules
    _can_record_outputs = CpmAntModel._can_record_outputs
    forward = LlamaForCausalLM.forward

    def __init__(self, config):
        super().__init__(config)
        self.cpmant = CpmAntModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    @property
    def model(self):
        return self.cpmant

    def prepare_inputs_for_generation(self, input_ids, cache=None, **kwargs):
        return {"input_ids": input_ids, "cache": cache, "use_cache": kwargs.get("use_cache", True)}
