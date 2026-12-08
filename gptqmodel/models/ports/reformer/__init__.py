# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Reformer decoder with reversible residual streams and bucketed causal attention."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from transformers import GenerationMixin, PreTrainedConfig
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast

from gptqmodel_torch.activations import ACT2FN

from ..native.auto import NativePreTrainedModel


class ReformerConfig(PreTrainedConfig):
    model_type = "reformer"
    vocab_size: int = 320
    hidden_size: int = 256
    feed_forward_size: int = 512
    attention_head_size: int = 64
    num_attention_heads: int = 12
    attn_layers: list | tuple = ("local", "lsh", "local", "lsh", "local", "lsh")
    axial_pos_embds: bool = True
    axial_pos_shape: list | tuple = (64, 64)
    axial_pos_embds_dim: list | tuple = (64, 192)
    axial_norm_std: float = 1.0
    hidden_act: str = "relu"
    hidden_dropout_prob: float = 0.05
    layer_norm_eps: float = 1e-12
    initializer_range: float = 0.02
    local_num_chunks_before: int = 1
    local_num_chunks_after: int = 0
    local_attention_probs_dropout_prob: float = 0.05
    local_attn_chunk_length: int = 64
    lsh_num_chunks_before: int = 1
    lsh_num_chunks_after: int = 0
    lsh_attention_probs_dropout_prob: float = 0.0
    lsh_attn_chunk_length: int = 64
    hash_seed: int | None = None
    num_buckets: int | list | None = None
    num_hashes: int = 1
    max_position_embeddings: int = 4096
    is_decoder: bool = False
    pad_token_id: int | None = 0
    eos_token_id: int | None = 2
    tie_word_embeddings: bool = False
    use_cache: bool = True

    def __post_init__(self, **kwargs):
        self.num_hidden_layers = len(self.attn_layers)
        super().__post_init__(**kwargs)


class ReformerCache:
    def __init__(self):
        self.states_cache = {}
        self.buckets_cache = {}
        self.generators = {}
        self.factors = {}
        self.length = 0
        self.mask = None

    def get_seq_length(self, layer_idx=0):
        return self.length

    def reorder_cache(self, beam_idx):
        for mapping in (self.states_cache, self.buckets_cache):
            for key, value in mapping.items():
                mapping[key] = value.index_select(0, beam_idx.to(value.device))
        if self.mask is not None:
            self.mask = self.mask.index_select(0, beam_idx.to(self.mask.device))


@dataclass
class ReformerCausalLMOutput(CausalLMOutputWithPast):
    @property
    def past_buckets_states(self):
        return self.cache


class PositionEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.shape = tuple(config.axial_pos_shape) if config.axial_pos_embds else ()
        if self.shape:
            self.weights = nn.ParameterList()
            for i, (positions, width) in enumerate(zip(self.shape, config.axial_pos_embds_dim, strict=True)):
                shape = [1] * len(self.shape) + [width]
                shape[i] = positions
                self.weights.append(nn.Parameter(torch.empty(shape).normal_(std=config.axial_norm_std)))
        else:
            self.embedding = nn.Embedding(config.max_position_embeddings, config.hidden_size)

    def forward(self, ids):
        if not self.shape:
            return self.embedding(ids)
        parts = []
        for i, weight in enumerate(self.weights):
            index = ids.div(math.prod(self.shape[i + 1:]), rounding_mode="floor") % self.shape[i]
            parts.append(weight.reshape(self.shape[i], -1)[index])
        return torch.cat(parts, -1)


class ReformerEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embeddings = PositionEmbedding(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, inputs, positions):
        return self.dropout(inputs) + self.dropout(self.position_embeddings(positions))


class ChunkAttention(nn.Module):
    def __init__(self, config, kind):
        super().__init__()
        self.config = config
        self.kind = kind
        self.heads = config.num_attention_heads
        self.width = config.attention_head_size
        size = self.heads * self.width
        self.value = nn.Linear(config.hidden_size, size, bias=False)
        if kind == "lsh":
            self.query_key = nn.Linear(config.hidden_size, size, bias=False)
        else:
            self.query = nn.Linear(config.hidden_size, size, bias=False)
            self.key = nn.Linear(config.hidden_size, size, bias=False)
        self.chunk = getattr(config, kind + "_attn_chunk_length")
        self.before = getattr(config, kind + "_num_chunks_before")
        self.after = getattr(config, kind + "_num_chunks_after")
        self.dropout = getattr(config, kind + "_attention_probs_dropout_prob")

    def project(self, projection, x):
        return projection(x).unflatten(-1, (self.heads, self.width)).transpose(1, 2)

    def buckets(self, q, mask, rounds, generator, cache=None, layer_idx=0):
        count = self.config.num_buckets if cache is None else cache.factors.get(layer_idx, self.config.num_buckets)
        if count is None:
            bits = max(1, (2 * q.shape[2] // self.chunk).bit_length() - 1)
            count = 2**bits
            threshold = max(2 * self.chunk, math.sqrt(2 * self.config.max_position_embeddings / self.chunk))
            if count > threshold:
                count = [2 ** (bits // 2), 2 ** (bits - bits // 2)]
            if cache is not None:
                cache.factors[layer_idx] = count
        factors = [count] if isinstance(count, int) else count
        rotations = torch.randn(self.heads, self.width, rounds, sum(factors) // 2,
                                device=q.device, dtype=q.dtype, generator=generator)
        rotated = torch.einsum("bhtd,hdrf->bhrtf", q.detach(), rotations)
        code, multiplier = 0, 1
        for n, projection in zip(factors, rotated.split([n // 2 for n in factors], -1), strict=True):
            code = code + multiplier * torch.cat((projection, -projection), -1).argmax(-1)
            multiplier *= n
        return code.masked_fill(~mask[:, None, None], multiplier)

    def attend(self, q, k, v, positions, keys, mask):
        scores = q @ k.transpose(-2, -1)
        scores = scores.masked_fill((keys.unsqueeze(-2) > positions.unsqueeze(-1)) | ~mask.unsqueeze(-2),
                                    -1e4 if q.dtype == torch.float16 else -1e9)
        if self.kind == "lsh":
            scores = scores.masked_fill(positions.unsqueeze(-1) == keys.unsqueeze(-2),
                                        -1e3 if q.dtype == torch.float16 else -1e5)
        normalizer = scores.logsumexp(-1)
        weights = F.dropout((scores - normalizer.unsqueeze(-1)).exp(), self.dropout, self.training)
        return weights @ v, normalizer

    def forward(self, x, mask, num_hashes=None, cache=None, layer_idx=0, valid_length=None):
        past = cache.states_cache.get(layer_idx) if cache is not None else None
        if past is not None:
            merged = torch.cat((past, x), dim=1)
            result = self.cached_step(x, merged, mask, num_hashes, cache, layer_idx)
            cache.states_cache[layer_idx] = merged
            return result
        if cache is not None:
            cache.states_cache[layer_idx] = x[:, :valid_length]
        q = self.project(self.query_key if self.kind == "lsh" else self.query, x)
        v = self.project(self.value, x)
        if self.kind == "lsh":
            k = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + 1e-6) / math.sqrt(self.width)
        else:
            k = self.project(self.key, x) / math.sqrt(self.width)
        b, h, t, d = q.shape
        index = torch.arange(t, device=q.device).expand(b, h, t)
        if t <= self.chunk:
            out, _ = self.attend(q, k, v, index, index, mask[:, None])
        else:
            rounds = (num_hashes or self.config.num_hashes) if self.kind == "lsh" else 1
            if self.kind == "lsh":
                codes = self.buckets(q, mask, rounds, self.rotation_generator(q, cache, layer_idx), cache, layer_idx)
                if cache is not None:
                    cache.buckets_cache[layer_idx] = codes[..., :valid_length]
                order = codes.argsort(dim=-1, stable=True)
            else:
                order = index.unsqueeze(2)
            # Sort independently per batch, head and hashing round.
            groups = t // self.chunk
            permutation = order.flatten(2)
            def permute(tensor):
                return tensor.gather(2, permutation.unsqueeze(-1).expand(-1, -1, -1, d)).reshape(
                    b, h, rounds * groups, self.chunk, d)
            def neighbors(tensor):
                return torch.cat([tensor.roll(-offset, dims=2) for offset in range(-self.before, self.after + 1)], dim=3)
            pos = permutation.reshape(b, h, rounds * groups, self.chunk)
            valid = mask[:, None, :].expand(-1, h, -1).gather(2, permutation).reshape_as(pos)
            out, score = self.attend(permute(q), neighbors(permute(k)), neighbors(permute(v)), pos,
                                     neighbors(pos), neighbors(valid))
            undo = order.argsort(dim=-1)
            out = out.reshape(b, h, rounds, t, d).gather(3, undo.unsqueeze(-1).expand(-1, -1, -1, -1, d))
            score = score.reshape(b, h, rounds, t).gather(3, undo)
            mix = (score - score.logsumexp(2, keepdim=True)).exp()
            out = (out * mix.unsqueeze(-1)).sum(2)
        return out.transpose(1, 2).flatten(-2)

    def rotation_generator(self, q, cache, layer_idx):
        seed = self.config.hash_seed
        if seed is None and cache is not None:
            if layer_idx not in cache.generators:
                cache.generators[layer_idx] = int(torch.empty((), dtype=torch.int64).random_().item())
            seed = cache.generators[layer_idx]
        return torch.Generator(device=q.device).manual_seed(seed) if seed is not None else None

    def cached_step(self, current, all_states, mask, num_hashes, cache, layer_idx):
        b, t, _ = all_states.shape
        if current.shape[1] != 1:
            raise ValueError("Cached Reformer attention expects one new token per step")
        q = self.project(self.query_key if self.kind == "lsh" else self.query, current)
        last = torch.full((b, self.heads, 1), t - 1, device=q.device, dtype=torch.long)
        if self.kind == "local":
            start = max(0, (t - 1) // self.chunk - self.before) * self.chunk
            states = all_states[:, start:]
            k = self.project(self.key, states) / math.sqrt(self.width)
            v = self.project(self.value, states)
            positions = torch.arange(start, t, device=q.device).expand(b, self.heads, -1)
            result, _ = self.attend(q, k, v, last, positions, mask[:, None, start:])
        else:
            k = self.project(self.query_key, all_states)
            v = self.project(self.value, all_states)
            normalized = k * torch.rsqrt(k.square().mean(-1, keepdim=True) + 1e-6) / math.sqrt(self.width)
            positions = torch.arange(t, device=q.device).expand(b, self.heads, -1)
            old = cache.buckets_cache.get(layer_idx)
            rounds = num_hashes or self.config.num_hashes
            if old is None:
                result, _ = self.attend(q, normalized, v, last, positions, mask[:, None])
                if t >= self.chunk:
                    cache.buckets_cache[layer_idx] = self.buckets(k, mask, rounds, self.rotation_generator(k, cache, layer_idx), cache, layer_idx)
            else:
                codes = self.buckets(q, mask[:, -1:], rounds, self.rotation_generator(q, cache, layer_idx), cache, layer_idx)
                codes = torch.cat((old, codes), dim=-1)
                cache.buckets_cache[layer_idx] = codes
                order = codes.argsort(dim=-1, stable=True)
                slot = (order == t - 1).long().argmax(-1, keepdim=True)
                offsets = torch.arange(-self.before * self.chunk, (self.after + 1) * self.chunk, device=q.device)
                selected = order.gather(-1, (slot.div(self.chunk, rounding_mode="floor") * self.chunk + offsets) % t)
                def gather(tensor):
                    return tensor.unsqueeze(2).expand(-1, -1, rounds, -1, -1).gather(
                        3, selected.unsqueeze(-1).expand(-1, -1, -1, -1, self.width))
                valid = mask[:, None, None].expand(-1, self.heads, rounds, -1).gather(-1, selected)
                result, score = self.attend(q.unsqueeze(2), gather(normalized), gather(v), last.unsqueeze(2), selected, valid)
                mix = (score - score.logsumexp(2, keepdim=True)).exp()
                result = (result * mix.unsqueeze(-1)).sum(2)
        return result.transpose(1, 2).flatten(-2)


class AttentionBlock(nn.Module):
    def __init__(self, config, kind):
        super().__init__()
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.self_attention = ChunkAttention(config, kind)
        self.output = nn.Module()
        self.output.dense = nn.Linear(config.num_attention_heads * config.attention_head_size, config.hidden_size, bias=False)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, x, mask, hashes, cache, layer_idx, valid_length):
        return self.dropout(self.output.dense(self.self_attention(self.layer_norm(x), mask, hashes, cache, layer_idx, valid_length)))


class ReformerFeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dense = nn.Module()
        self.dense.dense = nn.Linear(config.hidden_size, config.feed_forward_size)
        self.output = nn.Module()
        self.output.dense = nn.Linear(config.feed_forward_size, config.hidden_size)
        self.act = ACT2FN[config.hidden_act]
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, x):
        x = self.act(self.dense.dense(self.layer_norm(x)))
        return self.dropout(self.output.dense(self.dropout(x)))


class ReformerLayer(nn.Module):
    def __init__(self, config, kind):
        super().__init__()
        self.attention = AttentionBlock(config, kind)
        self.feed_forward = ReformerFeedForward(config)

    def forward(self, hidden_states, attention_mask, num_hashes=None, cache=None, layer_idx=0, valid_length=None, **kwargs):
        a, b = hidden_states.chunk(2, dim=-1)
        a = a + self.attention(b, attention_mask, num_hashes, cache, layer_idx, valid_length)
        b = b + self.feed_forward(a)
        return torch.cat((a, b), -1)


class ReformerModel(NativePreTrainedModel):
    config_class = ReformerConfig
    base_model_prefix = "reformer"
    _no_split_modules = ["ReformerLayer"]

    def __init__(self, config):
        super().__init__(config)
        if not config.is_decoder:
            raise ValueError("Reformer decoder quantization requires is_decoder=True")
        self.embeddings = ReformerEmbeddings(config)
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(ReformerLayer(config, kind) for kind in config.attn_layers)
        self.encoder.layer_norm = nn.LayerNorm(2 * config.hidden_size, eps=config.layer_norm_eps)
        chunks = [getattr(config, kind + "_attn_chunk_length") for kind in config.attn_layers]
        self.multiple = math.lcm(*chunks)
        self.min_chunk = min(chunks)
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings.word_embeddings

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None, cache=None,
                use_cache=None, num_hashes=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds.")
        x = self.get_input_embeddings()(input_ids) if inputs_embeds is None else inputs_embeds
        b, t = x.shape[:2]
        if cache is None and (self.config.use_cache if use_cache is None else use_cache):
            cache = ReformerCache()
        seen = cache.length if cache is not None else 0
        if attention_mask is None:
            attention_mask = torch.ones((b, t), dtype=torch.bool, device=x.device)
        if seen and attention_mask.shape[1] == t:
            attention_mask = torch.cat((cache.mask, attention_mask), dim=1)
        attention_mask = attention_mask.bool()
        if position_ids is None:
            position_ids = (torch.arange(t, device=x.device) + seen)[None, :]
        if cache is not None:
            cache.mask = attention_mask
        padding = (-t % self.multiple) if t > self.min_chunk and not seen else 0
        if padding:
            pad_ids = torch.full((b, padding), self.config.pad_token_id or 0, dtype=torch.long, device=x.device)
            x = torch.cat((x, self.get_input_embeddings()(pad_ids)), dim=1)
            position_ids = torch.cat((position_ids, position_ids[:, -1:] + torch.arange(1, padding + 1, device=x.device)), dim=1)
            attention_mask = F.pad(attention_mask, (0, padding), value=False)
        x = self.embeddings(x, position_ids)
        x = torch.cat((x, x), dim=-1)
        for idx, layer in enumerate(self.encoder.layers):
            x = layer(x, attention_mask=attention_mask, num_hashes=num_hashes, cache=cache, layer_idx=idx, valid_length=t)
        x = self.encoder.layer_norm(x)[:, :t]
        if cache is not None:
            cache.length += t
        return BaseModelOutputWithPast(last_hidden_state=x, cache=cache)


class ReformerHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.decoder = nn.Linear(2 * config.hidden_size, config.vocab_size)
        self.bias = self.decoder.bias

    def forward(self, x):
        return self.decoder(x)


class ReformerModelWithLMHead(NativePreTrainedModel, GenerationMixin):
    config_class = ReformerConfig
    base_model_prefix = "reformer"
    _no_split_modules = ["ReformerLayer"]
    _tied_weights_keys = {"lm_head.bias": "lm_head.decoder.bias"}

    def __init__(self, config):
        super().__init__(config)
        self.reformer = ReformerModel(config)
        self.lm_head = ReformerHead(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.reformer.get_input_embeddings()

    def get_output_embeddings(self):
        return self.lm_head.decoder

    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, cache=None, past_buckets_states=None, labels=None,
                logits_to_keep=0, use_cache=None, **kwargs):
        cache = past_buckets_states if cache is None else cache
        out = self.reformer(input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds,
                            cache=cache, use_cache=use_cache, **kwargs)
        indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(out.last_hidden_state[:, indices])
        loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size) if labels is not None else None
        return ReformerCausalLMOutput(logits=logits, loss=loss, cache=out.cache)
