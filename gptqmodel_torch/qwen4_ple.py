# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen4 prompt-dependent n-gram embeddings and dilated convolution."""

import math
import re
from dataclasses import dataclass

import torch
from torch import nn

from .checkpoint import CheckpointIndexView
from .qwen4_ops import Qwen4ExpTextRMSNorm


def recover_embedding_ids(table, embeddings):
    # Bound the temporary comparison for checkpoints with a large vocabulary.
    ids = torch.full(embeddings.shape[:-1], -1, device=embeddings.device, dtype=torch.long)
    with torch.no_grad():
        for start in range(0, table.num_embeddings, 1024):
            matches = (embeddings.unsqueeze(-2) == table.weight[start : start + 1024]).all(dim=-1)
            batch, token, candidate = matches.nonzero(as_tuple=True)
            ids[batch, token] = candidate + start
    if (ids < 0).any():
        raise ValueError("Qwen4 MoE needs ple_input_ids for modified input embeddings")
    return ids


def _splitmix64(value):
    mask = (1 << 64) - 1
    value &= mask
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
    return value ^ (value >> 31)


def _prime_vocabularies(base, count):
    sizes = []
    value = max(2, base)
    while len(sizes) < count:
        if all(value % factor for factor in range(2, math.isqrt(value) + 1)):
            sizes.append(value)
        value += 1
    return sizes


class TorchNGramEmbedding(nn.Module):
    def __init__(self, config, embedding_dim, layer_idx, ple_layer_index=0):
        super().__init__()
        self.layer_idx = layer_idx
        self.ngram_size = config.ngram_size
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = config.heads_per_ngram
        self.ngram_heads = self.context_len * self.heads_per_ngram
        self.ple_layer_index = ple_layer_index
        self.unigram_vocab_size = config.vocab_size
        self.ngram_vocab_size_base = config.ngram_vocab_size_base
        self.seed = config.seed
        self.eos_token_id = config.eos_token_id
        if isinstance(self.eos_token_id, list):
            self.eos_token_id = self.eos_token_id[0]
        sizes = _prime_vocabularies(self.ngram_vocab_size_base, (ple_layer_index + 1) * self.ngram_heads)
        self.head_vocab_sizes = sizes[-self.ngram_heads :]
        self.head_offsets = [sum(self.head_vocab_sizes[:i]) for i in range(self.ngram_heads)]
        divisor = config.make_ngram_vocab_size_divisible_by
        self.total_vocab_size = math.ceil(sum(self.head_vocab_sizes) / divisor) * divisor
        maximum = torch.iinfo(torch.int64).max // self.unigram_vocab_size // 2
        values = torch.tensor(
            [
                2 * (_splitmix64(self.seed + 10007 * ple_layer_index + (i + 2) * 0x9E3779B97F4A7C15) % maximum) + 1
                for i in range(self.ngram_size)
            ]
        )
        self.register_buffer("layer_multipliers", values)
        self.register_buffer("ngram_heads_vocab_sizes", torch.tensor(self.head_vocab_sizes))
        self.register_buffer("ngram_heads_offsets", torch.tensor(self.head_offsets))
        width = embedding_dim // self.ngram_heads
        self.ngram_embedding = self.make_embedding(config, self.total_vocab_size, width)

    @staticmethod
    def make_embedding(config, rows, width):
        return nn.Embedding(rows, width)

    def _shift_right_ignore_eos(self, token_ids, shift, **kwargs):
        previous = token_ids
        for distance in range(shift):
            shifted = nn.functional.pad(previous, (1, 0), value=self.eos_token_id)[..., :-1]
            if distance:
                shifted = torch.where(previous == self.eos_token_id, self.eos_token_id, shifted)
            previous = shifted
        return previous

    def forward(self, input_ids, cache=None, **kwargs):
        length = input_ids.size(-1)
        if cache is not None:
            if cache.get_conv_state(self.layer_idx, 2) is None and length < self.context_len:
                input_ids = nn.functional.pad(input_ids, (self.context_len - length, 0), value=self.eos_token_id)
            input_ids = cache.update_conv_state(
                input_ids, self.layer_idx, state_idx=2, conv_kernel_size=self.context_len
            )
        hashed = input_ids * self.layer_multipliers[0]
        ids = []
        for offset in range(1, self.ngram_size):
            hashed = hashed ^ (
                self._shift_right_ignore_eos(input_ids, offset, **kwargs) * self.layer_multipliers[offset]
            )
            ids.extend([hashed[..., -length:]] * self.heads_per_ngram)
        buckets = torch.stack(ids, dim=-1) % self.ngram_heads_vocab_sizes + self.ngram_heads_offsets
        return self.ngram_embedding(buckets).flatten(-2)


class TorchPLELayer(nn.Module):
    embedding_class = TorchNGramEmbedding

    def __init__(self, config, layer_idx, ple_layer_index=0):
        super().__init__()
        self.layer_idx = layer_idx
        self.hc_count, self.hidden_size = config.hc_count, config.hidden_size
        size = config.hidden_size * config.hc_count
        self.ple_embedding = self.embedding_class(config, config.ple_embed_dim, layer_idx, ple_layer_index)
        self.key_proj = nn.Linear(config.ple_embed_dim, size, bias=False)
        self.value_proj = nn.Linear(config.ple_embed_dim, config.hidden_size, bias=False)
        self.norm_key = Qwen4ExpTextRMSNorm(size, config.hidden_size, config.rms_norm_eps)
        self.norm_query = Qwen4ExpTextRMSNorm(size, config.hidden_size, config.rms_norm_eps)
        self.norm_conv = Qwen4ExpTextRMSNorm(size, config.hidden_size, config.rms_norm_eps)
        self.conv1d = nn.Conv1d(
            size, size, config.ple_conv_kernel_size, dilation=config.ngram_size, groups=size, bias=False
        )
        self.short_conv_state_len = (config.ple_conv_kernel_size - 1) * config.ngram_size

    def forward(self, hidden_states, input_ids, cache=None, conv_mask=None, **kwargs):
        embeddings = self.ple_embedding(input_ids, cache, **kwargs)
        key = self.norm_key(self.key_proj(embeddings)).unflatten(-1, (self.hc_count, self.hidden_size))
        query = self.norm_query(hidden_states).reshape_as(key)
        score = (key * query).sum(-1) / math.sqrt(self.hidden_size)
        gain = (score.sign() * score.abs().sqrt()).sigmoid()
        branch = (self.value_proj(embeddings).unsqueeze(-2) * gain.unsqueeze(-1)).flatten(-2)
        if conv_mask is not None:
            branch = branch * conv_mask[:, -branch.size(1) :, None]
        conv = self.norm_conv(branch).transpose(1, 2)
        if conv_mask is not None:
            conv = conv * conv_mask[:, None, -conv.size(-1) :]
        if cache is not None:
            history = cache.get_conv_state(self.layer_idx, 1)
            joined = cache.update_conv_state(
                conv, self.layer_idx, state_idx=1, conv_kernel_size=self.short_conv_state_len
            )
            if history is not None:
                conv = joined
            else:
                conv = nn.functional.pad(conv, (self.short_conv_state_len, 0))
        else:
            conv = nn.functional.pad(conv, (self.short_conv_state_len, 0))
        return branch + nn.functional.silu(self.conv1d(conv)).transpose(1, 2)


@dataclass(frozen=True)
class _JoinedEmbedding:
    name: str
    parts: tuple
    shape: tuple
    dtype: torch.dtype

    def load(self):
        return self.assemble("cpu")

    def assemble(self, device, dtype=None):
        # The release table exceeds the single-read budget. Validate each
        # original row range and copy it directly into the final storage.
        result = torch.empty(self.shape, dtype=dtype or self.dtype, device=device)
        start = 0
        for part in self.parts:
            end = start + part.shape[0]
            budget = min(part.limits.max_materialized_bytes, 16 << 20)
            if part.wire.nbytes > budget:
                row_bytes = part.wire.nbytes // part.shape[0]
                stride = max(1, budget // row_bytes)
                for lo in range(0, part.shape[0], stride):
                    hi = min(lo + stride, part.shape[0])
                    result[start + lo : start + hi].copy_(part.load(rows=(lo, hi)))
            else:
                result[start:end].copy_(part.load())
            start = end
        result[start:].zero_()
        return result


def normalize_ple_index(index, layer_ids, model, *, backbone="model", split_parts):
    if not layer_ids:
        return index
    refs = dict(index.refs)
    # Legacy text checkpoints can keep a single PLE table and its hash
    # metadata at the model root, independently of the expert weight layout.
    if len(layer_ids) == 1:
        prefix = f"{backbone}.layers.{layer_ids[0] - 1}.ple.ple_embedding."
        for key in list(refs):
            if key.startswith("model.ngram_embedding."):
                canonical = prefix + key.removeprefix("model.")
            elif key.startswith("model.ple_embedding."):
                canonical = prefix + key.removeprefix("model.ple_embedding.")
            else:
                continue
            if canonical in refs:
                raise ValueError(f"Conflicting Qwen4 PLE aliases for {canonical}")
            refs[canonical] = refs.pop(key)
    for layer_idx in layer_ids:
        prefix = f"{backbone}.layers.{layer_idx - 1}.ple.ple_embedding."
        table = prefix + "ngram_embedding"
        name = table + ".weight"
        shape = tuple(model.get_submodule(table).weight.shape)
        shards = {}
        for key in list(refs):
            hit = re.fullmatch(re.escape(table) + r"\.shard_(\d+)\.weight", key)
            if hit:
                number = int(hit[1])
                if number in shards:
                    raise ValueError(f"Duplicate Qwen4 PLE shard {number}")
                shards[number] = refs.pop(key)
        if shards:
            if name in refs or sorted(shards) != list(range(len(shards))):
                raise ValueError(f"Conflicting or nonconsecutive Qwen4 PLE shards for {name}")
            if len(shards) != split_parts:
                raise ValueError(f"Incomplete Qwen4 PLE shards for {name}")
            parts = tuple(shards[i] for i in range(len(shards)))
        elif name in refs and (
            refs[name].shape != shape or refs[name].wire.nbytes > refs[name].limits.max_materialized_bytes
        ):
            parts = (refs.pop(name),)
        else:
            continue
        dtype = parts[0].dtype
        if dtype not in (torch.float16, torch.bfloat16, torch.float32) or any(
            len(part.shape) != 2 or part.shape[1] != shape[1] or part.dtype != dtype for part in parts
        ):
            raise ValueError(f"Incompatible Qwen4 PLE shard dimensions or dtype for {name}")
        if sum(part.shape[0] for part in parts) > shape[0]:
            raise ValueError(f"Excess Qwen4 PLE rows for {name}")
        refs[name] = _JoinedEmbedding(name, parts, shape, dtype)
    return CheckpointIndexView(refs)
