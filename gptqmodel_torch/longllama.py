# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""LongLLaMA with window-relative rotary positions and focused memory pages."""

from collections import defaultdict
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .attention import split_heads
from .llama import _Attn, _Layer, _positive_int, _rotary_inv_freq, _rotate, _StandaloneDecoder
from .nn import rotary_cos_sin
from .olmo2 import _Olmo2Norm
from .outputs import DecoderOutput


# Bound attention scratch by head and query tiles. The floor is one head/query.
_TILE_BYTES = 16 * 1024**2
_MEMORY_DTYPES = {str(t).removeprefix("torch."): t for t in (torch.float16, torch.bfloat16, torch.float32, torch.float64)}


@dataclass(frozen=True)
class _MemoryPage:
    keys: torch.Tensor
    values: torch.Tensor
    valid: torch.Tensor

    @property
    def length(self):
        return self.keys.size(-2)

    def head_slice(self, heads, dtype):
        return self.keys[:, heads].to(dtype), self.values[:, heads].to(dtype)


@dataclass(frozen=True)
class _BatchedMemoryPage:
    """Group per-request pages without copying all memory into a batch tensor."""

    rows: tuple[_MemoryPage, ...]

    @property
    def length(self):
        return self.rows[0].length

    @property
    def valid(self):
        return torch.cat([row.valid for row in self.rows])

    def head_slice(self, heads, dtype):
        parts = [row.head_slice(heads, dtype) for row in self.rows]
        return tuple(torch.cat(batch) for batch in zip(*parts, strict=True))


@dataclass(frozen=True)
class _LayerState:
    keys: torch.Tensor | None = None
    values: torch.Tensor | None = None
    memory: tuple[_MemoryPage | _BatchedMemoryPage, ...] = ()


@dataclass(frozen=True)
class LongLlamaCache:
    """Unrotated local KV plus immutable pages from completed FoT windows."""

    layers: tuple[_LayerState, ...]
    positions: torch.Tensor
    valid: torch.Tensor

    def get_local_length(self):
        return self.positions.size(-1)

    def get_seq_length(self):
        if self.get_local_length():
            return int(self.positions.max()) + 1
        return sum(self.geometry[1])

    @property
    def geometry(self):
        pages = next((state.memory for state in self.layers if state.memory), ())
        return self.get_local_length(), tuple(page.length for page in pages)

    @classmethod
    def gather(cls, rows):
        if len(rows) == 1:
            return rows[0]
        states = []
        for group in zip(*(row.layers for row in rows), strict=True):
            keys = None if group[0].keys is None else torch.cat([state.keys for state in group])
            values = None if group[0].values is None else torch.cat([state.values for state in group])
            pages = tuple(_BatchedMemoryPage(peers) for peers in zip(*(state.memory for state in group), strict=True))
            states.append(_LayerState(keys, values, pages))
        return cls(tuple(states), torch.cat([row.positions for row in rows]), torch.cat([row.valid for row in rows]))

    def row(self, index, previous):
        def own(tensor):
            return tensor[index:index+1].clone() if tensor is not None else None

        layers = []
        for number, state in enumerate(self.layers):
            old = previous.layers[number].memory if previous is not None else ()
            # Successive steps only append to memory. Reuse this request's old
            # pages instead of copying a batched view of its complete history.
            new = tuple(
                _MemoryPage(own(p.keys), own(p.values), own(p.valid))
                for p in state.memory[len(old):]
            )
            layers.append(_LayerState(own(state.keys), own(state.values), old + new))
        return LongLlamaCache(tuple(layers), own(self.positions), own(self.valid))


@dataclass
class _Segment:
    previous: tuple[_LayerState, ...]
    discarded_valid: torch.Tensor
    local_enabled: bool
    flush: bool
    next_layers: list


class _LongLlamaAttn(_Attn):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.rotary_emb = nn.Module()
        rope = {"type": "default", "theta": config.get("rope_theta", 10000.0)}
        self.rotary_emb.register_buffer("inv_freq", _rotary_inv_freq(head_dim, rope, None))
        self.use_memory = index in config["mem_layers"]
        self.use_positionals = not self.use_memory or config["mem_positionals"]
        self.memory_dtype = _MEMORY_DTYPES[config["mem_dtype"]]
        self.grouping = config.get("mem_attention_grouping") if self.use_memory else None
        self.torch_attention = config["torch_attention"]

    def _page(self, keys, values, valid):
        # FoT memory rotates keys at position zero. Its rotation is identity,
        # so the unrotated local tensor is already in memory coordinates.
        return _MemoryPage(keys.to(self.memory_dtype), values.to(self.memory_dtype), valid)

    def _context(self, q, k, v, local_valid, memory):
        batch, heads, queries, width = q.shape
        local = k.size(2)
        memory_valid = torch.cat([page.valid for page in memory], dim=-1) if memory else None
        columns = local + (memory_valid.size(-1) if memory else 0)
        head_limit, query_limit = self.grouping or (heads, queries)
        item = max(4, q.element_size())
        head_stride = min(head_limit, max(1, _TILE_BYTES // (batch * columns * width * item * 2)))
        query_stride = min(query_limit, max(1, _TILE_BYTES // (batch * head_stride * columns * item)))
        context = torch.empty_like(q)
        floor = torch.finfo(q.dtype).min
        clamped_floor = max(float(floor), -1_000_000.0)
        key_positions = torch.arange(local, device=q.device)
        padding = torch.zeros_like(local_valid, dtype=q.dtype).masked_fill_(~local_valid, floor)
        if memory:
            memory_padding = torch.zeros_like(memory_valid, dtype=q.dtype).masked_fill_(~memory_valid, floor)
        for h in range(0, heads, head_stride):
            hs = slice(h, h + head_stride)
            local_k, local_v = k[:, hs], v[:, hs]
            if memory:
                tiles = [page.head_slice(hs, k.dtype) for page in memory]
                memory_k, memory_v = (torch.cat(parts, dim=-2) for parts in zip(*tiles, strict=True))
                values = torch.cat((local_v, memory_v), dim=-2)
            else:
                values = local_v
            if self.torch_attention:
                keys = torch.cat((local_k, memory_k), dim=-2) if memory else local_k
            for start in range(0, queries, query_stride):
                stop = min(start + query_stride, queries)
                query = q[:, hs, start:stop]
                causal = key_positions <= key_positions[local - queries + start:local - queries + stop, None]
                blocked = torch.zeros_like(causal, dtype=q.dtype).masked_fill_(~causal, floor)
                bias = padding[:, None, None, :] + blocked
                if self.torch_attention:
                    if memory:
                        memory_bias = memory_padding[:, None, None, :].expand(-1, 1, stop - start, -1)
                        bias = torch.cat((bias, memory_bias), dim=-1)
                    output = F.scaled_dot_product_attention(query, keys, values, attn_mask=bias)
                else:
                    scores = ((query @ local_k.transpose(-1, -2)) / width**0.5 + bias).clamp_min_(clamped_floor)
                    if memory:
                        remote = (query @ memory_k.transpose(-1, -2)) / width**0.5
                        remote = (remote + memory_padding[:, None, None, :]).clamp_min_(clamped_floor)
                        scores = torch.cat((scores, remote), dim=-1)
                    output = scores.softmax(dim=-1, dtype=torch.float32).to(query.dtype) @ values
                context[:, hs, start:stop] = output
        return context

    def forward(self, x, rotations, mask, cache):
        q, k, v = (split_heads(y, self.head_dim).transpose(1, 2) for y in self.project_qkv(x))
        old = cache.previous[self.index]
        memory = old.memory
        if old.keys is not None:
            if cache.flush:
                if self.use_memory:
                    memory += (self._page(old.keys, old.values, cache.discarded_valid),)
            else:
                k = torch.cat((old.keys, k), dim=-2)
                v = torch.cat((old.values, v), dim=-2)
        if self.use_positionals:
            angle = rotary_cos_sin(rotations, self.rotary_emb.inv_freq, q.dtype)
            cos, sin = (table.unsqueeze(1) for table in angle)
            queries = q.size(-2)
            q = _rotate(q, cos[..., -queries:, :], sin[..., -queries:, :])
            rotated = _rotate(k, cos, sin)
        else:
            rotated = k
        output = self._context(q, rotated, v, mask, memory)
        if cache.local_enabled:
            state = _LayerState(k, v, memory)
        else:
            if self.use_memory:
                memory += (self._page(k, v, mask),)
            state = _LayerState(memory=memory)
        cache.next_layers.append(state)
        return self.project_output(output.transpose(1, 2).reshape(*x.shape))


class _LongLlamaLayer(_Layer):
    attn_class = _LongLlamaAttn
    norm_class = _Olmo2Norm


class StandaloneLongLlama(_StandaloneDecoder):
    family = "longllama"
    layer_class = _LongLlamaLayer
    norm_class = _Olmo2Norm
    keep_in_fp32 = ("inv_freq",)
    dispatch_model_masks = True
    dispatch_full_prefill = True

    def __init__(self, config):
        config = {
            "rms_norm_eps": 1e-6, "mem_positionals": True, "mem_dtype": "bfloat16",
            "torch_attention": False, "tie_word_embeddings": False, **config,
        }
        context = _positive_int(config.get("max_position_embeddings", 2048), "max_position_embeddings")
        self.context_window = context
        self.last_context = self._last_context(config.get("last_context_length", 1024))
        layers = _positive_int(config.get("layers_hidden"), "layers_hidden")
        memory_layers = config.get("mem_layers")
        if memory_layers is None:
            memory_layers = []
        if not isinstance(memory_layers, list) or any(type(i) is not int or not 0 <= i < layers for i in memory_layers):
            raise ValueError("LongLLaMA memory layers must be valid layer indices")
        if not isinstance(config["mem_dtype"], str) or config["mem_dtype"] not in _MEMORY_DTYPES or any(
            type(config[key]) is not bool for key in ("mem_positionals", "torch_attention")
        ):
            raise ValueError("Invalid LongLLaMA memory dtype or attention settings")
        grouping = config.get("mem_attention_grouping")
        if grouping is not None and (
            not isinstance(grouping, (list, tuple)) or len(grouping) != 2
            or any(type(n) is not int or n < 1 for n in grouping)
        ):
            raise ValueError("LongLLaMA attention grouping must contain two positive integers")
        heads = config.get("attn_heads")
        if config.get("kv_heads", heads) != heads:
            raise ValueError("LongLLaMA uses one key/value head per query head")
        if config.get("attention_bias") or config.get("mlp_bias") or config.get("sliding_window") is not None:
            raise ValueError("Unsupported LongLLaMA projection or local attention settings")
        config["mem_layers"] = memory_layers
        super().__init__(config)
        if self.rope["type"] != "default" or self.head_dim * heads != config["hidden_size"]:
            raise ValueError("LongLLaMA requires its released rotary and head geometry")
        self._empty_layers = (_LayerState(),) * layers

    def _last_context(self, length):
        if _positive_int(length, "last_context_length") > self.context_window:
            raise ValueError("last_context_length must fit the LongLLaMA context window")
        return length

    def _segment(self, hidden, cache, positions, mask, use_cache):
        old_length = cache.get_local_length()
        query_length = hidden.size(1)
        flush = old_length + query_length > self.context_window
        discarded = mask[:, :old_length] if flush else mask[:, :0]
        if flush:
            mask = mask[:, old_length:]
        elif old_length:
            positions = torch.cat((cache.positions, positions), dim=-1)
        segment = _Segment(cache.layers, discarded, use_cache, flush, [])
        relative = positions - positions.amin(dim=-1, keepdim=True)
        for block in self.model.layers:
            hidden = block(hidden, relative, mask, segment)
        next_positions = positions if use_cache else positions[:, :0]
        next_mask = mask if use_cache else mask[:, :0]
        return self.model.norm(hidden), LongLlamaCache(tuple(segment.next_layers), next_positions, next_mask)

    def _dispatch(self, ids, cache, last_context):
        cohorts = defaultdict(list)
        requests = cache.requests
        states = [req.model_state.get("longllama") for req in requests]
        for row, state in enumerate(states):
            cohorts[None if state is None else state.geometry].append(row)
        rows = [None] * len(states)
        pending = []
        for geometry, members in cohorts.items():
            past = LongLlamaCache.gather([states[i] for i in members]) if geometry is not None else None
            batch = self(ids[members], cache=past, use_cache=True, last_context_length=last_context, logits_to_keep=1)
            for index, member in enumerate(members):
                state = batch.cache if len(members) == 1 else batch.cache.row(index, states[member])
                rows[member] = batch.logits[index]
                pending.append((member, state))
        for row, state in pending:
            requests[row].model_state["longllama"] = state
        return DecoderOutput(torch.stack(rows), cache)

    def _dispatch_settings(self, **kwargs):
        # Full prefill makes window partitioning depend on the complete prompt.
        # The generic radix index cannot restore a prefix from another partition.
        from .kv_policy import KVCacheConfig

        settings = super()._dispatch_settings(**kwargs)
        kv = settings["kv"] or KVCacheConfig(backend="paged", attn="gather")
        if kv.radix is not None:
            raise ValueError("LongLlama cannot reuse radix prefixes across window partitions")
        return dict(settings, sliding_window=self.context_window, kv=kv)

    def forward(
        self, input_ids=None, position_ids=None, attention_mask=None, cache=None, use_cache=False,
        *, inputs_embeds=None, last_context_length=None, logits_to_keep=0,
    ):
        last_context = self.last_context if last_context_length is None else self._last_context(last_context_length)
        if getattr(cache, "is_paged_dispatch_cache", False):
            return self._dispatch(input_ids, cache, last_context)
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids or inputs_embeds")
        if type(logits_to_keep) is not int or logits_to_keep < 0:
            raise ValueError("logits_to_keep must be a nonnegative integer")
        if input_ids is not None:
            source = input_ids
            if source.ndim != 2 or not all(source.shape[:2]):
                raise ValueError("LongLLaMA input_ids must be a nonempty [batch, sequence] tensor")
        else:
            source = inputs_embeds
            if source.ndim != 3 or not all(source.shape[:2]) or source.size(-1) != self.config["hidden_size"]:
                raise ValueError("Expected nonempty LongLLaMA input of shape [batch, sequence, hidden]")
        batch, length = source.shape[:2]
        ids = torch.arange(length, device=source.device).unsqueeze(0)
        if cache is None:
            cache = LongLlamaCache(self._empty_layers, ids[:, :0].expand(batch, -1), ids[:, :0].bool().expand(batch, -1))
        if (
            not isinstance(cache, LongLlamaCache) or cache.positions.size(0) != batch
            or len(cache.layers) != len(self.model.layers)
        ):
            raise ValueError("LongLLaMA requires a FoT cache matching the batch")
        local_length = cache.get_local_length()
        if local_length and not use_cache:
            raise ValueError("LongLLaMA local cache requires use_cache=True")
        if position_ids is None:
            position_ids = ids + (cache.positions.amax(dim=-1, keepdim=True) + 1 if local_length else 0)
        self.validate_position_ids(position_ids, batch, length)
        position_ids = position_ids.to(dtype=torch.long).expand(batch, -1)
        if attention_mask is None:
            attention_mask = torch.cat((cache.valid, torch.ones((batch, length), dtype=torch.bool, device=source.device)), dim=-1)
        else:
            if attention_mask.ndim != 2 or attention_mask.shape[0] != batch or attention_mask.size(1) < local_length + length:
                raise ValueError("LongLLaMA attention_mask must cover local cache and input tokens")
            attention_mask = attention_mask[:, -(local_length + length):].bool()

        memory_length = max(length - last_context, 0)
        spans = [(start, min(start + self.context_window, memory_length)) for start in range(0, memory_length, self.context_window)]
        spans.append((memory_length, length))
        outputs = []
        logits_start = max(0, length - logits_to_keep) if logits_to_keep else 0
        for start, stop in spans:
            end = local_length + stop
            mask = attention_mask[:, end - cache.get_local_length() - (stop - start):end]
            piece = source[:, start:stop]
            hidden = self.embed(piece) if input_ids is not None else piece
            hidden, cache = self._segment(
                hidden, cache, position_ids[:, start:stop], mask,
                use_cache and (stop == length or cache.get_local_length() > 0),
            )
            if stop > logits_start:
                outputs.append(hidden[:, max(0, logits_start - start):])
        cache = cache if cache.get_local_length() or cache.geometry[1] else None
        hidden = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1)
        return DecoderOutput(self.project_logits(hidden), cache)
