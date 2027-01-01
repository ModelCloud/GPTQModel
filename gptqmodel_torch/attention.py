# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""PyTorch tensor operations for grouped-query attention."""

import torch
from torch import nn
from torch.nn import functional as F


class _AttnProjections(nn.Module):
    output_projection_name = "out"

    def __init__(self, config, *, qkv_bias=True, fused_qkv=False, out_bias=True):
        super().__init__()
        width = config["hidden_size"]
        self.attn_heads = config["attn_heads"]
        if width % self.attn_heads:
            raise ValueError("Attention hidden_size must be divisible by attn_heads")
        self.fused_qkv = nn.Linear(width, 3 * width, bias=qkv_bias) if fused_qkv else None
        if self.fused_qkv is None:
            self.k = nn.Linear(width, width, bias=qkv_bias)
            self.v = nn.Linear(width, width, bias=qkv_bias)
            self.q = nn.Linear(width, width, bias=qkv_bias)
        self.add_module(self.output_projection_name, nn.Linear(width, width, bias=out_bias))

    def project_qkv(self, tokens):
        if self.fused_qkv is not None:
            return self.fused_qkv(tokens).chunk(3, dim=-1)
        return self.q(tokens), self.k(tokens), self.v(tokens)


def normalize_empty_attn_queries(query, mask, *, empty=None):
    """Give fully masked queries the eager finite-mask softmax's uniform weights."""
    if mask is None:
        return query, None
    if empty is None:
        empty = mask.ne(0).all(-1, keepdim=True)
    return query.masked_fill(empty, 0), mask.masked_fill(empty, 0)


def image_attn_bias(visibility, patches, dtype, *, unmask_empty_queries=False):
    """Expand per-slot visibility to patch bias and return the visible query rows."""
    allowed = visibility.unsqueeze(1).bool()
    visible_rows = allowed.any(dim=-1, keepdim=True)
    if unmask_empty_queries:
        allowed = allowed | ~visible_rows
    # Apply the bias per slot before expanding the patch dimension.
    zero = torch.zeros((), dtype=dtype, device=allowed.device)
    bias = torch.where(allowed, zero, torch.finfo(dtype).min)
    return bias.repeat_interleave(patches, dim=-1), visible_rows


def split_heads(projected, head_dim):
    """Split the final projection dimension into heads and channels."""
    return projected.unflatten(-1, (-1, head_dim))


def split_gated_query(projected, head_dim, gate_dim=None):
    """Separate the query and output gate stored side by side in each head."""
    gate_dim = head_dim if gate_dim is None else gate_dim
    return split_heads(projected, head_dim + gate_dim).split((head_dim, gate_dim), dim=-1)


def repeat_kv(hidden_states, n_rep):
    if n_rep == 1:
        return hidden_states
    return hidden_states.repeat_interleave(n_rep, dim=1)


def expand_grouped_kv(hidden_states, n_rep):
    if n_rep == 1:
        return hidden_states
    groups = hidden_states.unsqueeze(2).expand(-1, -1, n_rep, -1, -1)
    return groups.flatten(1, 2)


def expand_single_head_kv(hidden_states, n_rep):
    if n_rep == 1:
        return hidden_states
    if hidden_states.size(1) == 1:
        return hidden_states.expand(-1, n_rep, -1, -1)
    return hidden_states.repeat_interleave(n_rep, dim=1)


def qwen_eager_attn(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    key = expand_single_head_kv(key, module.kv_groups)
    value = expand_single_head_kv(value, module.kv_groups)
    return eager_attn(module, query, key, value, attention_mask, scaling, dropout)


def eager_grouped_attn(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    key = repeat_kv(key, module.kv_groups)
    value = repeat_kv(value, module.kv_groups)
    return eager_attn(module, query, key, value, attention_mask, scaling, dropout)


def expanded_eager_attn(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    key = expand_grouped_kv(key, module.kv_groups)
    value = expand_grouped_kv(value, module.kv_groups)
    return eager_attn(module, query, key, value, attention_mask, scaling, dropout)


def sliced_mask_eager_attn(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    if attention_mask is not None:
        attention_mask = attention_mask[:, :, :, :key.size(-2)]
    return expanded_eager_attn(module, query, key, value, attention_mask, scaling, dropout)


def eager_attn(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    scores = (query @ key.transpose(-2, -1)) * scaling
    if attention_mask is not None:
        scores = scores + attention_mask
    weights = scores.softmax(dim=-1, dtype=torch.float32).to(query.dtype)
    weights = F.dropout(weights, dropout, training=module.training)
    return (weights @ value).transpose(1, 2).contiguous(), weights


def encoder_eager_attn(
    module, query, key, value, attention_mask=None, scaling=None, dropout=0.0, position_bias=None, **kwargs
):
    if scaling is None:
        scaling = query.size(-1) ** -0.5
    scores = (query @ key.transpose(-1, -2)) * scaling
    if position_bias is not None:
        scores = scores + position_bias
    if attention_mask is not None:
        scores = scores + attention_mask
    weights = F.dropout(scores.softmax(-1), dropout, module.training)
    return (weights @ value).transpose(1, 2).contiguous(), weights


def softcapped_eager_attn(module, query, key, value, attention_mask, dropout=0.0, scaling=None, softcap=None, **kwargs):
    keys = repeat_kv(key, module.kv_groups)
    if scaling is None:
        scaling = query.shape[-1] ** -0.5
    if getattr(module, "divide_scaling", False):
        scores = (query @ keys.transpose(-1, -2)) / module.scaling_divisor
    else:
        scores = (query @ keys.transpose(-1, -2)) * scaling
    if softcap is not None:
        scores = (scores / softcap).tanh() * softcap
    if attention_mask is not None:
        scores = scores + attention_mask
    if getattr(module, "model_dtype_softmax", False):
        weights = scores.softmax(dim=-1)
    else:
        weights = scores.softmax(dim=-1, dtype=torch.float32).to(query.dtype)
    weights = F.dropout(weights, p=dropout, training=module.training)
    context = weights @ repeat_kv(value, module.kv_groups)
    return context.transpose(1, 2).contiguous(), weights


def selected_gqa(query, key, value, indices, mask, *, transform=None):
    """Attend to selected keys per query and KV group without repeating the full cache."""
    batch, heads, length, width = query.shape
    groups = key.size(1)
    selected = indices.size(-1)
    indices = indices.expand(batch, groups, length, selected)
    rows = torch.arange(batch, device=query.device)[:, None, None, None]
    group_ids = torch.arange(groups, device=query.device)[None, :, None, None]
    key, value = key[rows, group_ids, indices], value[rows, group_ids, indices]
    if transform is not None:
        key, value = transform(key), transform(value)
    query = query.unflatten(1, (groups, heads // groups)).transpose(2, 3)
    output = F.scaled_dot_product_attention(
        query.reshape(-1, heads // groups, 1, width),
        key.reshape(-1, 1, selected, width),
        value.reshape(-1, 1, selected, value.size(-1)),
        attn_mask=mask.expand_as(indices).reshape(-1, 1, 1, selected),
    )
    return output.reshape(batch, groups, length, heads // groups, value.size(-1)).transpose(2, 3).flatten(1, 2)


def doge_attn_bias(value, mask, queries, groups, decay, project_decay, keep):
    """Rank visible keys by Doge's value-dependent bias, breaking ties by position."""
    keys = value.size(-2)
    projected = project_decay(value.transpose(1, 2).flatten(2))
    bias = (F.softplus(projected) * decay).exp().transpose(1, 2).unsqueeze(-2)
    if mask is None:
        allowed = torch.ones(queries, keys, device=value.device, dtype=torch.bool).tril(keys - queries)
    elif mask.dtype == torch.bool:
        allowed = mask
    else:
        allowed = mask == 0
    if allowed.ndim == 4 and allowed.size(1) == bias.size(1) * groups:
        bias = repeat_kv(bias, groups)
    minimum = torch.finfo(value.dtype).min
    bias = bias.expand(-1, -1, queries, -1).masked_fill(~allowed, minimum)
    if keys > keep:
        # Unstable top-k can pick different valid keys after padding to the batch width.
        order = bias.argsort(dim=-1, descending=True, stable=True)[..., :keep]
        selected = torch.zeros_like(bias, dtype=torch.bool).scatter_(-1, order, True)
        bias = bias.masked_fill(~selected, minimum)
    return repeat_kv(bias, value.size(1) * groups // bias.size(1))


def eager_gqa(
    query, key, value, attention_mask, scaling, groups, dropout, training, *,
    sinks=None, causal=False, normalize_sink_weights=False, score_dtype=None,
    sink_lse_in_input_dtype=False, weight_dtype=None,
):
    """Return sequence-major context and the post-dropout attention weights."""
    scoring_query = query if score_dtype is None else query.to(score_dtype)
    scoring_key = key if score_dtype is None else key.to(score_dtype)
    keys = repeat_kv(scoring_key, groups)
    if score_dtype is None:
        scores = (scoring_query @ keys.transpose(-1, -2)) * scaling
    else:
        # An explicit score dtype must not be overridden by active autocast.
        with torch.autocast(device_type=query.device.type, enabled=False):
            scores = (scoring_query @ keys.transpose(-1, -2)) * scaling
    queries, columns = scores.shape[-2:]
    if causal and attention_mask is None and queries > 1:
        attention_mask = torch.ones(queries, columns, dtype=torch.bool, device=query.device).tril_(columns - queries)
    if attention_mask is not None:
        if attention_mask.dtype == torch.bool:
            scores = scores.masked_fill(~attention_mask, torch.finfo(scores.dtype).min)
        else:
            scores = scores + attention_mask
    if normalize_sink_weights:
        sink_scores = sinks.view(1, -1, 1, 1).expand(*scores.shape[:-1], 1)
        scores = torch.cat((scores, sink_scores), dim=-1)
    softmax_dtype = torch.float64 if scores.dtype == torch.float64 else torch.float32
    weights = F.softmax(scores, dim=-1, dtype=softmax_dtype).to(
        query.dtype if weight_dtype is None else weight_dtype
    )
    if normalize_sink_weights:
        weights = weights[..., :-1]
    weights = F.dropout(weights, p=dropout, training=training)
    result = weights @ repeat_kv(value, groups)
    if sinks is not None and not normalize_sink_weights:
        # A learned sink contributes to the denominator with a zero value vector.
        # GraniteSWA's reference computes LSE in score dtype before promoting the sigmoid.
        if sink_lse_in_input_dtype:
            evidence = scores.logsumexp(dim=-1, keepdim=True)
            share = (evidence - sinks.view(1, -1, 1, 1)).to(torch.float32).sigmoid().to(result.dtype)
        else:
            evidence = scores.float().logsumexp(dim=-1, keepdim=True)
            share = (evidence - sinks.view(1, -1, 1, 1)).sigmoid().to(result.dtype)
        result = torch.where(evidence.isneginf(), 0, result * share)
    return result.transpose(1, 2).contiguous(), weights


def eager_gqa_forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    return eager_gqa(query, key, value, attention_mask, scaling, module.kv_groups, dropout, module.training)


_ATTN_SCORE_ELEMENTS = 4 * 1024**2


def _tile_mask(mask, start, stop, queries):
    if mask is None:
        return None
    if mask.ndim < 2:
        raise ValueError("attention_mask must have at least two dimensions")
    mask_queries = mask.shape[-2]
    if mask_queries == queries:
        return mask[..., start:stop, :]
    if mask_queries == 1:
        return mask
    raise ValueError(f"attention_mask query length {mask_queries} does not match {queries}")


def tiled_eager_gqa(
    query, key, value, attention_mask, scaling, groups, dropout, training, *,
    output_attentions=False, causal=False,
):
    """Eager GQA with query-row tiling that preserves reference softmax math."""
    batch, heads, queries, dim = query.shape
    kv_heads, keys = key.shape[1:3]
    if groups < 1 or heads % groups or kv_heads != heads // groups:
        raise ValueError(
            f"invalid grouped-query shapes: heads={heads}, key_heads={kv_heads}, groups={groups}"
        )
    if value.shape[1] != kv_heads:
        raise ValueError("key and value must have the same number of heads")
    if queries == 0:
        context = query.new_empty((batch, heads, 0, value.size(-1)))
        weights = query.new_empty((batch, heads, 0, keys)) if output_attentions else None
        return context.transpose(1, 2).contiguous(), weights

    rows = max(1, _ATTN_SCORE_ELEMENTS // max(1, batch * heads * keys))
    if dropout > 0.0 and training:
        # Preserve the reference's single dropout draw over the full tensor.
        rows = max(rows, queries)

    grouped_query = query.reshape(batch, kv_heads, groups, queries, dim)
    grouped_key = key.unsqueeze(2)
    grouped_value = value.unsqueeze(2)
    weights = (
        query.new_empty((batch, heads, queries, keys))
        if output_attentions
        else None
    )
    contexts = []
    for start in range(0, queries, rows):
        stop = min(start + rows, queries)
        scores = torch.matmul(
            grouped_query[..., start:stop, :],
            grouped_key.transpose(-1, -2),
        ) * scaling
        scores = scores.reshape(batch, heads, stop - start, keys)
        tile_mask = _tile_mask(attention_mask, start, stop, queries)
        if tile_mask is None and causal and queries > 1:
            key_positions = torch.arange(keys, device=query.device)
            query_positions = torch.arange(
                start + keys - queries, stop + keys - queries, device=query.device
            )
            tile_mask = key_positions <= query_positions[:, None]
        if tile_mask is not None:
            if tile_mask.dtype == torch.bool:
                minimum = torch.finfo(scores.dtype).min
                zero = torch.zeros((), dtype=scores.dtype, device=scores.device)
                mask = torch.where(
                    tile_mask,
                    zero,
                    torch.full((), minimum, dtype=scores.dtype, device=scores.device),
                )
                scores = scores + mask
            else:
                scores = scores + tile_mask
        softmax_dtype = torch.float64 if scores.dtype == torch.float64 else torch.float32
        tile_weights = torch.nn.functional.softmax(scores, dim=-1, dtype=softmax_dtype).to(query.dtype)
        if dropout > 0.0:
            tile_weights = torch.nn.functional.dropout(tile_weights, p=dropout, training=training)
        if weights is not None:
            weights[:, :, start:stop, :] = tile_weights
        context = torch.matmul(
            tile_weights.reshape(batch, kv_heads, groups, stop - start, keys),
            grouped_value,
        ).reshape(batch, heads, stop - start, value.size(-1))
        contexts.append(context)
    context = contexts[0] if len(contexts) == 1 else torch.cat(contexts, dim=2)
    return context.transpose(1, 2).contiguous(), weights


def tiled_eager_grouped_attn(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    return tiled_eager_gqa(
        query,
        key,
        value,
        attention_mask,
        scaling,
        module.kv_groups,
        dropout,
        module.training,
        output_attentions=kwargs.get("output_attentions", False),
        causal=bool(kwargs.get("is_causal", False)),
    )


def bounded_math_attn(q, k, v, mask, scale, *, sinks=None):
    batch, heads, queries, _ = q.shape
    kv_heads, keys = k.shape[1:3]
    kv_groups = heads // kv_heads
    # FP32 contractions can also change rounded results across CUDA prefill
    # and append shapes. Use FP64 there and keep the score budget in bytes.
    wide_dtype = torch.float64 if q.device.type == "cuda" else torch.float32
    score_elements = _ATTN_SCORE_ELEMENTS // (2 if wide_dtype == torch.float64 else 1)
    columns = keys + (sinks is not None)
    group_stride = max(1, min(kv_heads, score_elements // max(1, batch * kv_groups * columns)))
    query_stride = max(1, score_elements // max(1, batch * group_stride * kv_groups * columns))
    result = torch.empty_like(q) if q.size(-1) == v.size(-1) else q.new_empty((*q.shape[:-1], v.size(-1)))
    key_positions = torch.arange(keys, device=q.device) if mask is None and queries > 1 else None
    # Bound the math operator's scores by tiling queries and KV-head groups,
    # with a one-query/group minimum. This leaves SDPA backend flags alone.
    for group_start in range(0, kv_heads, group_stride):
        group_stop = min(group_start + group_stride, kv_heads)
        groups = slice(group_start, group_stop)
        head_slice = slice(group_start * kv_groups, group_stop * kv_groups)
        key, value = k[:, groups].to(wide_dtype), v[:, groups].to(wide_dtype)
        if sinks is not None:
            # The sink contributes its own logit and a zero value vector.
            key, value = F.pad(key, (0, 0, 0, 1)), F.pad(value, (0, 0, 0, 1))
            sink = sinks[head_slice].to(wide_dtype).view(1, -1, 1, 1)
        head_mask = mask[..., head_slice, :, :] if mask is not None and mask.ndim >= 3 and mask.size(-3) > 1 else mask
        for start in range(0, queries, query_stride):
            stop = min(start + query_stride, queries)
            query_mask = head_mask
            if key_positions is not None:
                query_positions = torch.arange(start + keys - queries, stop + keys - queries, device=q.device)
                query_mask = key_positions <= query_positions[:, None]
            elif query_mask is not None and query_mask.size(-2) != 1:
                query_mask = query_mask[..., start:stop, :]
            if query_mask is not None:
                if query_mask.dtype == torch.bool:
                    query_mask = torch.zeros_like(query_mask, dtype=wide_dtype).masked_fill_(~query_mask, float("-inf"))
                else:
                    query_mask = query_mask.to(wide_dtype)
            if sinks is not None:
                if query_mask is None:
                    query_mask = q.new_zeros((1, 1, 1, keys), dtype=wide_dtype)
                query_mask, _ = torch.broadcast_tensors(query_mask, sink)
                query_mask = torch.cat((query_mask, sink.expand(*query_mask.shape[:-1], 1)), dim=-1)
            result[:, head_slice, start:stop] = torch._scaled_dot_product_attention_math(
                q[:, head_slice, start:stop].to(wide_dtype), key, value, query_mask, scale=scale, enable_gqa=kv_groups != 1,
            )[0]
    return result

class BoundedMathAttn:
    """Use bounded score tiles for low-precision attention with prefix-sensitive routing."""

    def attend(self, q, k, v, mask):
        if q.dtype in (torch.float16, torch.bfloat16):
            return bounded_math_attn(q, k, v, mask, self.scale)
        return super().attend(q, k, v, mask)


def eager_masked_grouped_attn(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    return eager_gqa(query, key, value, attention_mask, scaling, module.kv_groups, dropout, module.training)



def alibi_key_padding(attention_mask, causal_mask, batch_size, live_length):
    """Return a 2D key-validity mask aligned with the allocated attention keys."""
    capacity = causal_mask.size(-1)
    if attention_mask is None:
        live = torch.arange(capacity, device=causal_mask.device) < live_length
        return live.expand(batch_size, -1)
    if attention_mask.ndim == 2:
        padding = attention_mask[:, :capacity].to(device=causal_mask.device)
        return torch.nn.functional.pad(padding, (0, capacity - padding.size(1)))
    allowed = causal_mask
    if allowed.dtype != torch.bool:
        allowed = allowed > torch.finfo(allowed.dtype).min
    return allowed.any(dim=(1, 2))
