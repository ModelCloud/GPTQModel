# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned FlashAttention bridge.

The kernel packages remain optional dependencies. This module selects an
installed implementation, prepares padded or packed inputs for it, and maps
GPT-QModel attention arguments onto the kernel's supported keyword names.
"""

from __future__ import annotations

import importlib
import inspect
import logging

import torch
import torch.nn.functional as F
from torch import nn

from .compiler import is_torchdynamo_compiling
from .import_utils import is_flash_attn_2_available


logger = logging.getLogger(__name__)

_LOADED_IMPLEMENTATION = None
_KERNEL_FUNCTIONS = None

_KERNEL_FALLBACKS = {
    "flash_attention_2": "kernels-community/flash-attn2",
    "flash_attention_3": "kernels-community/vllm-flash-attn3",
    "flash_attention_4": "kernels-community/flash-attn4",
}


def _warn_once(message: str) -> None:
    if message not in _warned:
        _warned.add(message)
        logger.warning(message)


_warned: set[str] = set()


def _import_kernel_module(implementation: str):
    if implementation == "flash_attention_2":
        module = importlib.import_module("flash_attn")
        return (
            module.flash_attn_func,
            getattr(module, "flash_attn_varlen_func", None),
            getattr(module, "flash_attn_with_kvcache", None),
        )
    if implementation == "flash_attention_3":
        module = importlib.import_module("flash_attn_interface")
        return (
            module.flash_attn_func,
            getattr(module, "flash_attn_varlen_func", None),
            getattr(module, "flash_attn_with_kvcache", None),
        )
    if implementation == "flash_attention_4":
        module = importlib.import_module("flash_attn.cute")
        return module.flash_attn_func, getattr(module, "flash_attn_varlen_func", None), None
    return None


def _import_hub_kernel(implementation: str):
    from kernels import get_kernel

    repo = _KERNEL_FALLBACKS.get(implementation, implementation)
    kernel = get_kernel(repo)
    return (
        getattr(kernel, "flash_attn_func", None),
        getattr(kernel, "flash_attn_varlen_func", None),
        getattr(kernel, "flash_attn_with_kvcache", None),
    )


def _load_kernels(implementation: str | None):
    global _LOADED_IMPLEMENTATION, _KERNEL_FUNCTIONS
    if implementation is not None:
        implementation = implementation.removeprefix("paged|")
    if implementation is None:
        if is_flash_attn_2_available():
            implementation = "flash_attention_2"
        else:
            for candidate in ("flash_attention_3", "flash_attention_4"):
                try:
                    functions = _import_kernel_module(candidate)
                except ImportError:
                    continue
                _LOADED_IMPLEMENTATION = candidate
                _KERNEL_FUNCTIONS = functions
                return functions
            raise ImportError(
                "No FlashAttention package is installed. Install `flash-attn` or select another attention backend."
            )
    if implementation == _LOADED_IMPLEMENTATION and _KERNEL_FUNCTIONS is not None:
        return _KERNEL_FUNCTIONS
    try:
        functions = _import_kernel_module(implementation)
    except ImportError:
        functions = _import_hub_kernel(implementation)
    if functions[0] is None and functions[1] is None:
        raise ImportError(f"No FlashAttention entry point found for `{implementation}`.")
    _LOADED_IMPLEMENTATION = implementation
    _KERNEL_FUNCTIONS = functions
    return functions


def _kernel_kwargs(
    function,
    *,
    query_length: int,
    key_length: int,
    is_causal: bool,
    dropout: float,
    scaling: float | None,
    sliding_window: int | None,
    softcap: float | None,
    s_aux: torch.Tensor | None,
    block_table: torch.Tensor | None = None,
    cache_seqlens: torch.Tensor | None = None,
    max_seqlen_q=None,
    max_seqlen_k=None,
    deterministic: bool | None = None,
):
    if function is None:
        raise ValueError("The selected FlashAttention implementation does not provide the required entry point.")
    parameters = inspect.signature(function).parameters
    kwargs = {"causal": is_causal, "softmax_scale": scaling}
    if "dropout_p" in parameters:
        kwargs["dropout_p"] = dropout
    if "window_size" in parameters and sliding_window is not None and key_length > sliding_window:
        kwargs["window_size"] = (sliding_window - 1, sliding_window - 1)
    if "deterministic" in parameters:
        if deterministic is None:
            deterministic = False
        kwargs["deterministic"] = deterministic
    if softcap is not None:
        if "softcap" not in parameters:
            raise ValueError(
                "This flash attention implementation does not support `softcap`. "
                "Use `eager` or `flex_attention` instead."
            )
        kwargs["softcap"] = softcap
    if s_aux is not None:
        if "s_aux" in parameters:
            kwargs["s_aux"] = s_aux
        elif "learnable_sink" in parameters:
            kwargs["learnable_sink"] = s_aux
    if block_table is not None:
        if "block_table" in parameters:
            kwargs["block_table"] = block_table
        elif "page_table" in parameters:
            kwargs["page_table"] = block_table
    if cache_seqlens is not None and "cache_seqlens" in parameters:
        kwargs["cache_seqlens"] = cache_seqlens
    if max_seqlen_q is not None and "max_seqlen_q" in parameters:
        if isinstance(max_seqlen_q, torch.Tensor):
            max_seqlen_q = max_seqlen_q.item()
        kwargs["max_seqlen_q"] = max_seqlen_q
    if max_seqlen_k is not None and "max_seqlen_k" in parameters:
        if isinstance(max_seqlen_k, torch.Tensor):
            max_seqlen_k = max_seqlen_k.item()
        kwargs["max_seqlen_k"] = max_seqlen_k
    return kwargs


def _index_first_axis(tensor: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    return tensor.reshape(-1, *tensor.shape[2:])[indices]


def _use_fixed_shape_unpadding(query_length: int, attention_mask: torch.Tensor) -> bool:
    # Above these sizes, copying full padded buffers can cost more than exact unpadding.
    return query_length <= 2048 and attention_mask.numel() <= 8192 and is_torchdynamo_compiling()


def _pad(
    hidden_states: torch.Tensor,
    indices: torch.Tensor,
    batch: int,
    seqlen: int,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    output = torch.zeros(
        (batch * seqlen, *hidden_states.shape[1:]),
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )
    output[indices] = hidden_states
    output = output.view(batch, seqlen, *hidden_states.shape[1:])
    if valid_mask is not None:
        output = output.masked_fill(~valid_mask[..., None, None], 0)
    return output


def _mask_indices(attention_mask: torch.Tensor, fixed_shape: bool):
    seqlens = attention_mask.sum(dim=-1, dtype=torch.int32)
    cu_seqlens = F.pad(torch.cumsum(seqlens, dim=0, dtype=torch.int32), (1, 0))
    if fixed_shape:
        # Give valid and masked tokens separate consecutive slots in input order.
        flat_mask = attention_mask.flatten()
        positions = torch.arange(flat_mask.numel(), device=flat_mask.device)
        valid_prefix = flat_mask.cumsum(dim=0, dtype=torch.int32)
        packed_positions = torch.where(flat_mask, valid_prefix - 1, cu_seqlens[-1:] + positions - valid_prefix)
        indices = torch.empty_like(positions).scatter_(0, packed_positions, positions)
        batch, max_seqlen = attention_mask.shape
        full_offsets = torch.arange(1, batch + 1, dtype=torch.int32, device=attention_mask.device) * max_seqlen
        padding_offsets = full_offsets - cu_seqlens[1:] + cu_seqlens[-1:]
        # FlashAttention offsets must cover the buffer. Give each row's padding its own sequence.
        cu_seqlens = torch.cat((cu_seqlens, padding_offsets))
    else:
        indices = torch.nonzero(attention_mask.flatten(), as_tuple=False).flatten()
        max_seqlen = seqlens.max().item()
    return indices, cu_seqlens, max_seqlen


def _unpad_query_key_value(query, key, value, attention_mask, query_length, is_causal):
    # Keep padding out of FlashAttention's backward, where even a zero
    # output gradient can propagate nonfinite values from masked inputs.
    needs_backward = torch.is_grad_enabled() and (query.requires_grad or key.requires_grad or value.requires_grad)
    fixed_shape = not needs_backward and _use_fixed_shape_unpadding(query_length, attention_mask)
    if fixed_shape:
        attention_mask = attention_mask.to(torch.bool)
    indices_k, cu_seqlens_k, max_seqlen_k = _mask_indices(attention_mask, fixed_shape)
    if key.shape[1] > attention_mask.shape[-1]:
        seq_len = attention_mask.shape[-1]
        key = key[:, :seq_len]
        value = value[:, :seq_len]
    batch, kv_length = key.shape[:2]
    key = _index_first_axis(key, indices_k)
    value = _index_first_axis(value, indices_k)
    query_mask = None
    if query_length == kv_length:
        query = _index_first_axis(query, indices_k)
        indices_q, cu_seqlens_q, max_seqlen_q = indices_k, cu_seqlens_k, max_seqlen_k
        query_mask = attention_mask
    elif query_length == 1 or not is_causal:
        query = query.reshape(batch * query_length, *query.shape[2:])
        indices_q = torch.arange(batch * query_length, device=query.device)
        cu_seqlens_q = torch.arange(
            0, (batch + 1) * query_length, query_length, dtype=torch.int32, device=query.device
        )
        max_seqlen_q = query_length
        if fixed_shape:
            cu_seqlens_q = torch.cat((cu_seqlens_q, cu_seqlens_q[-1:].expand(batch)))
    else:
        query_mask = attention_mask[:, -query_length:]
        indices_q, cu_seqlens_q, max_seqlen_q = _mask_indices(query_mask, fixed_shape)
        query = _index_first_axis(query, indices_q)
    if fixed_shape:
        # FA2's single-query GQA reshape assumes one query for every sequence.
        max_seqlen_q = max(max_seqlen_q, 2)
    return (
        query, key, value, indices_q, cu_seqlens_q, cu_seqlens_k,
        max_seqlen_q, max_seqlen_k, query_mask if fixed_shape else None,
    )


def _prepare_from_position_ids(query, key, value, position_ids):
    query = query.contiguous().view(-1, query.size(-2), query.size(-1))
    key = key.contiguous().view(-1, key.size(-2), key.size(-1))
    value = value.contiguous().view(-1, value.size(-2), value.size(-1))
    flat = position_ids.reshape(-1)
    starts = (flat == flat.min()).nonzero().view(-1)
    cu_seqlens = torch.cat(
        (
            starts.to(dtype=torch.int32, device=position_ids.device),
            torch.tensor([flat.numel()], dtype=torch.int32, device=position_ids.device),
        )
    )
    max_length = cu_seqlens.diff().max()
    return query, key, value, cu_seqlens, cu_seqlens, max_length, max_length


def _is_packed_sequence(position_ids, batch_size: int) -> bool:
    if position_ids is None or batch_size != 1 or position_ids.shape[-1] == 1:
        return False
    if position_ids.ndim != 2:
        return False
    return bool((position_ids[:, 1:] != position_ids[:, :-1] + 1).any())


def _flash_attn_forward(
    query_states,
    key_states,
    value_states,
    attention_mask,
    query_length,
    is_causal,
    dropout=0.0,
    position_ids=None,
    softmax_scale=None,
    sliding_window=None,
    softcap=None,
    deterministic=None,
    cu_seq_lens_q=None,
    cu_seq_lens_k=None,
    max_length_q=None,
    max_length_k=None,
    target_dtype=None,
    attn_implementation=None,
    block_table=None,
    k_cache=None,
    v_cache=None,
    s_aux=None,
    **kwargs,
):
    flash_fn, varlen_fn, kvcache_fn = _load_kernels(attn_implementation)
    batch_size = query_states.size(0)

    if target_dtype is not None and query_states.dtype == torch.float32:
        query_states = query_states.to(target_dtype)
        key_states = key_states.to(target_dtype)
        value_states = value_states.to(target_dtype)

    common = {
        "query_length": query_length,
        "key_length": key_states.size(1),
        "is_causal": is_causal,
        "dropout": dropout,
        "scaling": softmax_scale,
        "sliding_window": sliding_window,
        "softcap": softcap,
        "s_aux": s_aux,
        "deterministic": deterministic,
    }

    paged = all(x is not None for x in (block_table, cu_seq_lens_k, k_cache, v_cache)) and kvcache_fn is not None
    if paged:
        q, k, v = (tensor.reshape(-1, 1, *tensor.shape[-2:]) for tensor in (query_states, key_states, value_states))
        cache_seqlens = cu_seq_lens_k[1 : k.size(0) + 1] - cu_seq_lens_k[: k.size(0)] - 1
        kernel_kwargs = _kernel_kwargs(
            kvcache_fn,
            block_table=block_table,
            cache_seqlens=cache_seqlens,
            max_seqlen_q=max_length_q,
            max_seqlen_k=max_length_k,
            **common,
        )
        out = kvcache_fn(q, k_cache, v_cache, k, v, **kernel_kwargs)
        out = out[0] if isinstance(out, tuple) else out
        return out.view(batch_size, -1, *out.shape[-2:])

    if attention_mask is not None:
        q, k, v, indices_q, cu_q, cu_k, max_q, max_k, query_mask = _unpad_query_key_value(
            query_states, key_states, value_states, attention_mask, query_length, is_causal
        )
        if varlen_fn is None:
            raise ValueError("FlashAttention implementation does not provide a variable-length function.")
        kernel_kwargs = _kernel_kwargs(
            varlen_fn,
            max_seqlen_q=max_q,
            max_seqlen_k=max_k,
            **common,
        )
        out = varlen_fn(q, k, v, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, **kernel_kwargs)
        out = out[0] if isinstance(out, tuple) else out
        return _pad(out, indices_q, batch_size, query_length, query_mask)

    if all(value is not None for value in (cu_seq_lens_q, cu_seq_lens_k, max_length_q, max_length_k)):
        q, k, v = (tensor.reshape(-1, *tensor.shape[-2:]) for tensor in (query_states, key_states, value_states))
        kernel_kwargs = _kernel_kwargs(
            varlen_fn,
            max_seqlen_q=max_length_q,
            max_seqlen_k=max_length_k,
            **common,
        )
        out = varlen_fn(q, k, v, cu_seqlens_q=cu_seq_lens_q, cu_seqlens_k=cu_seq_lens_k, **kernel_kwargs)
        out = out[0] if isinstance(out, tuple) else out
        return out.view(batch_size, -1, *out.shape[-2:])

    if _is_packed_sequence(position_ids, batch_size):
        q, k, v, cu_q, cu_k, max_q, max_k = _prepare_from_position_ids(
            query_states, key_states, value_states, position_ids
        )
        kernel_kwargs = _kernel_kwargs(
            varlen_fn,
            max_seqlen_q=max_q,
            max_seqlen_k=max_k,
            **common,
        )
        out = varlen_fn(q, k, v, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, **kernel_kwargs)
        out = out[0] if isinstance(out, tuple) else out
        return out.view(batch_size, -1, *out.shape[-2:])

    kernel_kwargs = _kernel_kwargs(
        flash_fn,
        max_seqlen_q=None,
        max_seqlen_k=None,
        **common,
    )
    out = flash_fn(query_states, key_states, value_states, **kernel_kwargs)
    return out[0] if isinstance(out, tuple) else out


def _target_dtype(query: torch.Tensor, module: nn.Module) -> torch.dtype | None:
    if query.dtype != torch.float32:
        return None
    device_type = query.device.type
    if torch.is_autocast_enabled(device_type):
        return torch.get_autocast_dtype(device_type)
    if getattr(module.config, "_is_quantized", False):
        return getattr(module.config, "dtype", None)
    for layer in module.modules():
        if isinstance(layer, nn.Linear):
            return layer.weight.dtype
    return None


def flash_attn_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    sliding_window: int | None = None,
    softcap: float | None = None,
    is_causal: bool | None = None,
    s_aux: torch.Tensor | None = None,
    *,
    deterministic: bool | None = None,
    **kwargs,
):
    if kwargs.get("output_attentions", False):
        _warn_once(
            "Flash Attention does not support `output_attentions=True`. "
            "Use `eager` if attention weights are required."
        )

    sequence_length = query.shape[2]
    if any(dimension == 0 for dimension in query.shape):
        raise ValueError(
            "Tensor query has shape with a zero dimension. FlashAttention does not support dim=0 inputs; "
            "use SDPA instead."
        )

    query = query.transpose(1, 2)
    key = key.transpose(1, 2)
    value = value.transpose(1, 2)

    head_dim, value_head_dim = query.shape[-1], value.shape[-1]
    if value_head_dim != head_dim:
        value = F.pad(value, (0, head_dim - value_head_dim))

    target_dtype = _target_dtype(query, module)
    if is_causal is None:
        is_causal = getattr(module, "is_causal", True)

    if deterministic is None:
        deterministic = getattr(module, "_flash_attention_deterministic", None)

    attn_output = _flash_attn_forward(
        query,
        key,
        value,
        attention_mask,
        query_length=sequence_length,
        is_causal=is_causal,
        dropout=dropout,
        softmax_scale=scaling,
        sliding_window=sliding_window,
        softcap=softcap,
        deterministic=deterministic,
        target_dtype=target_dtype,
        attn_implementation=getattr(module.config, "_attn_implementation", None),
        s_aux=s_aux.to(query.dtype) if s_aux is not None else None,
        **kwargs,
    )

    if value_head_dim != head_dim:
        attn_output = attn_output[..., :value_head_dim]
    return attn_output, None


__all__ = ["flash_attn_forward"]
