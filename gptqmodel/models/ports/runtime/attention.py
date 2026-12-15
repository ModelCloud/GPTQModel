# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Attention backends selected by ``config._attn_implementation``.

Modeling code calls ``ALL_ATTENTION_FUNCTIONS.get_interface(...)`` with its own
eager implementation as the default. The SDPA and paged-eager backends live
here so a port never imports ``transformers.modeling_utils``; the optional
flash and flex kernels are loaded on demand.
"""

import logging
import os

import torch
from torch import nn

from gptqmodel_torch.attention import expand_grouped_kv as repeat_kv


logger = logging.getLogger(__name__)


def _torch_at_least(major, minor):
    """Whether the running torch is at least ``major.minor``, ignoring dev tags."""
    try:
        release = tuple(int(part) for part in torch.__version__.split("+", 1)[0].split(".")[:2])
    except ValueError:
        return False
    return release >= (major, minor)


_TORCH_GE_2_8 = _torch_at_least(2, 8)
_TORCH_GE_2_13 = _torch_at_least(2, 13)
_XPU_AVAILABLE = hasattr(torch, "xpu") and torch.xpu.is_available()
_NPU_AVAILABLE = hasattr(torch, "npu") and torch.npu.is_available()
_MPS_AVAILABLE = torch.backends.mps.is_available()

_warned_once: set[str] = set()


def _warn_once(message):
    if message in _warned_once:
        return
    _warned_once.add(message)
    logger.warning(message)


def pack_gqa(hidden_states, n_rep):
    """(batch, heads, 1, dim) -> (batch, kv_heads, n_rep, dim) for single-query decoding."""
    if hidden_states is None or hidden_states.shape[1] == 1:
        return hidden_states
    batch, heads, _, dim = hidden_states.shape
    return hidden_states.reshape(batch, heads // n_rep, n_rep, dim)


def use_gqa_in_sdpa(attention_mask, key, value):
    """Whether the SDPA kernel accepts grouped-query heads natively."""
    if os.environ.get("TRANSFORMERS_SDPA_FORCE_GQA", "0") == "1":
        return True
    if _XPU_AVAILABLE:
        return _TORCH_GE_2_8
    if _MPS_AVAILABLE:
        return _TORCH_GE_2_13
    return attention_mask is None and key.shape[-1] == value.shape[-1] <= 256


def create_position_bias_mask(position_bias, attention_mask, is_causal, query, key):
    """Combine a learned position bias with the causal/attention mask for SDPA."""
    min_dtype = max(torch.finfo(key.dtype).min, torch.finfo(position_bias.dtype).min)
    if attention_mask is None:
        if is_causal:
            q_length, kv_length = query.shape[2], key.shape[2]
            causal_mask = (
                torch.arange(q_length, device=key.device)[:, None]
                >= torch.arange(kv_length, device=key.device)[None, :]
            ).view(1, 1, q_length, kv_length)
            return torch.where(causal_mask, position_bias, min_dtype).contiguous()
        return position_bias
    if attention_mask.dtype == torch.bool:
        return torch.where(attention_mask, position_bias, min_dtype).contiguous()
    return (position_bias + attention_mask).contiguous()


def sdpa_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    is_causal: bool | None = None,
    position_bias: torch.Tensor | None = None,
    **kwargs,
):
    """Scaled-dot-product attention with grouped-query and position-bias support."""
    if kwargs.get("softcap") is not None:
        raise ValueError("`sdpa` attention does not support `softcap`; use eager or flex_attention")
    if kwargs.get("output_attentions", False):
        _warn_once("`sdpa` attention does not support `output_attentions=True`; use eager")

    sdpa_kwargs = {}
    q_length = query.shape[2]
    if hasattr(module, "num_key_value_groups") and module.num_key_value_groups > 1:
        if use_gqa_in_sdpa(attention_mask, key, value):
            sdpa_kwargs["enable_gqa"] = True
        elif q_length == 1 and not torch.compiler.is_compiling():
            query = pack_gqa(query, module.num_key_value_groups)
            attention_mask = pack_gqa(attention_mask, module.num_key_value_groups)
            position_bias = pack_gqa(position_bias, module.num_key_value_groups)
        else:
            key = repeat_kv(key, module.num_key_value_groups)
            value = repeat_kv(value, module.num_key_value_groups)

    kv_length = key.shape[2]
    is_causal = is_causal if is_causal is not None else getattr(module, "is_causal", True)
    is_causal = q_length > 1 and attention_mask is None and is_causal
    if torch.jit.is_tracing() and isinstance(is_causal, torch.Tensor):
        is_causal = is_causal.item()

    if _NPU_AVAILABLE and attention_mask is not None and attention_mask.dtype != torch.bool:
        attention_mask = torch.logical_not(attention_mask.bool()).to(query.device)

    if is_causal and attention_mask is None and q_length > 1 and kv_length > q_length:
        key = key[:, :, :q_length, :]
        value = value[:, :, :q_length, :]
        if position_bias is not None:
            position_bias = position_bias[:, :, :, :q_length]

    if position_bias is not None:
        attention_mask = create_position_bias_mask(position_bias, attention_mask, is_causal, query, key)
        is_causal = False

    attn_output = torch.nn.functional.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=attention_mask,
        dropout_p=dropout,
        scale=scaling,
        is_causal=is_causal,
        **sdpa_kwargs,
    )
    attn_output = attn_output.reshape(attn_output.shape[0], -1, q_length, value.shape[-1])
    return attn_output.transpose(1, 2).contiguous(), None


def eager_paged_attention_forward(module, query, key, value, attention_mask, scaling, **kwargs):
    """Eager attention over a paged cache, including learned attention sinks."""
    if hasattr(module, "num_key_value_groups"):
        key = repeat_kv(key, module.num_key_value_groups)
        value = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

    if hasattr(module, "sinks"):
        sinks = module.sinks.reshape(1, -1, 1, 1).expand(query.shape[0], -1, query.shape[-2], -1)
        attn_weights = torch.cat([attn_weights, sinks], dim=-1)
        attn_weights = attn_weights - attn_weights.max(dim=-1, keepdim=True).values
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
        attn_weights = attn_weights[..., :-1]
    else:
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)

    attn_output = torch.matmul(attn_weights, value)
    return attn_output.transpose(1, 2).contiguous(), attn_weights


def flash_attention_forward(*args, **kwargs):
    """Flash-attention backends; the kernel module is imported on first use."""
    from transformers.integrations.flash_attention import flash_attention_forward as forward

    return forward(*args, **kwargs)


def flex_attention_forward(*args, **kwargs):
    """Flex-attention backend; imported on first use because it compiles a kernel."""
    from transformers.integrations.flex_attention import flex_attention_forward as forward

    return forward(*args, **kwargs)


def slice_logits_to_keep(hidden_states: torch.Tensor, logits_to_keep: int | torch.Tensor) -> torch.Tensor:
    """Slice hidden states to the positions whose logits are needed."""
    if isinstance(logits_to_keep, torch.Tensor) and logits_to_keep.ndim == 2:
        if logits_to_keep.dtype == torch.bool:
            return hidden_states[logits_to_keep]
        return torch.take_along_dim(hidden_states, logits_to_keep[..., None], dim=1)
    if isinstance(logits_to_keep, int):
        logits_to_keep = slice(-logits_to_keep, None)
    return hidden_states[:, logits_to_keep, :]


def attention_backend_name(implementation: str | None) -> str | None:
    """Return the backend name without its paged-cache prefix."""
    return implementation.removeprefix("paged|") if implementation is not None else None


class AttentionInterface(dict):
    """Registry of attention backends keyed by ``config._attn_implementation``."""

    _global_mapping = {
        "flash_attention_4": flash_attention_forward,
        "flash_attention_3": flash_attention_forward,
        "flash_attention_2": flash_attention_forward,
        "flex_attention": flex_attention_forward,
        "sdpa": sdpa_attention_forward,
        "paged|eager": eager_paged_attention_forward,
    }

    def __init__(self):
        super().__init__(self._global_mapping)

    def get_interface(self, attn_implementation: str | None, default):
        """Resolve a backend from the package-owned attention registry."""
        if attn_implementation != "paged|eager":
            attn_implementation = attention_backend_name(attn_implementation)
        return self.get(attn_implementation, default)


ALL_ATTENTION_FUNCTIONS = AttentionInterface()
