# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""AWQ replay helpers for the KV-shared Gemma decoders.

Gemma 3n / Gemma 4 / Gemma 4-Unified split each decoder into a producing prefix
and a KV-sharing tail. The last non-sharing layer of every attention type
projects K/V and stores them in the forward's ``KVSharingDict``; the tail layers
own no K/V projections and read that dict as ``shared_kv_states[self.layer_type]``.

AWQ captures the *first* decoder layer's kwargs, so the captured
``shared_kv_states`` is the live dict from that calibration forward (empty when
the hook fires before any layer ran) rather than a token-aligned producer state.
Replaying a consumer attention with it raises ``KeyError`` (empty dict) or
broadcasts another sample's K/V (stale row set). The helpers here rebuild the
producer's K/V for the exact packed replay rows, and keep the consumer's
norm-fed projection as the AWQ scoring boundary: a consumer owns only ``q_proj``
and ``o_proj``, and only ``q_proj`` reads the input norm. Because the layer owns
no ``v_proj``, the tree tracker otherwise anchors ``o_proj`` on that same norm
and merges it into ``q_proj``'s group, which folds a scale into a path the norm
does not feed (non-neutral).
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Dict, List, Optional

import torch
from torch import nn
from transformers.cache_utils import KVSharingDict

from ...utils.logger import setup_logger
from ...utils.model import get_module_by_name_prefix


log = setup_logger()


def _is_kv_shared_attention(module: Any) -> bool:
    """Whether ``module`` is a decoder attention that reads shared K/V."""

    if not getattr(module, "is_kv_shared_layer", False):
        return False
    try:
        parameters = inspect.signature(module.forward).parameters
    except (TypeError, ValueError):
        return False
    return "shared_kv_states" in parameters


def _producer_layer_index(
    config: Any,
    layer_type: str,
    layer_idx: int,
) -> Optional[int]:
    """Last layer before ``layer_idx`` that stores K/V for ``layer_type``."""

    modes = getattr(config, "kv_sharing_modes", None)
    layer_types = getattr(config, "layer_types", None)
    if not isinstance(modes, (list, tuple)) or not isinstance(layer_types, (list, tuple)):
        return None
    producer = None
    for index in range(min(layer_idx, len(modes), len(layer_types))):
        if modes[index] == "store" and layer_types[index] == layer_type:
            producer = index
    return producer


def _packed_position_ids(
    module_kwargs: Dict[str, Any],
    *,
    seq_len: int,
    batch: int,
    device: torch.device,
) -> torch.Tensor:
    """Positions that describe the packed replay rows.

    ``_prepare_module_forward`` prefers a captured ``position_ids`` whose length
    matches the replay and otherwise falls back to the retained rows' real
    positions. Mirror that selection so the rebuilt rotary is the same one the
    replay will use for the queries.
    """

    for key in ("position_ids", "_awq_rotary_position_ids"):
        value = module_kwargs.get(key)
        if torch.is_tensor(value) and value.numel() and int(value.shape[-1]) == seq_len:
            return value.to(device=device, dtype=torch.long)
    positions = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
    return positions.expand(batch, -1)


def _apply_rotary_pos_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply the Gemma ports' rotary embedding to ``[..., seq, heads, dim]``."""

    cos = cos.unsqueeze(2)
    sin = sin.unsqueeze(2)
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    rotated = torch.cat((-x2, x1), dim=-1)
    return (x * cos) + (rotated * sin)


def _module_tensors(module: nn.Module) -> List[torch.Tensor]:
    """Every parameter/buffer a projection or norm owns (may be empty)."""

    return [*module.parameters(), *module.buffers()]


def _module_device(module: nn.Module, fallback: torch.device) -> torch.device:
    tensors = _module_tensors(module)
    return tensors[0].device if tensors else fallback


def _module_dtype(module: nn.Module, fallback: torch.dtype) -> torch.dtype:
    weight = getattr(module, "weight", None)
    if isinstance(weight, torch.Tensor):
        return weight.dtype
    compute_dtype = getattr(module, "compute_dtype", None)
    if isinstance(compute_dtype, torch.dtype):
        return compute_dtype
    for tensor in module.buffers():
        if tensor.is_floating_point():
            return tensor.dtype
    return fallback


def rebuild_kv_shared_replay_states(
    model_def: Any,
    module: nn.Module,
    x: torch.Tensor,
    module_kwargs: Dict[str, Any],
    *,
    resolve_language_model: Callable[[Any], nn.Module],
) -> Optional[KVSharingDict]:
    """Rebuild the producer's K/V for a KV-shared consumer attention replay.

    The producer layer's activation is not part of the first-layer capture, so
    the only row-aligned source is the replayed block's own input. Project it
    through the producer layer's K/V path, exactly as that layer would store it,
    and rotate it with the replay's own positions. This keeps the consumer's
    queries and the K/V they attend to describing the same packed tokens, and
    never substitutes the captured empty/stale dict.

    Returns ``None`` when ``module`` is not a KV-shared consumer (nothing to do).
    Raises ``NotImplementedError`` when a producer state cannot be rebuilt so
    the AWQ processor can fall back instead of replaying with unusable state.
    """

    if not _is_kv_shared_attention(module):
        return None
    if not torch.is_tensor(x) or x.dim() < 2:
        return None

    config = getattr(module, "config", None)
    layer_idx = getattr(module, "layer_idx", None)
    layer_type = getattr(module, "layer_type", None)
    if config is None or not isinstance(layer_idx, int) or not isinstance(layer_type, str):
        return None

    producer_index = _producer_layer_index(config, layer_type, layer_idx)
    if producer_index is None:
        raise NotImplementedError(
            f"AWQ: KV-shared {type(module).__name__} at layer {layer_idx} has no "
            f"producer for `{layer_type}`; the replay cannot rebuild `shared_kv_states`."
        )

    language_model = resolve_language_model(model_def)
    layers = getattr(language_model, "layers", None)
    if layers is None or producer_index >= len(layers):
        raise NotImplementedError(
            f"AWQ: cannot resolve the `{layer_type}` KV producer layer {producer_index} "
            f"for {type(module).__name__}."
        )
    producer = getattr(layers[producer_index], "self_attn", None)
    if producer is None:
        raise NotImplementedError(
            f"AWQ: producer layer {producer_index} has no attention module; cannot "
            f"rebuild `shared_kv_states` for {type(module).__name__}."
        )

    k_proj = getattr(producer, "k_proj", None)
    k_norm = getattr(producer, "k_norm", None)
    v_norm = getattr(producer, "v_norm", None)
    for name, child in (("k_proj", k_proj), ("k_norm", k_norm), ("v_norm", v_norm)):
        if child is None:
            raise NotImplementedError(
                f"AWQ: producer layer {producer_index} has no `{name}`; cannot rebuild "
                f"`shared_kv_states` for {type(module).__name__}."
            )
        # `v_norm` is a weightless RMSNorm in these ports; only a module that
        # actually owns tensors can be left on the meta device.
        if any(tensor.device.type == "meta" for tensor in _module_tensors(child)):
            raise NotImplementedError(
                f"AWQ: producer layer {producer_index} `{name}` is not materialized; "
                f"cannot rebuild `shared_kv_states` for {type(module).__name__}."
            )
    v_proj = getattr(producer, "v_proj", None)
    if v_proj is not None and any(
        tensor.device.type == "meta" for tensor in _module_tensors(v_proj)
    ):
        raise NotImplementedError(
            f"AWQ: producer layer {producer_index} `v_proj` is not materialized; "
            f"cannot rebuild `shared_kv_states` for {type(module).__name__}."
        )

    rotary_path = getattr(model_def, "rotary_embedding", None)
    if not rotary_path:
        raise NotImplementedError(
            f"AWQ: {type(model_def).__name__} declares no rotary embedding; cannot "
            f"rebuild the producer K/V for {type(module).__name__}."
        )
    rotary, _ = get_module_by_name_prefix(model_def.model, [rotary_path])
    if rotary is None:
        raise NotImplementedError(
            f"AWQ: rotary embedding `{rotary_path}` is not available; cannot rebuild "
            f"the producer K/V for {type(module).__name__}."
        )

    try:
        device = next(module.parameters()).device
    except StopIteration:
        device = x.device
    # The producer layer may live on a different device (offload/balanced
    # placement) and may be packed at a different dtype than the captured
    # activation. Project on the producer's own device/dtype, then hand the
    # consumer tensors on its replay device in the activation's dtype.
    producer_device = _module_device(k_proj, x.device)
    producer_dtype = _module_dtype(k_proj, x.dtype)
    seq_len = int(x.shape[-2]) if x.dim() >= 3 else int(x.shape[0])
    batch = int(x.shape[0]) if x.dim() >= 3 else 1
    positions = _packed_position_ids(
        module_kwargs, seq_len=seq_len, batch=batch, device=producer_device
    )
    x_for_kv = x.to(device=producer_device)
    if producer_dtype.is_floating_point and x_for_kv.dtype != producer_dtype:
        x_for_kv = x_for_kv.to(producer_dtype)
    cos, sin = rotary(x_for_kv, positions, layer_type)

    head_dim = getattr(producer, "head_dim", None) or getattr(module, "head_dim", None)
    if not isinstance(head_dim, int) or head_dim <= 0:
        raise NotImplementedError(
            f"AWQ: cannot resolve the KV head dimension for {type(module).__name__}."
        )
    hidden_shape = (*x_for_kv.shape[:-1], -1, head_dim)
    key_states = k_proj(x_for_kv).view(hidden_shape)
    value_states = v_proj(x_for_kv).view(hidden_shape) if v_proj is not None else key_states
    key_states = k_norm(key_states)
    key_states = _apply_rotary_pos_emb(key_states, cos, sin).transpose(1, 2)
    value_states = v_norm(value_states).transpose(1, 2)

    return KVSharingDict(
        {
            layer_type: (
                key_states.to(device=device, dtype=x.dtype),
                value_states.to(device=device, dtype=x.dtype),
            )
        }
    )


def retarget_kv_shared_attention_groups(nodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Score a KV-shared consumer's norm-fed projection on its own.

    A KV-shared consumer owns ``q_proj`` and ``o_proj``; only ``q_proj`` reads
    the input norm. With no ``v_proj`` to anchor ``o_proj``, the tree tracker
    falls back to the input norm and merges both into one group whose replay
    boundary is the attention block. That boundary needs the producer's K/V
    (cross-layer state) and folding the norm into ``o_proj`` changes the layer
    output. Re-anchor the group on ``q_proj`` alone: the projection's own
    reconstruction is the exact fold objective (the Hymba single-member
    precedent, #5098), and ``o_proj`` stays quantized plainly because it has no
    foldable source of its own.
    """

    retargeted: List[Dict[str, Any]] = []
    for node in nodes:
        inspect_module = node.get("module2inspect")
        if inspect_module is None or not _is_kv_shared_attention(inspect_module):
            retargeted.append(node)
            continue

        members = list(node.get("layers") or [])
        q_proj = getattr(inspect_module, "q_proj", None)
        kept = [member for member in members if member is q_proj]
        if len(kept) != 1:
            log.debug(
                "AWQ: KV-shared %s has no single norm-fed q_proj member; leaving "
                "its %d member(s) on plain quantization.",
                type(inspect_module).__name__,
                len(members),
            )
            continue
        if len(members) > 1:
            log.debug(
                "AWQ: scoring KV-shared %s on `q_proj`; %d member(s) that do not read "
                "the input norm are left on plain quantization.",
                type(inspect_module).__name__,
                len(members) - 1,
            )
        retargeted_node = dict(node)
        retargeted_node["layers"] = kept
        retargeted_node["module2inspect"] = kept[0]
        retargeted.append(retargeted_node)
    return retargeted
