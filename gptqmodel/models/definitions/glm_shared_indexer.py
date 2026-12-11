# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""AWQ replay contract for GLM's DSA ``shared`` indexer layers.

GLM-MoE-DSA (GLM-5 / GLM-5.1) and GLM5-Next can declare
``indexer_types[layer] == "shared"``: that decoder block has no DSA indexer and
reuses the top-k positions produced by the previous full layer. The indices are
per-batch state -- every value addresses a position in that batch's own
sequence -- so AWQ must replay the consumer one calibration batch at a time
instead of packing rows from several documents into one synthetic sequence.

The mixin is shared by both definitions because the replay contract is
identical; each definition still owns its module tree and model hooks.
"""

from __future__ import annotations

from typing import Any

import pcre
import torch


_DECODER_LAYER_RE = pcre.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


def _decoder_layer_index(module_name: Any) -> int | None:
    """Return the decoder block index a module name belongs to, if any."""

    if not isinstance(module_name, str):
        return None
    match = _DECODER_LAYER_RE.search(module_name)
    return int(match.group(1)) if match else None


def _shared_indexer_layer_indices(config: Any) -> frozenset[int]:
    """Return the blocks whose DSA indexer is declared ``shared``."""

    indexer_types = getattr(config, "indexer_types", None)
    if not indexer_types:
        return frozenset()
    return frozenset(
        index for index, kind in enumerate(indexer_types) if kind == "shared"
    )


def _replay_batch_sequence(x: Any) -> tuple[int, int] | None:
    """Return ``(batch, sequence)`` of an AWQ replay activation."""

    if not torch.is_tensor(x):
        return None
    if x.dim() >= 3:
        return int(x.shape[0]), int(x.shape[1])
    if x.dim() == 2:
        return 1, int(x.shape[0])
    return None


def _align_shared_indexer_position_ids(x: Any, module_kwargs: dict) -> dict:
    """Expand batch-shared ``position_ids`` onto the replayed sample axis.

    The GLM text backbones build one position vector per batch and every
    sample in that batch shares it. When AWQ concatenates several calibration
    batches for a per-batch replay, the captured vectors concatenate to one
    entry per *batch* while the hidden states have one entry per *sample*.
    Repeat each batch's vector across its samples so rotary/attention sees the
    replayed batch dimension.
    """

    position_ids = module_kwargs.get("position_ids")
    if not torch.is_tensor(position_ids) or position_ids.dim() < 2 or x.dim() < 3:
        return module_kwargs
    batch = int(x.shape[0])
    position_batch = int(position_ids.shape[0])
    if position_batch <= 0 or batch <= position_batch or batch % position_batch != 0:
        return module_kwargs
    module_kwargs = dict(module_kwargs)
    module_kwargs["position_ids"] = position_ids.repeat_interleave(
        batch // position_batch, dim=0
    )
    return module_kwargs


def _shared_indexer_attention(module: Any):
    """Return the shared-indexer attention a replayed module runs, if any."""

    attention = (
        module
        if getattr(module, "skip_topk", False)
        else getattr(module, "self_attn", None)
    )
    if attention is not None and getattr(attention, "skip_topk", False):
        return attention
    return None


class GlmSharedIndexerAwqReplayMixin:
    """Keep GLM shared-indexer blocks on AWQ's per-batch replay path."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # The shared/full schedule lives in the checkpoint config, so resolve
        # the capture policy against this instance instead of the class tree.
        self.__dict__["awq_input_feature_aggregation"] = (
            self._awq_input_feature_aggregation_with_shared_indexer
        )

    def _glm_indexer_config(self):
        config = getattr(getattr(self, "model", None), "config", None)
        return getattr(config, "text_config", config)

    def _awq_input_feature_aggregation_with_shared_indexer(self, module_name: Any):
        """Keep shared-indexer attention on the per-batch replay path."""

        base = type(self).awq_input_feature_aggregation(module_name)
        if not self._awq_module_uses_shared_indexer(module_name):
            return base
        policy = dict(base) if isinstance(base, dict) else {}
        policy["mode"] = "batch"
        return policy

    def _awq_module_uses_shared_indexer(self, module_name: Any) -> bool:
        """Whether ``module_name`` belongs to a shared-indexer attention block."""

        if not isinstance(module_name, str):
            return False
        if ".self_attn" not in module_name and not module_name.endswith("self_attn"):
            return False
        layer_index = _decoder_layer_index(module_name)
        if layer_index is None:
            return False
        return layer_index in _shared_indexer_layer_indices(self._glm_indexer_config())

    def awq_module_replay_inputs(self, module, x, module_kwargs):
        """Reject a packed replay of a shared-indexer attention block.

        A ``"shared"`` DSA layer consumes the previous full layer's top-k
        positions. AWQ's packed token-row replay concatenates rows from several
        calibration documents into one synthetic sequence, so the producer's
        per-batch indices no longer address the replayed rows. The definition
        keeps these layers on the per-batch aggregation path; this guard turns
        any residual packed replay into a clear scale-group error instead of a
        cryptic failure (or a silently mis-masked attention) inside the block.
        """

        x, module_kwargs = super().awq_module_replay_inputs(module, x, module_kwargs)
        attention = _shared_indexer_attention(module)
        if attention is None:
            return x, module_kwargs

        module_kwargs = _align_shared_indexer_position_ids(x, module_kwargs)
        prev_topk_indices = module_kwargs.get("prev_topk_indices")
        layer_index = getattr(attention, "layer_idx", None)
        if not isinstance(prev_topk_indices, torch.Tensor):
            raise NotImplementedError(
                f"{type(attention).__name__} (layer {layer_index}) reuses a "
                "producer layer's DSA top-k indices, but the AWQ replay carries "
                "none. Shared-indexer layers must be replayed per calibration "
                "batch."
            )
        replay_shape = _replay_batch_sequence(x)
        if replay_shape is not None and tuple(prev_topk_indices.shape[:2]) != replay_shape:
            raise NotImplementedError(
                f"{type(attention).__name__} (layer {layer_index}) has top-k "
                f"indices shaped {tuple(prev_topk_indices.shape)} for a "
                f"{replay_shape[0]}x{replay_shape[1]} replay. Shared-indexer "
                "layers must be replayed per calibration batch."
            )
        return x, module_kwargs
