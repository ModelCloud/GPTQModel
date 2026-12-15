# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""Shared rotary-embedding resolution and device-local caching for replay processors."""

from __future__ import annotations

import copy
import inspect
import itertools
import threading
from typing import Dict, Optional

import torch
import torch.nn as nn

from ..utils.model import get_module_by_name_prefix, move_to


_ROTARY_UNRESOLVED = object()

#: Wrapper segments that own their own positional embeddings. A vision tower's
#: rotary embedding (for example `model.visual.rotary_pos_emb` on Qwen2-VL)
#: never builds the decoder's `position_embeddings`.
_NON_DECODER_TOWER_SEGMENTS = frozenset({
    "visual",
    "vision",
    "vision_tower",
    "vision_model",
    "image_encoder",
    "image_tower",
    "audio",
    "audio_tower",
    "audio_encoder",
    "multi_modal_projector",
    "projector",
})


def _is_rotary_embedding_module(module: nn.Module, leaf_name: str) -> bool:
    """Whether ``module`` builds ``(cos, sin)`` from a rotary frequency buffer."""

    leaf = leaf_name.lower()
    class_name = type(module).__name__.lower()
    named_rotary = leaf in ("rotary_emb", "rotary", "rotary_embedding")
    if not named_rotary and not ("rotary" in class_name and "embedding" in class_name):
        return False
    if "inv_freq" in getattr(module, "_buffers", {}):
        return True
    # Some rotaries keep no buffer (they recompute from `base`) but still take
    # `(hidden_states, position_ids[, layer_type])`.
    try:
        parameters = inspect.signature(module.forward).parameters
    except (TypeError, ValueError):
        return False
    positional = [
        name
        for name, parameter in parameters.items()
        if parameter.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    return len(positional) >= 2


class RotaryReplayMixin:
    """Shared rotary lookup and device-local replay caching for AWQ and Paro processors."""

    def _init_rotary_replay(self) -> None:
        self._rotary_lock = threading.Lock()
        self._rotary_cache: Dict[str, nn.Module] = {}
        self._rotary_source_id: Optional[int] = None

    def _get_root_rotary(self) -> Optional[nn.Module]:
        """Returns the decoder's rotary module used to refresh position embeddings.

        Multimodal wrappers nest the decoder one level deeper than a text model
        (``model.language_model.rotary_emb`` on Qwen2-VL, Qwen2.5-VL, Gemma 3
        and Mistral 3), and most of those definitions do not declare
        ``rotary_embedding``. Looking only at ``model.rotary_emb`` therefore
        found nothing, so replay dropped or omitted ``position_embeddings`` and
        the attention unpacked ``None``. Resolve the declaration first, then the
        known text-backbone layouts, then scan for a rotary embedding outside a
        vision/audio tower.
        """

        cached = getattr(self, "_root_rotary_resolved", _ROTARY_UNRESOLVED)
        if cached is not _ROTARY_UNRESOLVED:
            return cached
        rotary = self._resolve_root_rotary()
        self._root_rotary_resolved = rotary
        return rotary

    def _resolve_root_rotary(self) -> Optional[nn.Module]:
        model = getattr(self, "model", None)
        if model is None:
            return None

        declared = getattr(getattr(self, "gptq_model", None), "rotary_embedding", None)
        if declared:
            rotary, _ = get_module_by_name_prefix(model, [declared])
            if rotary is not None:
                return rotary

        root = getattr(model, "model", model)
        for candidate in ("rotary_emb", "rotary"):
            rotary = getattr(root, candidate, None)
            if isinstance(rotary, nn.Module):
                return rotary

        return self._scan_root_rotary()

    def _scan_root_rotary(self) -> Optional[nn.Module]:
        """Find the decoder rotary when a wrapper nests it below ``model``."""

        model = getattr(self, "model", None)
        named_modules = getattr(model, "named_modules", None)
        if not callable(named_modules):
            # Partial models in focused unit tests are not `nn.Module`s.
            return None
        best = None
        best_depth = None
        for name, module in named_modules():
            if not isinstance(module, nn.Module) or module is model:
                continue
            segments = name.split(".")
            if _NON_DECODER_TOWER_SEGMENTS & set(segments):
                continue
            # A rotary inside a numbered container belongs to one decoder layer
            # (Nanbeige/DeciLM). Those are old-style `(x, seq_len)` modules and
            # are handled by the module-local fallback in replay; they are not
            # the outer forward's rotary.
            if any(segment.isdigit() for segment in segments):
                continue
            if not _is_rotary_embedding_module(module, segments[-1]):
                continue
            # Shallowest wins: a model-level rotary is the one the outer forward
            # used, and per-layer rotaries live deeper inside the decoder.
            depth = len(segments)
            if best_depth is None or depth < best_depth:
                best = module
                best_depth = depth
        return best

    @staticmethod
    def _get_rotary_device(
        rotary: Optional[nn.Module], fallback: Optional[torch.device] = None
    ) -> Optional[torch.device]:
        """Resolves the effective device for a rotary module or falls back safely."""

        if rotary is None:
            return fallback

        rotary_device = getattr(getattr(rotary, "inv_freq", None), "device", None)
        if rotary_device is not None:
            return rotary_device

        # A stateless rotary (phi4mm's LongRoPE) derives its frequencies from
        # the input on every call, so it has no device of its own and runs
        # wherever the input lives. `get_device` would report CPU for it and
        # pull a CUDA replay's position embeddings onto the CPU.
        try:
            tensors = itertools.chain(rotary.parameters(), rotary.buffers())
            tensor = next(tensors, None)
        except Exception:
            return fallback
        return fallback if tensor is None else tensor.device

    def _get_rotary_for_device(self, target_device: Optional[torch.device]) -> Optional[nn.Module]:
        """Returns a rotary module copy materialized on the requested device."""

        rotary = self._get_root_rotary()
        if rotary is None or target_device is None:
            return rotary

        target_device = torch.device(target_device)
        # A stateless rotary already runs on whatever device its input uses.
        if self._get_rotary_device(rotary, target_device) == target_device:
            return rotary

        cache_key = str(target_device)
        with self._rotary_lock:
            rotary = self._get_root_rotary()
            if rotary is None:
                return None

            source_id = id(rotary)
            if self._rotary_source_id != source_id:
                self._rotary_cache.clear()
                self._rotary_source_id = source_id

            if self._get_rotary_device(rotary, target_device) == target_device:
                return rotary

            cached = self._rotary_cache.get(cache_key)
            if cached is None:
                try:
                    cached = copy.deepcopy(rotary)
                except Exception:
                    cached = rotary

                move_to(cached, device=target_device)
                if cached is not rotary:
                    self._rotary_cache[cache_key] = cached

            return cached
