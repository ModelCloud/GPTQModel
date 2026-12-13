# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Decoder layer base with gradient checkpointing.

Checkpointing wraps ``forward`` rather than ``__call__`` so module hooks stay
outside the recomputation, and subclasses of a layer are wrapped only once.
"""

import logging
from functools import partial, wraps

import torch
from torch import nn


log = logging.getLogger(__name__)
_WARNED = set()


class GradientCheckpointingLayer(nn.Module):
    """Layer that checkpoints its forward when gradient checkpointing is on."""

    gradient_checkpointing = False
    # Read-only cache layers may set this to keep the cache under checkpointing.
    _can_checkpoint_with_cache = False

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        forward = cls.forward

        @wraps(forward)
        def forward_with_checkpointing(self, *args, **kwargs):
            is_outermost = type(self).forward is forward_with_checkpointing
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled() and is_outermost:
                changed = False
                message = f"Caching is incompatible with gradient checkpointing in {self.__class__.__name__}. Setting"
                if kwargs.get("use_cache"):
                    kwargs["use_cache"] = False
                    message += " `use_cache=False`,"
                    changed = True
                if not self._can_checkpoint_with_cache:
                    for name in ("cache", "layer_past"):
                        if kwargs.get(name) is not None:
                            kwargs[name] = None
                            message += f" `{name}=None`,"
                            changed = True
                if changed:
                    message = message.rstrip(",") + "."
                    if self.__class__ not in _WARNED:
                        _WARNED.add(self.__class__)
                        log.warning(message)
                return self._gradient_checkpointing_func(partial(forward, self, **kwargs), *args)
            return forward(self, *args, **kwargs)

        cls.forward = forward_with_checkpointing
