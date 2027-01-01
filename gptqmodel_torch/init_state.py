# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Initialization guards shared by checkpoint readers and native model ports."""

from torch import Tensor, nn


INIT_MARKER = "_gptq_initialized"


def is_initialized(target: Tensor | nn.Module) -> bool:
    """A checkpoint or initializer has already populated this target."""
    return bool(getattr(target, INIT_MARKER, False))


def mark_initialized(target: Tensor | nn.Module) -> None:
    """Protect a loaded tensor or a completed module against post-init writes."""
    setattr(target, INIT_MARKER, True)
