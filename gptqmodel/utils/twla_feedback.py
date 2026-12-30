# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Native TWLA GPTQ column feedback for CPU and CUDA/ROCm.

The feedback loop is sequential across columns, so it cannot be expressed as
one batched Torch operation.  The native kernel keeps the same per-element
operation order as the Python loop (no FMA contraction) while moving the loop
out of Python and keeping each trailing column in a register.

Contract: ``work`` is ``[rows, cols]`` and ``recon`` is ``[rows, count]`` with
unit column stride; ``hinv`` is ``[cols, cols]`` in float32 on the same device.
The op returns no tensor and updates ``work`` in place: valid columns apply the
sequential feedback update, invalid or nonfinite diagonals are skipped, and
columns at and beyond ``end`` accumulate the same column-order updates as the
Torch fallback.  Columns inside ``[start, end)`` are consumed to compute the
sequential errors and are intermediate scratch whose final contents callers
must not rely on.  CPU handles any block width; CUDA/ROCm splits blocks wider
than 1024 columns into consecutive 1024-column chunks with identical
per-column arithmetic, so no global scratch is allocated for any width.
"""

from __future__ import annotations

from pathlib import Path

import torch

from .cpp import (
    TorchOpsJitExtension,
    default_jit_cflags,
    default_jit_cuda_cflags,
    default_torch_ops_build_root,
    jit_disable_fma_contraction_flag,
)
from .logger import setup_logger


log = setup_logger()


def _sources():
    root = Path(__file__).resolve().parents[2] / "gptqmodel_ext" / "twla_feedback"
    sources = [str(root / "twla_feedback.cpp")]
    if torch.cuda.is_available():
        sources.append(str(root / "twla_feedback.cu"))
    return sources


_EXTENSION = TorchOpsJitExtension(
    name="gptqmodel_twla_feedback",
    namespace="gptqmodel_twla_feedback",
    required_ops=("column_feedback",),
    sources=_sources,
    build_root_env="GPTQMODEL_TWLA_FEEDBACK_BUILD_ROOT",
    default_build_root=lambda: default_torch_ops_build_root("twla_feedback"),
    display_name="TWLA column feedback",
    # Keep the sequential column loop bit-identical to the eager Torch path.
    extra_cflags=lambda: default_jit_cflags()
    + ["-ffp-contract=off"],
    extra_cuda_cflags=lambda: default_jit_cuda_cflags(include_lineinfo=True)
    + [jit_disable_fma_contraction_flag()],
    verbose_env="GPTQMODEL_EXT_VERBOSE",
    # Include the CUDA/ROCm target set in the cache key whenever a CUDA
    # source is compiled; CPU-only hosts build the C++ operator alone.
    requires_cuda=bool(torch.cuda.is_available()),
    python_abi_dependent=False,
    stage_hip_sources=True,
)


def column_feedback_ops(device: torch.device):
    """Return the native op namespace for ``device``, or ``None``."""

    if device.type not in ("cpu", "cuda"):
        return None
    if not _EXTENSION.load():
        return None
    return _EXTENSION.namespace_object()


def available() -> bool:
    return _EXTENSION.load()


__all__ = ["available", "column_feedback_ops"]
