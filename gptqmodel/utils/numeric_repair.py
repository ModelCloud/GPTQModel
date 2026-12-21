# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native cast/repair epilogue for dense linear outputs.

The Triton fallback remains authoritative when the extension is unavailable or
when a caller needs a dtype combination the native op does not cover.  See
``docs/triton-dispatch.md#bf16-cancellation-overflow-repair``.
"""

from pathlib import Path

import torch

from .cpp import (
    TorchOpsJitExtension,
    default_jit_cuda_cflags,
    default_torch_ops_build_root,
)
from .logger import setup_logger


log = setup_logger()


def _sources() -> list[str]:
    root = Path(__file__).resolve().parents[2] / "gptqmodel_ext" / "numeric_repair"
    return [
        str(root / "numeric_repair.cpp"),
        str(root / "numeric_repair.cu"),
    ]


_EXTENSION = TorchOpsJitExtension(
    name="gptqmodel_numeric_repair",
    namespace="gptqmodel_numeric_repair",
    required_ops=("cast_repair_linear_output",),
    sources=_sources,
    build_root_env="GPTQMODEL_NUMERIC_REPAIR_BUILD_ROOT",
    default_build_root=lambda: default_torch_ops_build_root("numeric_repair"),
    display_name="numeric repair (CUDA / ROCm)",
    extra_cuda_cflags=default_jit_cuda_cflags(),
    verbose_env="GPTQMODEL_EXT_VERBOSE",
    requires_cuda=True,
    python_abi_dependent=False,
)


_NATIVE_OP = None
_NATIVE_CHECKED = False


def load_native_op():
    """Return the compiled native op, or ``None`` when unavailable."""

    global _NATIVE_OP, _NATIVE_CHECKED
    if _NATIVE_CHECKED:
        return _NATIVE_OP
    _NATIVE_CHECKED = True
    try:
        if not _EXTENSION.load():
            log.warning(
                "numeric repair extension unavailable, using the Triton epilogue: %s",
                _EXTENSION.last_error_message() or "extension build failed",
            )
            return None
        _NATIVE_OP = torch.ops.gptqmodel_numeric_repair.cast_repair_linear_output
    except Exception as exc:  # pragma: no cover - build/environment dependent
        log.warning(
            "numeric repair extension failed to load, using the Triton epilogue: %s",
            exc,
        )
        _NATIVE_OP = None
    return _NATIVE_OP
