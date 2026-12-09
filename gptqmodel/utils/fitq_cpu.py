# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""FITQ CPU encoder/decoder extension (``torch.ops.gptqmodel_fitq_cpu``).

A C++ port of the FITQ tail-biting beam search for hosts without a supported
GPU: rings run in parallel through ``at::parallel_for`` and the branch loop
uses AVX-512 or AVX2 when the CPU has them (scalar otherwise). The ``encode``
op takes the same arguments as ``torch.ops.gptqmodel_fitq.encode``. The
``dequant_rows`` op decodes a bounded tile-row range of a packed record to
fp32, matching the Torch reference bit for bit.
"""

import sys
from pathlib import Path

from .cpp import TorchOpsJitExtension, _jit_cxx_standard, default_torch_ops_build_root
from .logger import setup_logger


log = setup_logger()

ISA_NAMES = {0: "scalar", 1: "avx2", 2: "avx512"}


def _sources():
    root = Path(__file__).resolve().parents[2] / "gptqmodel_ext" / "fitq_cpu"
    return [str(root / name) for name in ("fitq_cpu_ops.cpp", "fitq_cpu_encode.cpp", "fitq_cpu_decode.cpp")]


_EXTENSION = TorchOpsJitExtension(
    name="gptqmodel_fitq_cpu",
    namespace="gptqmodel_fitq_cpu",
    required_ops=("encode", "isa", "dequant_rows"),
    sources=_sources,
    build_root_env="GPTQMODEL_EXT_BUILD",
    default_build_root=lambda: default_torch_ops_build_root("fitq_cpu"),
    display_name="FITQ CPU encoder/decoder",
    # -ffp-contract=off keeps the scalar and SIMD costs bit-identical.
    extra_cflags=lambda: [
        "-O3", f"-std={_jit_cxx_standard()}", "-ffp-contract=off",
        *(["-Xpreprocessor", "-fopenmp"] if sys.platform == "darwin" else ["-fopenmp"]),
    ],
    extra_ldflags=["-lomp"] if sys.platform == "darwin" else ["-fopenmp"],
    verbose_env="GPTQMODEL_EXT_VERBOSE",
    requires_cuda=False,
    python_abi_dependent=False,
)


def cpu_ops():
    """Return the FITQ CPU op namespace, or ``None`` when it cannot be built."""

    if not _EXTENSION.load():
        log.warn.once(f"FITQ CPU encoder/decoder unavailable, using Torch: {_EXTENSION.last_error_message()}")
        return None
    return _EXTENSION.namespace_object()


__all__ = ["ISA_NAMES", "cpu_ops"]
