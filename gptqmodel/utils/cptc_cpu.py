# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""CPTC CPU encoder extension (``torch.ops.gptqmodel_cptc_cpu``).

A C++ port of the CPTC two-pass tail-biting Viterbi search for hosts without a
supported GPU. Blocks run in parallel through ``at::parallel_for``. The
``encode`` op takes the same arguments as ``torch.ops.gptqmodel_cptc.encode``.
"""

from pathlib import Path

from .cpp import TorchOpsJitExtension, _jit_cxx_standard, default_torch_ops_build_root
from .logger import setup_logger


log = setup_logger()

ISA_NAMES = {0: "scalar", 1: "avx2", 2: "avx512", 3: "neon"}


def _sources():
    root = Path(__file__).resolve().parents[2] / "gptqmodel_ext" / "cptc_cpu"
    return [str(root / name) for name in ("cptc_cpu_ops.cpp", "cptc_cpu_encode.cpp")]


_EXTENSION = TorchOpsJitExtension(
    name="gptqmodel_cptc_cpu",
    namespace="gptqmodel_cptc_cpu",
    required_ops=("encode", "isa"),
    sources=_sources,
    build_root_env="GPTQMODEL_EXT_BUILD",
    default_build_root=lambda: default_torch_ops_build_root("cptc_cpu"),
    display_name="CPTC CPU encoder",
    # -ffp-contract=off keeps the costs identical to the FP32 Torch reference.
    # No OpenMP: rows are parallelised through ``at::parallel_for``, which uses
    # torch's own thread pool. Asking for ``-fopenmp`` anyway made the build
    # fail outright on Apple clang (no ``-fopenmp``) and require libomp
    # elsewhere, which sent every macOS user to the slow Torch fallback.
    extra_cflags=lambda: ["-O3", f"-std={_jit_cxx_standard()}", "-ffp-contract=off"],
    extra_ldflags=[],
    verbose_env="GPTQMODEL_EXT_VERBOSE",
    requires_cuda=False,
    python_abi_dependent=False,
)


def cpu_ops():
    """Return the CPTC CPU op namespace, or ``None`` when it cannot be built."""

    if not _EXTENSION.load():
        log.warn.once(f"CPTC CPU encoder unavailable, using Torch: {_EXTENSION.last_error_message()}")
        return None
    return _EXTENSION.namespace_object()


__all__ = ["ISA_NAMES", "cpu_ops"]
