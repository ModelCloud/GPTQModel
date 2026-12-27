# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The CPTC CPU Viterbi encoder must build here and match the torch reference."""

import platform

import pytest
import torch

from gptqmodel.quantization.cptc import CPTCSpec, _viterbi_reference
from gptqmodel.utils import cptc_cpu


def test_cpu_encoder_does_not_request_openmp():
    """Guards a build bug that sent every macOS user to the torch fallback.

    Apple clang rejects ``-fopenmp`` outright and needs libomp for the spelling
    it does accept, so requesting it made the whole extension fail to build on
    macOS. The sources parallelise through ``at::parallel_for`` and use no
    OpenMP pragmas, so the flags must stay out.
    """

    cflags = cptc_cpu._EXTENSION.extra_cflags
    cflags = cflags() if callable(cflags) else (cflags or ())
    ldflags = cptc_cpu._EXTENSION.extra_ldflags
    ldflags = ldflags() if callable(ldflags) else (ldflags or ())

    assert not any("fopenmp" in flag for flag in cflags), cflags
    assert not any("omp" in flag for flag in ldflags), ldflags


def _check_matches_reference(bits, depth, count, seed):
    ops = cptc_cpu.cpu_ops()
    if ops is None:
        pytest.skip("CPTC CPU encoder cannot be built here (no C++ toolchain)")

    spec = CPTCSpec(bits=bits, trellis_depth=depth, table_q=6, block_size=128)
    generator = torch.Generator().manual_seed(seed)
    blocks = (torch.randn(count, spec.block_size, generator=generator) * 3).clamp(-2048, 2048)
    decoded = torch.randn(1 << depth, generator=generator) * 2

    expected = _viterbi_reference(blocks, decoded, spec)
    actual = ops.encode(blocks.contiguous(), decoded.contiguous(), bits)

    # The encoder feeds the packed checkpoint, so it has to agree exactly.
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("bits", (2, 3, 4))
@pytest.mark.parametrize("depth", (4, 5, 6, 7, 8))
@pytest.mark.parametrize("count", (1, 7, 256, 1024))
def test_cpu_encoder_matches_the_torch_reference(bits, depth, count):
    _check_matches_reference(bits, depth, count, count * 31 + bits)


@pytest.mark.parametrize(("bits", "depth"), ((2, 4), (3, 6), (4, 8)))
def test_cpu_encoder_matches_the_torch_reference_large(bits, depth):
    _check_matches_reference(bits, depth, 4096, 4096 * 31 + bits)


@pytest.mark.parametrize("seed", (0, 1, 2, 3))
@pytest.mark.parametrize(("bits", "depth"), ((2, 4), (3, 5), (4, 6), (4, 8)))
def test_cpu_encoder_matches_the_torch_reference_seeds(seed, bits, depth):
    _check_matches_reference(bits, depth, 512, seed * 7919 + bits * 31 + depth)


@pytest.mark.parametrize(("bits", "depth"), ((2, 4), (3, 4), (4, 6), (4, 8)))
def test_neon_path_matches_the_scalar_path(bits, depth):
    if platform.machine() not in ("arm64", "aarch64"):
        pytest.skip("NEON is an AArch64 path")

    ops = cptc_cpu.cpu_ops()
    if ops is None:
        pytest.skip("CPTC CPU encoder cannot be built here (no C++ toolchain)")

    generator = torch.Generator().manual_seed(1234 + bits * 31 + depth)
    blocks = (torch.randn(512, 128, generator=generator) * 3).clamp(-2048, 2048)
    decoded = torch.randn(1 << depth, generator=generator) * 2

    scalar = ops.encode(blocks, decoded, bits, 0)
    neon = ops.encode(blocks, decoded, bits, 3)
    assert torch.equal(neon, scalar)


def test_cpu_encoder_selects_neon_on_arm():
    if platform.machine() not in ("arm64", "aarch64"):
        pytest.skip("NEON is an AArch64 path")

    ops = cptc_cpu.cpu_ops()
    if ops is None:
        pytest.skip("CPTC CPU encoder cannot be built here (no C++ toolchain)")

    assert ops.isa() == 3
    assert cptc_cpu.ISA_NAMES[ops.isa()] == "neon"
