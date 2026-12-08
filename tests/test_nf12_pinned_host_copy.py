# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NF12 host copies stay bit-exact when staged through pinned memory.

GB10 can stall in an unchunked pageable CUDA device-to-host copy, so
``_encode_weight`` stages device-resident weights through the bounded pinned
buffer already used by ``move_module_to_cpu_pinned``. The encoded output must
stay bit-identical to the previous direct ``weight.to("cpu")`` path, and the
helper must remain a plain copy for host tensors.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel.quantization import nf12
from gptqmodel.quantization.nf12 import _encode_weight


def _direct_matrix(weight: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """The pre-fix host copy: a direct pageable ``.to("cpu")``."""

    return weight.detach().to(device="cpu", dtype=dtype).contiguous()


def _reference(weight: torch.Tensor, *, exp_base: int | None = None):
    matrix = _direct_matrix(weight, torch.bfloat16)
    return nf12.nf12_codec.encode_weight(matrix, dtype=torch.bfloat16, exp_base=exp_base)


def _assert_bitwise_equal(left, right) -> None:
    left_packed, left_escapes, left_base = left
    right_packed, right_escapes, right_base = right
    assert left_base == right_base
    assert torch.equal(left_packed, right_packed)
    assert torch.equal(left_escapes, right_escapes)


def test_host_weight_encoding_is_unchanged():
    generator = torch.Generator().manual_seed(0)
    weight = torch.randn(16, 64, generator=generator, dtype=torch.float32)

    got = _encode_weight(weight, dtype=torch.bfloat16)

    _assert_bitwise_equal(got, _reference(weight))


def test_pinned_staged_cpu_copy_is_a_plain_copy():
    from gptqmodel.utils.model import to_cpu_pinned_staged

    generator = torch.Generator().manual_seed(1)
    weight = torch.randn(16, 64, generator=generator, dtype=torch.float32)

    staged = to_cpu_pinned_staged(weight, dtype=torch.bfloat16, chunk_bytes=4096)
    direct = weight.to(device="cpu", dtype=torch.bfloat16)

    assert staged.dtype == direct.dtype
    assert staged.shape == direct.shape
    assert torch.equal(staged, direct)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for the staged host copy")
def test_cuda_weight_encoding_matches_direct_copy(monkeypatch):
    from gptqmodel.utils import host as host_utils

    monkeypatch.setattr(host_utils, "requires_pinned_d2h", lambda device: device.type == "cuda")
    calls = []
    original = host_utils.to_cpu_pinned_staged

    def spy(tensor, **kwargs):
        calls.append(tuple(tensor.shape))
        return original(tensor, **kwargs)

    monkeypatch.setattr(host_utils, "to_cpu_pinned_staged", spy)
    generator = torch.Generator(device="cuda").manual_seed(2)

    # ``exp_base=0`` keeps the Torch codec: the native encoder is not the
    # host-copy path under test. Every CUDA source is staged now, so both the
    # small and the large shape exercise the staging branch.
    for shape in ((16, 64), (2048, 4096)):
        weight = torch.randn(*shape, generator=generator, device="cuda", dtype=torch.bfloat16)
        got = _encode_weight(weight, dtype=torch.bfloat16, exp_base=0)
        _assert_bitwise_equal(got, _reference(weight, exp_base=0))

    assert (2048, 4096) in calls


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for the pinned staging branch")
def test_pinned_staged_cuda_copy_matches_cpu():
    from gptqmodel.utils.model import to_cpu_pinned_staged

    generator = torch.Generator(device="cuda").manual_seed(3)
    weight = torch.randn(2048, 4096, generator=generator, device="cuda", dtype=torch.bfloat16)  # 16 MiB

    staged = to_cpu_pinned_staged(weight, chunk_bytes=1024 * 1024)
    direct = weight.cpu()

    assert staged.dtype == direct.dtype
    assert staged.shape == direct.shape
    assert torch.equal(staged, direct)

    # Force the chunked branch on a small tensor and cross dtypes.
    small = weight[:16, :64]
    staged_small = to_cpu_pinned_staged(
        small, dtype=torch.float32, pin_min_bytes=0, chunk_bytes=4096
    )
    assert torch.equal(staged_small, small.to(device="cpu", dtype=torch.float32))
