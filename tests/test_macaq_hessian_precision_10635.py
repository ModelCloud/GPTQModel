# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""#10635: MACaQ's shared-input Hessian is FP32, not FP64.

MACaQ accumulates and adopts Hessians in ``_HESSIAN_DTYPE`` (FP32). Sibling
projections of one ``:in=<tag>`` group see the same activation rows, so their
FP32 sums are bitwise identical when captured on the same device in the same
batch order. Adoption must hand the follower an independent FP32 copy, and the
public docstring must state that precision instead of claiming float64
bitwise identity.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from gptqmodel.quantization import MacaqConfig, macaq
from gptqmodel.quantization.macaq import Macaq


IN_FEATURES = 16
OUT_FEATURES = 2
DEVICES = [torch.device("cpu")] + (
    [torch.device("cuda:0")] if torch.cuda.is_available() else []
)


def _linear(device: torch.device) -> nn.Linear:
    torch.manual_seed(0)
    return nn.Linear(IN_FEATURES, OUT_FEATURES, bias=False).to(device)


def _batches(device: torch.device):
    generator = torch.Generator().manual_seed(1)
    return [
        torch.randn(1, 5, IN_FEATURES, generator=generator).to(device)
        for _ in range(3)
    ]


def test_macaq_hessian_dtype_is_fp32_and_documented():
    assert macaq._HESSIAN_DTYPE == torch.float32

    doc = (Macaq.adopt_hessian_from.__doc__ or "").lower()
    assert "float32" in doc or "fp32" in doc
    assert "float64" not in doc and "fp64" not in doc


@pytest.mark.parametrize("materialize_before_adopt", [False, True])
@pytest.mark.parametrize("device", DEVICES, ids=str)
def test_macaq_adopt_hessian_is_independent_fp32_copy(device, materialize_before_adopt):
    batches = _batches(device)
    reference = Macaq(_linear(device), MacaqConfig())
    leader = Macaq(_linear(device), MacaqConfig())
    for batch in batches:
        reference.add_batch(batch)
        leader.add_batch(batch)

    expected = reference.materialize_hessian()
    assert expected.dtype == torch.float32

    if materialize_before_adopt:
        leader_hessian = leader.materialize_hessian()
        assert torch.equal(leader_hessian, expected)

    follower = Macaq(_linear(device), MacaqConfig())
    follower.adopt_hessian_from(leader)

    assert follower.H2 is not None
    assert follower.H2.dtype == torch.float32
    assert torch.equal(follower.H2, expected)
    assert torch.equal(leader.materialize_hessian(), expected)
    assert follower.H2.data_ptr() != leader.H2.data_ptr()
    assert follower.nsamples == leader.nsamples == sum(b.shape[1] for b in batches)
    assert follower.fwd_counter == leader.fwd_counter == len(batches)
    assert not follower._device_hessian_partials
    assert not follower._device_sample_counts

    follower.H2.fill_(0)
    assert torch.equal(leader.H2, expected)


@pytest.mark.parametrize("device", DEVICES, ids=str)
def test_macaq_sibling_sums_are_bitwise_identical_fp32(device):
    batches = _batches(device)
    left = Macaq(_linear(device), MacaqConfig())
    right = Macaq(_linear(device), MacaqConfig())
    for batch in batches:
        left.add_batch(batch)
        right.add_batch(batch)

    left_h = left.materialize_hessian()
    right_h = right.materialize_hessian()
    assert left_h.dtype == torch.float32
    assert right_h.dtype == torch.float32
    assert torch.equal(left_h, right_h)
    assert torch.equal(left_h.view(torch.uint8), right_h.view(torch.uint8))
