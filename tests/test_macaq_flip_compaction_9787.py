# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""#9787: two active-set compactions per MACaQ flip sweep.

``_flip_sweep`` used seven boolean-index compactions per active sweep. On CUDA
each boolean index performs an ``aten::nonzero`` and a device-to-host
synchronization, a fixed cost that dominated small and medium projections and
the converged tail. The active branch now packs the row and best column into
one index and compacts the selected level change once, deriving the update
direction from that change.

The count is supporting evidence; the dense sweep is the independent oracle
for the refined codes, so the compaction cannot change the greedy result.
"""

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization import macaq


def _operands(seed=0, out_features=48, in_features=128):
    device = torch.device("cpu")
    generator = torch.Generator(device=device).manual_seed(seed)
    weight = torch.randn(out_features, in_features, device=device, generator=generator) * 0.02
    activations = torch.randn(4 * in_features, in_features, device=device, generator=generator)
    hessian = activations.T @ activations
    hessian.diagonal().add_(hessian.diagonal().mean())
    signed_index, _, scale_element = macaq.mxfp4_rtn_signed_index(weight, 32)
    return signed_index, scale_element, weight, hessian


def _has_bool_mask(args):
    for arg in args[1:]:
        if isinstance(arg, torch.Tensor) and arg.dtype == torch.bool:
            return True
        if isinstance(arg, (list, tuple)) and any(
            isinstance(item, torch.Tensor) and item.dtype == torch.bool for item in arg
        ):
            return True
    return False


class _CompactionCounter(TorchDispatchMode):
    """Count data-dependent compactions: boolean-mask index and ``nonzero``."""

    def __init__(self):
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.nonzero.default:
            self.count += 1
        elif str(func).startswith("aten.index") and _has_bool_mask(args):
            self.count += 1
        return func(*args, **(kwargs or {}))


def test_active_sweep_uses_two_compactions():
    signed_index, scale_element, weight, hessian = _operands()
    fast = signed_index.clone()
    counter = _CompactionCounter()
    with counter:
        macaq.flip_refine_levels(fast, scale_element, weight, hessian, 1, fast=True, compile_flip=False)
    assert counter.count <= 2, counter.count


@pytest.mark.parametrize("seed", [0, 7, 123])
def test_active_refinement_matches_dense_bitwise(seed):
    signed_index, scale_element, weight, hessian = _operands(seed=seed)
    dense = signed_index.clone()
    fast = signed_index.clone()
    macaq.flip_refine_levels(dense, scale_element, weight, hessian, 64, fast=False, compile_flip=False)
    macaq.flip_refine_levels(fast, scale_element, weight, hessian, 64, fast=True, compile_flip=False)
    assert torch.equal(dense, fast)
    delta = fast.to(torch.int64) - signed_index.to(torch.int64)
    # The seed must exercise both directions: the sign of the selected level
    # change now selects the update direction.
    assert (delta > 0).any() and (delta < 0).any()
