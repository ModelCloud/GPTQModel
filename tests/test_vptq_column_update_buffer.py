# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""VPTQ's per-column Hessian update must reuse one product buffer.

The sequential pass used to allocate a fresh ``rows x width`` temporary for
every column (and another at each block boundary).  These tests pin the
update to the previous K=1 matmul arithmetic while requiring the column loop
to allocate its product buffer only once.
"""

from __future__ import annotations

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization.config import VPTQConfig
from gptqmodel.quantization.vptq import VPTQ


ROWS = 12
COLUMNS = 16
BLOCK_SIZE = 8


def _devices():
    yield pytest.param("cpu", id="cpu")
    if torch.cuda.is_available():
        yield pytest.param("cuda", id="cuda")


def _iter_tensors(value):
    if torch.is_tensor(value):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_tensors(item)


class _AllocationCounter(TorchDispatchMode):
    """Record freshly allocated tensors produced by ``empty``/``empty_like``."""

    def __init__(self, *, numels=None, dtype=torch.float32):
        super().__init__()
        self.numels = None if numels is None else set(numels)
        self.dtype = dtype
        self.total = 0
        self.empty_like = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        name = func._schema.name
        if name.startswith("aten::empty") or name.startswith("aten::zeros"):
            if name == "aten::empty_like":
                self.empty_like += 1
            for tensor in _iter_tensors(output):
                if (
                    tensor.dtype == self.dtype
                    and tensor._base is None
                    and tensor.untyped_storage().nbytes()
                    == tensor.numel() * tensor.element_size()
                    and (self.numels is None or tensor.numel() in self.numels)
                ):
                    self.total += 1
        return output


def _synthetic_pass():
    generator = torch.Generator().manual_seed(9917)
    weight = torch.randn(ROWS, COLUMNS, generator=generator)
    inv_hessian = torch.eye(COLUMNS) + 0.05 * torch.randn(
        COLUMNS, COLUMNS, generator=generator
    )
    inv_hessian.diagonal().add_(1.0)
    codebook = torch.randn(4, 4, generator=generator)
    linear = torch.nn.Linear(COLUMNS, ROWS, bias=False)
    solver = VPTQ(
        linear,
        VPTQConfig(
            vector_lens=[-1, 4],
            num_centroids=[-1, 4],
            block_size=BLOCK_SIZE,
        ),
    )
    solver._outlier_size = 0
    solver._group_size = COLUMNS
    return solver, weight, inv_hessian, codebook


def test_vptq_pass_does_not_allocate_per_column_temporaries():
    solver, weight, inv_hessian, codebook = _synthetic_pass()
    widths = {ROWS * width for width in range(2, BLOCK_SIZE)}

    counter = _AllocationCounter(numels=widths)
    with counter:
        solver._vptq_pass(
            weight=weight,
            inv_hessian=inv_hessian,
            group_bounds=[(0, 0), (0, COLUMNS)],
            vector_lens=(-1, 4),
            centroids={1: codebook},
            res_centroids=None,
            enable_residual=False,
        )

    # One reusable buffer for the whole pass, not one per column.
    assert counter.total == 1
    # The block-boundary update now accumulates straight into `weight`.
    assert counter.empty_like == 0


@pytest.mark.parametrize("device", list(_devices()))
def test_subtract_rank_one_update_matches_k1_mm(device):
    from gptqmodel.quantization.vptq import _subtract_rank_one_update

    generator = torch.Generator(device=device).manual_seed(9918)
    rows, block = 17, 9
    trailing = torch.randn(rows, block, device=device, generator=generator)[:, 3:]
    error = torch.randn(rows, 1, device=device, generator=generator)
    factor = torch.randn(block - 3, device=device, generator=generator)

    expected = trailing.clone()
    expected -= torch.mm(error, factor.unsqueeze(0), out=torch.empty_like(expected))

    buffer = torch.empty(trailing.numel(), dtype=trailing.dtype, device=device)
    actual = trailing.clone()
    _subtract_rank_one_update(actual, error, factor, buffer)

    assert torch.equal(actual, expected)
