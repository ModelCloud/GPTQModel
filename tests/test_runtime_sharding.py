# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned DTensor shard-on-read helpers."""

import pytest
import torch
from torch.distributed.tensor import DTensor
from torch.distributed.tensor import Replicate as TorchReplicate
from torch.distributed.tensor.placement_types import Replicate, Shard, _StridedShard

from gptqmodel.models.ports.runtime.sharding import DtensorShardOperation, _dtensor_from_local_like


class _SubMesh:
    def __init__(self, size: int, rank: int):
        self._size = size
        self._rank = rank

    def size(self) -> int:
        return self._size

    def get_local_rank(self) -> int:
        return self._rank


class _FakeMesh:
    """Minimal DeviceMesh surface used by ``compute_local_shape_and_global_offset``."""

    def __init__(self, shape: tuple[int, ...], coords: tuple[int, ...]):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self._coords = tuple(coords)
        self.mesh_dim_names = tuple(f"dim{index}" for index in range(self.ndim))
        self.device_type = "cpu"

    def _is_current_rank_part_of_mesh(self) -> bool:
        return True

    def _sym_get_coordinate(self, dim: int) -> int:
        return self._coords[dim]

    def get_local_rank(self) -> int:
        return self._coords[0]

    def size(self) -> int:
        return self.shape[0]

    def get_group(self, dim=None):
        return None

    def __getitem__(self, name: str) -> _SubMesh:
        index = self.mesh_dim_names.index(name)
        return _SubMesh(self.shape[index], self._coords[index])


class _FakeDTensor:
    def __init__(self, shape, mesh, placements):
        self.shape = torch.Size(shape)
        self.ndim = len(shape)
        self.device_mesh = mesh
        self.placements = tuple(placements)


def _reference_operation():
    from transformers.distributed.sharding_utils import DtensorShardOperation as FrameworkOperation

    return FrameworkOperation


@pytest.mark.parametrize(
    ("shape", "mesh_shape", "coords", "placements"),
    [
        ((8, 4), (2,), (0,), [Shard(0)]),
        ((8, 4), (2,), (1,), [Shard(0)]),
        ((8, 6), (3,), (2,), [Shard(1)]),
        ((4, 6), (2, 2), (0, 0), [Shard(0), Shard(1)]),
        ((4, 6), (2, 2), (1, 0), [Shard(0), Shard(1)]),
        ((4, 6), (2, 2), (0, 1), [Shard(0), Shard(1)]),
        ((4, 6), (2, 2), (1, 1), [Shard(0), Shard(1)]),
        ((8, 4), (2,), (0,), [Replicate()]),
        ((8,), (2,), (0,), [_StridedShard(0, split_factor=2)]),
        ((8,), (2,), (1,), [_StridedShard(0, split_factor=2)]),
        ((8, 4), (2, 2), (1, 0), [_StridedShard(0, split_factor=2), Shard(1)]),
    ],
)
def test_dtensor_shard_operation_matches_framework(shape, mesh_shape, coords, placements):
    source = torch.arange(torch.tensor(shape).prod().item(), dtype=torch.float32).reshape(shape)
    mesh = _FakeMesh(mesh_shape, coords)
    param = _FakeDTensor(shape, mesh, placements)
    ours = DtensorShardOperation(param).shard_tensor(source)
    reference = _reference_operation()(param).shard_tensor(source)
    assert torch.equal(ours, reference)


def test_strided_shard_interleaves_groups():
    source = torch.arange(8, dtype=torch.float32)
    mesh = _FakeMesh((2,), (0,))
    operation = DtensorShardOperation(_FakeDTensor((8,), mesh, [_StridedShard(0, split_factor=2)]))
    assert torch.equal(operation.shard_tensor(source), torch.tensor([0.0, 1.0, 4.0, 5.0]))


def test_moe_tensor_idx_ownership_and_wrap_around():
    source = torch.arange(8 * 4, dtype=torch.float32).reshape(8, 4)
    rank0 = DtensorShardOperation(_FakeDTensor((4, 8, 4), _FakeMesh((2,), (0,)), [Shard(0)]))
    rank1 = DtensorShardOperation(_FakeDTensor((4, 8, 4), _FakeMesh((2,), (1,)), [Shard(0)]))

    assert torch.equal(rank0.shard_tensor(source, tensor_idx=0), source)
    assert torch.equal(rank0.shard_tensor(source, tensor_idx=1), source)
    assert rank0.shard_tensor(source, tensor_idx=2) is None
    assert rank1.shard_tensor(source, tensor_idx=0) is None
    assert torch.equal(rank1.shard_tensor(source, tensor_idx=2), source)
    assert torch.equal(rank1.shard_tensor(source, tensor_idx=3), source)

    # The tensor index wraps modulo the number of axis-0 entries.
    assert torch.equal(rank0.shard_tensor(source, tensor_idx=4), source)
    assert torch.equal(rank0.shard_tensor(source, tensor_idx=5), source)
    assert rank1.shard_tensor(source, tensor_idx=4) is None
    assert rank1.shard_tensor(source, tensor_idx=5) is None
    assert rank0.shard_tensor(source, tensor_idx=6) is None
    assert torch.equal(rank1.shard_tensor(source, tensor_idx=6), source)


def test_moe_tensor_idx_slices_inner_sharded_dimensions():
    source = torch.arange(8 * 8, dtype=torch.float32).reshape(8, 8)
    mesh = _FakeMesh((2, 2), (1, 1))
    operation = DtensorShardOperation(_FakeDTensor((4, 8, 8), mesh, [Shard(0), Shard(2)]))
    # Rank owns axis-0 expert 2 and column shard [4, 8).
    assert torch.equal(operation.shard_tensor(source, tensor_idx=2), source[:, 4:8])
    assert operation.shard_tensor(source, tensor_idx=1) is None


def test_stacked_moe_bank_slices_every_sharded_dimension():
    source = torch.arange(4 * 8 * 8, dtype=torch.float32).reshape(4, 8, 8)
    mesh = _FakeMesh((2, 2), (1, 0))
    operation = DtensorShardOperation(_FakeDTensor((4, 8, 8), mesh, [Shard(0), Shard(2)]))
    assert torch.equal(operation.shard_tensor(source), source[2:4, :, 0:4])


def test_dtensor_from_local_like_matches_framework():
    from transformers.distributed.sharding_utils import _dtensor_from_local_like as framework_wrap

    mesh = _FakeMesh((1,), (0,))
    local_ref = DTensor.from_local(torch.zeros(4, 4), mesh, [TorchReplicate()], run_check=False)
    local = torch.arange(16, dtype=torch.float32).reshape(4, 4).t()
    ours = _dtensor_from_local_like(local, local_ref)
    theirs = framework_wrap(local, local_ref)
    assert torch.equal(ours.to_local(), theirs.to_local())
    assert ours.shape == theirs.shape == local_ref.shape
    assert ours.placements == theirs.placements == local_ref.placements
