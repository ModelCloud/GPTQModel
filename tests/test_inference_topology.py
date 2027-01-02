# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from itertools import permutations

import pytest
import torch

from gptqmodel.distributed.topology import DistributedConfig, ParallelContext, ParallelTopology


@pytest.mark.parametrize("size", [True, False, 1.5, 0, -1, None])
def test_reject_invalid_sizes(size):
    with pytest.raises(ValueError):
        DistributedConfig("data", size)


def test_reject_invalid_topology():
    config = DistributedConfig("tensor", 2)
    with pytest.raises(ValueError):
        DistributedConfig("tp", 2)
    for spec in [(), (config, config), config]:
        with pytest.raises(ValueError):
            ParallelTopology.from_config(spec, world_size=4, rank=0)
    with pytest.raises(ValueError):
        ParallelTopology.from_config(config, world_size=2, rank=2)
    with pytest.raises(TypeError):
        ParallelTopology.from_config((config, "data"), world_size=2, rank=0)


def test_eight_rank_group_membership_and_global_peers():
    spec = tuple(DistributedConfig(mode, 2) for mode in ("pipeline", "data", "tensor"))
    expected = {
        "tp": [(0, 1), (2, 3), (4, 5), (6, 7)],
        "pp": [(0, 4), (1, 5), (2, 6), (3, 7)],
        "dp": [(0, 2), (1, 3), (4, 6), (5, 7)],
        "replica": [(0, 1, 4, 5), (2, 3, 6, 7)],
    }
    for order in permutations(spec):
        for rank in range(8):
            t = ParallelTopology.from_config(order, world_size=8, rank=rank)
            assert list(t.groups()) == [(name, group) for name, groups in expected.items() for group in groups]
            assert t.rank_at(t.dp_rank, t.tp_rank, t.pp_rank) == rank
            c = ParallelContext(t, torch.device("cpu"))
            leader = 0 if rank in expected["replica"][0] else 2
            assert c.replica_leader == leader
            assert c.sampling_rank == leader + 4
            assert c.prev_rank == (rank - 4 if rank >= 4 else None)
            assert c.next_rank == (rank + 4 if rank < 4 else None)


def test_single_rank_needs_no_rendezvous(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "0")
    c = ParallelContext.create(DistributedConfig("data", 1), device="cpu")
    assert c.dp_group is c.tp_group is c.pp_group is c.replica_group is None
    assert c.replica_leader == c.sampling_rank == 0
    c.close()
    c.close()
