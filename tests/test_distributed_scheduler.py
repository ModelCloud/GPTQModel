# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from gptqmodel.distributed.scheduler import DistributedScheduler
from gptqmodel.models.ports.runtime.paged_attention_cache import DistributedHelper


class Cache:
    def __init__(self, ids):
        self.ids = ids

    def batch_select_indices(self, indices):
        self.ids = self.ids.index_select(0, indices)


class Engine:
    def __init__(self, rank=0, replicas=1):
        self.context = SimpleNamespace(
            device=torch.device("cpu"),
            sampling_rank=rank,
            topology=SimpleNamespace(rank=rank, dp_rank=rank, dp_size=replicas, world_size=replicas),
        )
        self.seen = []

    def local_forward(self, ids, *, cache):
        if cache is None:
            cache = Cache(ids)
        else:
            cache.ids = torch.cat((cache.ids, ids), dim=1)
        self.seen.append(cache.ids.tolist())
        return ids[:, -1:], cache

    def sample(self, logits, *, batch_size, temperature, generators):
        if not temperature:
            return logits + 1
        return torch.stack([torch.randint(32, (1,), generator=g) for g in generators])


def test_cancel_and_reuse_active_slot():
    engine = Engine()
    scheduler = DistributedScheduler(engine, max_batch_size=2)
    scheduler.submit("a", [4], max_new_tokens=4)
    scheduler.submit("b", [7], max_new_tokens=3)
    assert scheduler.step() == {"a": 5, "b": 8}
    assert scheduler.cancel("a")
    assert not scheduler.cancel("a")
    scheduler.submit("a", [15, 18], max_new_tokens=3, eos_token_id=19)
    assert scheduler.step() == {"a": 19, "b": 9}
    assert engine.seen == [[[4], [7]], [[7, 8]], [[15, 18]]]
    assert scheduler.step() == {"b": 10}
    assert not scheduler.running()


def test_budget_reserves_generated_tokens():
    scheduler = DistributedScheduler(Engine(), max_batch_size=2, max_cache_tokens=6)
    scheduler.submit("a", [2, 3], max_new_tokens=3)
    scheduler.submit("b", [6], max_new_tokens=1)
    with pytest.raises(ValueError):
        scheduler.submit("a", [8], max_new_tokens=1)
    with pytest.raises(ValueError):
        scheduler.submit("large", [3], max_new_tokens=6)
    assert [scheduler.step() for _ in range(4)] == [{"a": 4}, {"a": 5}, {"a": 6}, {"b": 7}]


def test_replica_affinity():
    scheduler = DistributedScheduler(Engine(replicas=2), max_batch_size=2)
    assert scheduler.submit("a", [2], max_new_tokens=20) == 0
    assert scheduler.submit("b", [6], max_new_tokens=1) == 1
    assert scheduler.submit("c", [6], max_new_tokens=2) == 1
    scheduler.cancel("b")
    assert scheduler.submit("d", [8], max_new_tokens=1) == 1
    with pytest.raises(RuntimeError):
        DistributedScheduler(Engine(rank=1, replicas=2)).cancel("a")


def test_seed_independent_of_batch_and_cancellation():
    def trace(other):
        scheduler = DistributedScheduler(Engine(), max_batch_size=2)
        if other:
            scheduler.submit("other", [7], max_new_tokens=3, temperature=0.5, seed=13)
        scheduler.submit("q", [2], max_new_tokens=5, temperature=0.5, seed=157)
        first = scheduler.step()["q"]
        scheduler.cancel("other")
        return [first] + [scheduler.step()["q"] for _ in range(4)]

    assert trace(True) == trace(False)


def test_legacy_pp_rejected():
    class Mesh:
        mesh_dim_names = ("pp", "tp")

        def __getitem__(self, name):
            return SimpleNamespace(size=lambda: 2)

    with pytest.raises(ValueError, match="DistributedScheduler"):
        DistributedHelper.check_device_mesh_for_cb(Mesh())
