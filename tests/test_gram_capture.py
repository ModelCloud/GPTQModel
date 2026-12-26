# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.quantization.config import MacaqConfig
from gptqmodel.quantization.macaq import Macaq
from gptqmodel.quantization.nvfp4 import NVFP4Task


@pytest.fixture(params=["macaq", "nvfp4"])
def make_task(request):
    layer = torch.nn.Linear(16, 2, bias=False)
    if request.param == "macaq":
        return lambda: Macaq(layer, MacaqConfig())
    return lambda: NVFP4Task(layer)


@pytest.mark.parametrize("adopt", [False, True])
@pytest.mark.parametrize("devices", [("cpu", "cpu"), ("cpu", "cuda:0"), ("cuda:0", "cuda:1")])
def test_resume_gram_capture(make_task, adopt, devices):
    if torch.cuda.device_count() < sum(d.startswith("cuda") for d in devices):
        pytest.skip(f"requires {devices}")
    a = torch.tensor([[1.0, 2.0], [3.0, -1.0]]).repeat(1, 8)
    b = torch.tensor([[2.0, 3.0], [-1.0, 4.0], [1.0, 1.0]]).repeat(1, 8)
    leader = make_task()
    leader.add_batch(a)
    snapshot = leader.materialize_hessian()
    assert torch.equal(snapshot, a.T @ a)
    assert leader.materialize_hessian() is snapshot

    task = leader
    if adopt:
        task = make_task()
        task.adopt_hessian_from(leader)
    task.add_batch(b[:1].to(devices[0]))
    task.add_batch(b[1:].to(devices[1]))
    merged = task.materialize_hessian()
    assert torch.equal(merged, a.T @ a + b.T @ b)
    assert task.materialize_hessian() is merged
    assert task.nsamples == len(a) + len(b)
    assert torch.equal(snapshot, a.T @ a)
    if adopt:
        assert leader.materialize_hessian() is snapshot
        assert leader.nsamples == len(a)


def test_failed_second_partial_blocks_reuse(make_task):
    task = make_task()
    task.add_batch(torch.ones(2, 16))
    snapshot = task.materialize_hessian()
    task.add_batch(torch.ones(3, 16))
    partials = task._device_partials if isinstance(task, NVFP4Task) else task._device_hessian_partials
    # CPU sorts first. A malformed second payload fails after the first drain.
    partials[torch.device("cuda:0")] = torch.ones(17, 17)
    with pytest.raises(RuntimeError, match="size"):
        task.materialize_hessian()
    assert torch.equal(snapshot, torch.full((16, 16), 2.0))
    with pytest.raises(RuntimeError, match="incomplete"):
        task.materialize_hessian()
    with pytest.raises(RuntimeError, match="incomplete"):
        task.quantize()
    with pytest.raises(RuntimeError, match="incomplete"):
        task.add_batch(torch.ones(1, 16))

    replacement = make_task()
    replacement.add_batch(torch.ones(4, 16))
    task.adopt_hessian_from(replacement)
    assert task.nsamples == 4
    assert torch.equal(task.materialize_hessian(), torch.full((16, 16), 4.0))
