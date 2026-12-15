# SPDX-License-Identifier: Apache-2.0
"""Device-arrival order must not change the Hessian used after a restart."""

from itertools import permutations

import pytest
import torch

import gptqmodel.quantization.gsq_qqq as gsq_qqq
from gptqmodel.quantization import QuantizeConfig
from gptqmodel.quantization.config import (
    GSQConfig,
    MacaqConfig,
    NVFP4Config,
    QQQConfig,
    TetraConfig,
    VPTQConfig,
)
from gptqmodel.quantization.gptq import GPTQ
from gptqmodel.quantization.macaq import Macaq
from gptqmodel.quantization.nvfp4 import NVFP4Task
from gptqmodel.quantization.qqq import QQQ
from gptqmodel.quantization.tetra import Tetra
from gptqmodel.quantization.vptq import VPTQ


@pytest.mark.parametrize("arrival", list(permutations(range(3))))
def test_hessian_reduction_uses_device_order_not_arrival(arrival):
    # Each matrix is positive semidefinite and can be an actual X.T @ X.
    # Off-diagonal cancellation exposes non-associative floating-point sums.
    # CPU payloads with CUDA identity keys simulate arrival order without
    # pretending this is a physical multi-GPU integration test.
    partials = [
        torch.tensor([[1e20, 1e20], [1e20, 1e20]], dtype=torch.float32),
        torch.tensor([[1e20, -1e20], [-1e20, 1e20]], dtype=torch.float32),
        torch.ones(2, 2, dtype=torch.float32),
    ]
    task = GPTQ(
        torch.nn.Linear(2, 2, bias=False),
        QuantizeConfig(group_size=-1, act_group_aware=False),
    )
    task._device_hessian_partials = {
        torch.device(f"cuda:{index}"): partials[index] for index in arrival
    }
    task._device_sample_counts = {torch.device(f"cuda:{index}"): 1 for index in arrival}
    task._hessian_dirty = True
    task.materialize_global_hessian(torch.device("cpu"))
    # Mirror ``materialize_global_hessian``: it reduces in device order and
    # applies the per-partial weight inside ``add_`` (``alpha=2/n``).  On CPU
    # torch fuses that into an FMA, so summing first and scaling afterwards
    # gives a different bit pattern for these cancelling payloads.
    expected = torch.zeros(2, 2)
    for index in sorted(arrival):
        expected.add_(partials[index], alpha=2.0 / 3.0)
    assert task.nsamples == 3
    assert torch.equal(task.H.view(torch.uint8), expected.view(torch.uint8))


def _task_factories():
    def linear():
        return torch.nn.Linear(16, 2, bias=False)

    return {
        "qqq": lambda: QQQ(linear(), QQQConfig()),
        "vptq": lambda: VPTQ(
            linear(),
            VPTQConfig(
                vector_lens=[-1, 4],
                num_centroids=[-1, 16],
                num_res_centroids=[-1, -1],
            ),
        ),
        "tetra": lambda: Tetra(linear(), TetraConfig(search_effort="fast", percdamp=0.05)),
        "macaq": lambda: Macaq(linear(), MacaqConfig()),
        "nvfp4": lambda: NVFP4Task(linear(), NVFP4Config()),
    }


@pytest.mark.parametrize(
    ("kind", "dtype", "partial_attr", "count_attr", "expected_offdiag"),
    [
        ("qqq", torch.float32, "_device_hessian_partials", "_device_sample_counts", 2.0 / 3.0),
        ("vptq", torch.float64, "_device_hessian_partials", "_device_sample_counts", 1.0 / 3.0),
        ("tetra", torch.float64, "_device_hessian_partials", "_device_sample_counts", 1.0 / 3.0),
        ("macaq", torch.float32, "_device_hessian_partials", "_device_sample_counts", 1.0),
        ("nvfp4", torch.float32, "_device_partials", "_device_counts", 1.0),
    ],
)
@pytest.mark.parametrize("arrival", list(permutations(range(3))))
def test_hessian_materialization_uses_device_order_not_arrival(
    kind, dtype, partial_attr, count_attr, expected_offdiag, arrival
):
    # Cancelling partials expose non-associative floating-point sums: adding
    # the 1.0 payload before the two 1e20 payloads loses it, while adding it
    # after them preserves it.  CPU payloads with CUDA identity keys simulate
    # capture arrival order without needing multiple physical GPUs.
    payloads = []
    for values in (
        [[1e20, 1e20], [1e20, 1e20]],
        [[1e20, -1e20], [-1e20, 1e20]],
        [[1.0, 1.0], [1.0, 1.0]],
    ):
        partial = torch.zeros((16, 16), dtype=dtype)
        partial[:2, :2] = torch.tensor(values, dtype=dtype)
        payloads.append(partial)

    task = _task_factories()[kind]()
    setattr(
        task,
        partial_attr,
        {torch.device(f"cuda:{index}"): payloads[index] for index in arrival},
    )
    setattr(
        task,
        count_attr,
        {torch.device(f"cuda:{index}"): 1 for index in arrival},
    )

    hessian = task.materialize_hessian(torch.device("cpu"))
    expected_offdiag_tensor = torch.tensor(expected_offdiag, dtype=dtype)
    assert torch.equal(hessian[0, 1], expected_offdiag_tensor), (
        f"{kind} arrival={arrival}: off-diagonal {hessian[0, 1].item()} != "
        f"{expected_offdiag_tensor.item()}"
    )


@pytest.mark.parametrize("arrival", list(permutations(range(3))))
def test_qqq_gsq_moment_merge_uses_device_order_not_arrival(arrival, monkeypatch):
    payloads = []
    for values in (
        [[1e20, 1e20], [1e20, 1e20]],
        [[1e20, -1e20], [-1e20, 1e20]],
        [[1.0, 1.0], [1.0, 1.0]],
    ):
        partial = torch.zeros((4, 4), dtype=torch.float32)
        partial[:2, :2] = torch.tensor(values, dtype=torch.float32)
        payloads.append(partial)

    task = QQQ(
        torch.nn.Linear(4, 2, bias=False),
        QQQConfig(
            bits=4,
            group_size=-1,
            desc_act=False,
            gsq=GSQConfig(enabled=True, steps=1, candidates=2),
            offload_to_disk=False,
        ),
    )
    task._gsq_moments = {
        torch.device(f"cuda:{index}"): (
            payloads[index],
            payloads[index],
            1,
        )
        for index in arrival
    }
    result = [
        torch.zeros(2, 4),
        torch.ones(2, 1),
        torch.zeros(2, 1),
        torch.arange(4),
        0.0,
        0.0,
        0.0,
        torch.ones(2),
        3,
    ]
    task._quantize_impl = lambda blocksize=128: result

    seen = {}

    def fake_refine(codes, scales, **kwargs):
        seen["hessian"] = kwargs["hessian"].clone()
        seen["cross"] = kwargs["cross_moment"].clone()
        return codes, 0.0, 0.0, []

    monkeypatch.setattr(gsq_qqq, "refine_qqq_codes", fake_refine)
    task.quantize()

    expected = torch.tensor(1.0, dtype=torch.float32)
    assert torch.equal(seen["hessian"][0, 1], expected), (
        f"arrival={arrival}: hessian off-diagonal {seen['hessian'][0, 1].item()} != 1.0"
    )
    assert torch.equal(seen["cross"][0, 1], expected), (
        f"arrival={arrival}: cross off-diagonal {seen['cross'][0, 1].item()} != 1.0"
    )
