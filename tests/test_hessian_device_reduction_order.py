# SPDX-License-Identifier: Apache-2.0
"""Device-arrival order must not change the Hessian used after a restart."""

from itertools import permutations
from types import SimpleNamespace

import pytest
import torch

import gptqmodel.quantization.gsq_qqq as gsq_qqq
from gptqmodel import OffloadConfig
from gptqmodel.quantization import QuantizeConfig
from gptqmodel.quantization.aqlm import AQLM
from gptqmodel.quantization.config import (
    AQLMConfig,
    GSQConfig,
    MacaqConfig,
    NVFP4Config,
    QQQConfig,
    TetraConfig,
    VPTQConfig,
)
from gptqmodel.quantization.device_order import ordered_partial_devices
from gptqmodel.quantization.foem import FOEM
from gptqmodel.quantization.gptaq import GPTAQ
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
        "aqlm": lambda: AQLM(
            linear(),
            AQLMConfig(
                num_codebooks=1,
                nbits_per_codebook=8,
                in_group_size=8,
                epochs=0,
                steps_per_epoch=0,
                kmeans_iters=0,
                offload=OffloadConfig(enabled=False),
            ),
        ),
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
        ("aqlm", torch.float64, "_device_hessian_partials", "_device_sample_counts", 1.0 / 3.0),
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
    expected = torch.zeros((16, 16), dtype=dtype)
    for index in range(3):
        expected.add_(payloads[index])
    if kind == "qqq":
        expected.mul_(2.0 / 3.0)
    elif kind in ("vptq", "tetra", "aqlm"):
        expected.div_(3.0)

    expected_offdiag_tensor = torch.tensor(expected_offdiag, dtype=dtype)
    assert torch.equal(hessian[0, 1], expected_offdiag_tensor), (
        f"{kind} arrival={arrival}: off-diagonal {hessian[0, 1].item()} != "
        f"{expected_offdiag_tensor.item()}"
    )
    assert torch.equal(hessian.view(torch.uint8), expected.view(torch.uint8))
    assert getattr(task, partial_attr) == {}
    if kind == "nvfp4":
        assert len(getattr(task, count_attr)) == 3
    else:
        assert getattr(task, count_attr) == {}

    reused = task.materialize_hessian(torch.device("cpu"))
    assert torch.equal(reused.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("arrival", list(permutations(range(3))))
def test_qqq_gsq_moment_merge_uses_device_order_not_arrival(arrival, monkeypatch):
    hessian_payloads = []
    cross_payloads = []
    for h_vals, c_vals in (
        ([[1e20, 1e20], [1e20, 1e20]], [[1e20, 1e20], [1e20, 1e20]]),
        ([[1e20, -1e20], [-1e20, 1e20]], [[1e20, -1e20], [-1e20, 1e20]]),
        ([[1.0, 1.0], [1.0, 1.0]], [[2.0, 2.0], [2.0, 2.0]]),
    ):
        h_part = torch.zeros((4, 4), dtype=torch.float32)
        h_part[:2, :2] = torch.tensor(h_vals, dtype=torch.float32)
        hessian_payloads.append(h_part)
        c_part = torch.zeros((4, 4), dtype=torch.float32)
        c_part[:2, :2] = torch.tensor(c_vals, dtype=torch.float32)
        cross_payloads.append(c_part)

    task = QQQ(
        torch.nn.Linear(4, 2, bias=False),
        QQQConfig(
            bits=4,
            group_size=-1,
            desc_act=False,
            gsq=GSQConfig(enabled=True, steps=1, candidates=2),
            offload=OffloadConfig(enabled=False),
        ),
    )
    task._gsq_moments = {
        torch.device(f"cuda:{index}"): (
            hessian_payloads[index],
            cross_payloads[index],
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

    expected_h = hessian_payloads[0] + hessian_payloads[1] + hessian_payloads[2]
    expected_c = cross_payloads[0] + cross_payloads[1] + cross_payloads[2]
    assert torch.equal(seen["hessian"][0, 1], torch.tensor(1.0, dtype=torch.float32))
    assert torch.equal(seen["cross"][0, 1], torch.tensor(2.0, dtype=torch.float32))
    assert torch.equal(seen["hessian"].view(torch.uint8), expected_h.view(torch.uint8))
    assert torch.equal(seen["cross"].view(torch.uint8), expected_c.view(torch.uint8))
    assert task._gsq_moments == {}


def test_ordered_partial_devices_orders_by_type_and_numeric_index_and_snapshots():
    assert ordered_partial_devices({}) == ()
    partials = {
        torch.device("cuda:10"): 10,
        torch.device("cuda:2"): 2,
        torch.device("cuda:0"): 0,
        torch.device("cpu"): -1,
    }
    ordered = ordered_partial_devices(partials)
    assert ordered == (
        torch.device("cpu"),
        torch.device("cuda:0"),
        torch.device("cuda:2"),
        torch.device("cuda:10"),
    )
    for device in ordered:
        partials.pop(device)
    assert partials == {}


def test_arrival_order_cancellation_control_loses_unit_residual():
    payloads = [
        torch.tensor([[1e20, 1e20], [1e20, 1e20]], dtype=torch.float32),
        torch.tensor([[1e20, -1e20], [-1e20, 1e20]], dtype=torch.float32),
        torch.ones(2, 2, dtype=torch.float32),
    ]
    naive = torch.zeros(2, 2, dtype=torch.float32)
    for index in (2, 0, 1):
        naive.add_(payloads[index])
    assert naive[0, 1].item() == 0.0

    ordered = torch.zeros(2, 2, dtype=torch.float32)
    for index in (0, 1, 2):
        ordered.add_(payloads[index])
    assert ordered[0, 1].item() == 1.0


@pytest.mark.parametrize("arrival", list(permutations(range(3))))
@pytest.mark.parametrize("kind", ["foem", "gptaq"])
def test_foem_and_gptaq_finalize_use_device_order_for_hessian_and_dxxt(kind, arrival):
    counts = [2, 2, 4]
    total = sum(counts)
    h_payloads = [
        torch.tensor([[1e20, 1e20], [1e20, 1e20]], dtype=torch.float32),
        torch.tensor([[1e20, -1e20], [-1e20, 1e20]], dtype=torch.float32),
        torch.tensor([[1.0, 1.0], [1.0, 1.0]], dtype=torch.float32),
    ]
    d_payloads = [
        torch.tensor([[1e20, 1e20], [1e20, 1e20]], dtype=torch.float32),
        torch.tensor([[1e20, -1e20], [-1e20, 1e20]], dtype=torch.float32),
        torch.tensor([[2.0, 2.0], [2.0, 2.0]], dtype=torch.float32),
    ]

    if kind == "foem":
        task = object.__new__(FOEM)
        task._hessian_state = SimpleNamespace(hessian=None, cpu_after_oom=False)
        task.columns = 2
        task.gptaq = True
        task.module = SimpleNamespace(target_device=None)
        task._foem_device_hessian = {torch.device(f"cuda:{i}"): h_payloads[i] for i in arrival}
        task._foem_device_dxxT = {torch.device(f"cuda:{i}"): d_payloads[i] for i in arrival}
        task._foem_device_counts = {torch.device(f"cuda:{i}"): counts[i] for i in arrival}
        task._finalize_foem_hessian(torch.device("cpu"))
        assert task._foem_device_hessian == {}
        assert task._foem_device_dxxT == {}
        assert task._foem_device_counts == {}
    else:
        task = object.__new__(GPTAQ)
        task._hessian_state = SimpleNamespace(hessian=None, cpu_after_oom=False)
        task.columns = 2
        task._use_native_delta = True
        task.module = SimpleNamespace(target_device=None)
        task._gptaq_device_hessian = {torch.device(f"cuda:{i}"): h_payloads[i] for i in arrival}
        task._gptaq_device_dxxT = {torch.device(f"cuda:{i}"): d_payloads[i] for i in arrival}
        task._gptaq_device_counts = {torch.device(f"cuda:{i}"): counts[i] for i in arrival}
        task._finalize_gptaq_hessian(torch.device("cpu"))
        assert task._gptaq_device_hessian == {}
        assert task._gptaq_device_dxxT == {}
        assert task._gptaq_device_counts == {}

    expected_h = torch.zeros(2, 2, dtype=torch.float32)
    expected_d = torch.zeros(2, 2, dtype=torch.float32)
    for i in range(3):
        weight = counts[i] / total
        expected_h.add_(h_payloads[i], alpha=weight)
        expected_d.add_(d_payloads[i], alpha=weight)
    assert torch.equal(task.H.view(torch.uint8), expected_h.view(torch.uint8))
    assert torch.equal(task.dXXT.view(torch.uint8), expected_d.view(torch.uint8))
    assert task.H[0, 1].item() == pytest.approx(counts[2] / total)
    assert task.dXXT[0, 1].item() == pytest.approx(2.0 * counts[2] / total)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("kind", ["foem", "gptaq"])
def test_foem_and_gptaq_implicit_target_uses_ordered_first_device(kind):
    h_cpu = torch.ones(2, 2, dtype=torch.float32)
    h_cuda = torch.full((2, 2), 2.0, dtype=torch.float32, device="cuda:0")
    if kind == "foem":
        task = object.__new__(FOEM)
        task._hessian_state = SimpleNamespace(hessian=None, cpu_after_oom=False)
        task.columns = 2
        task.gptaq = False
        task.module = SimpleNamespace(target_device=None)
        task._foem_device_hessian = {torch.device("cuda:0"): h_cuda, torch.device("cpu"): h_cpu}
        task._foem_device_dxxT = {}
        task._foem_device_counts = {torch.device("cuda:0"): 1, torch.device("cpu"): 1}
        task._finalize_foem_hessian()
    else:
        task = object.__new__(GPTAQ)
        task._hessian_state = SimpleNamespace(hessian=None, cpu_after_oom=False)
        task.columns = 2
        task._use_native_delta = False
        task.module = SimpleNamespace(target_device=None)
        task._gptaq_device_hessian = {torch.device("cuda:0"): h_cuda, torch.device("cpu"): h_cpu}
        task._gptaq_device_dxxT = {}
        task._gptaq_device_counts = {torch.device("cuda:0"): 1, torch.device("cpu"): 1}
        task._finalize_gptaq_hessian()
    assert task.H.device == torch.device("cpu")


@pytest.mark.parametrize("arrival", list(permutations(range(3))))
@pytest.mark.parametrize("attr", ["_device_hessian_partials", "_device_embedding_counts"])
def test_gptq_select_hessian_target_device_uses_device_order(arrival, attr):
    task = GPTQ(
        torch.nn.Linear(2, 2, bias=False),
        QuantizeConfig(group_size=-1, act_group_aware=False),
    )
    task._final_hessian_device_hint = None
    setattr(task, attr, {torch.device(f"cuda:{i}"): torch.zeros(2) for i in arrival})
    assert task._select_hessian_target_device(None) == torch.device("cuda:0")
    assert task._select_hessian_target_device(torch.device("cuda:2")) == torch.device("cuda:2")
    task._final_hessian_device_hint = torch.device("cpu")
    assert task._select_hessian_target_device(None) == torch.device("cpu")
