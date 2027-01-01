# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Issue #4400 item 4: GPTQ's CPU fallback must cover the block update.

The Hessian-inverse fallback moved ``W``/``H`` to the host, but the W-sized
``Losses``/``Q`` allocations and the ``W[:, i2:] -= Err1.matmul(...)`` block
update that follow still ran on the failed device and aborted the run. The
block pass now retries on CPU under the same handler.

Issue #4464: the block-pass retry must restart from the pre-pass weight (the
failed pass already error-propagated finished blocks into ``W`` in place), and
every CPU fallback must carry ``static_groups`` quantizers along with ``W``.

Issue #4463 item 2: QQQ must not keep the input Hessian alive through its
inverse and block pass.
"""

import weakref

import pytest
import torch

from gptqmodel.quantization import gptq as gptq_mod
from gptqmodel.quantization import qqq as qqq_mod
from gptqmodel.quantization.config import QuantizeConfig
from gptqmodel.quantization.gptq import GPTQ
from gptqmodel.quantization.qqq import QQQ
from gptqmodel.utils.load_policy import PlacementConfig


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="the fallback only engages for accelerator allocations",
)

ROWS, COLUMNS = 32, 64


def _task(device):
    # A dedicated generator keeps the CPU and CUDA fixtures identical: the
    # layer's own init draws from the global RNG, which differs per device.
    generator = torch.Generator().manual_seed(4400)
    weight = torch.randn(ROWS, COLUMNS, generator=generator) * 0.05
    layer = torch.nn.Linear(COLUMNS, ROWS, bias=False, dtype=torch.float32, device=device)
    with torch.no_grad():
        layer.weight.copy_(weight.to(device))

    qcfg = QuantizeConfig(
        bits=4,
        group_size=16,
        desc_act=False,
        sym=True,
        damp_percent=0.125,
        placement=PlacementConfig(device=str(device)),
    )
    task = GPTQ(layer, qcfg=qcfg)
    task.quantizer.configure(perchannel=True)
    # Diagonal Hessian: CPU and CUDA Cholesky/inverse are bitwise identical, so
    # the only difference under test is where the block pass runs.
    task.H = torch.eye(COLUMNS) * float(COLUMNS)
    task._hessian_dirty = False
    task._hessian_total_samples = 64
    task.nsamples = 64
    return task


def _fail_first_block_scratch(monkeypatch, error, rows, block):
    real_empty = torch.empty
    state = {"failed": False}

    def flaky(*size, **kwargs):
        shape = tuple(size[0]) if len(size) == 1 and isinstance(size[0], (tuple, list, torch.Size)) else tuple(size)
        device = kwargs.get("device")
        if (
            not state["failed"]
            and device is not None
            and torch.device(device).type == "cuda"
            and shape == (rows, block)
        ):
            state["failed"] = True
            raise error
        return real_empty(*size, **kwargs)

    monkeypatch.setattr(torch, "empty", flaky)
    return state


def test_post_inverse_allocation_failure_retries_on_cpu(monkeypatch):
    reference, *_ = _task("cpu").quantize(blocksize=16)

    task = _task("cuda")
    state = _fail_first_block_scratch(
        monkeypatch,
        torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 32.00 MiB"),
        ROWS,
        16,
    )
    messages = []
    monkeypatch.setattr(
        "gptqmodel.quantization.gptq.log.warn",
        lambda message, *args, **kwargs: messages.append(
            message % args if args else message
        ),
    )

    retried, *_ = task.quantize(blocksize=16)

    assert state["failed"] is True
    assert "block update" in "\n".join(messages)
    assert retried.device.type == "cuda"
    assert torch.equal(reference.cpu(), retried.cpu())


def test_post_inverse_non_memory_failure_is_not_retried(monkeypatch):
    task = _task("cuda")
    state = _fail_first_block_scratch(
        monkeypatch, RuntimeError("unrelated block-pass failure"), ROWS, 16
    )

    with pytest.raises(RuntimeError, match="unrelated block-pass failure"):
        task.quantize(blocksize=16)

    assert state["failed"] is True


# --- issue #4464 ---------------------------------------------------------

DENSE_ROWS, DENSE_COLUMNS, DENSE_BLOCK = 32, 128, 16
DEAD_COLUMNS = (5, 77)


def _dense_hessian(columns, generator, dead_columns=()):
    """Dense, correlated Hessian, optionally with calibration-dead channels.

    A diagonal Hessian has no off-block entries, so ``W[:, i2:] -= ...``
    never changes ``W`` and a retry that reuses the partially updated weight
    looks correct. Correlated inputs make every block update dense.
    """

    inputs = torch.randn(4 * columns, columns, generator=generator)
    half = columns // 2
    inputs[:, :half] += 0.8 * inputs[:, half:]
    for column in dead_columns:
        inputs[:, column] = 0
    return inputs.T @ inputs / inputs.shape[0]


def _dense_task(device, dead_columns=DEAD_COLUMNS, **qcfg_overrides):
    generator = torch.Generator().manual_seed(4464)
    weight = torch.randn(DENSE_ROWS, DENSE_COLUMNS, generator=generator) * 0.05
    hessian = _dense_hessian(DENSE_COLUMNS, generator, dead_columns)
    layer = torch.nn.Linear(
        DENSE_COLUMNS, DENSE_ROWS, bias=False, dtype=torch.float32, device=device
    )
    with torch.no_grad():
        layer.weight.copy_(weight.to(device))

    qcfg = {
        "bits": 4,
        "group_size": 32,
        "desc_act": False,
        "sym": True,
        "damp_percent": 0.01,
        "device": str(device),
    }
    qcfg.update(qcfg_overrides)
    task = GPTQ(layer, qcfg=QuantizeConfig(**qcfg))
    task.quantizer.configure(perchannel=True)
    task.H = hessian.to(device)
    task._hessian_dirty = False
    task._hessian_total_samples = 4 * DENSE_COLUMNS
    task.nsamples = 4 * DENSE_COLUMNS
    return task


def _fail_nth_block_update(monkeypatch, fail_at):
    """Inject an OOM into the requested CUDA trailing-weight update."""

    real_addmm = torch.addmm
    state = {"calls": 0, "failed": False}

    def flaky(input, mat1, mat2, **kwargs):
        if (
            input.device.type == "cuda"
            and tuple(mat1.shape) == (DENSE_ROWS, DENSE_BLOCK)
            and kwargs.get("out") is input
            and kwargs.get("alpha") == -1.0
        ):
            state["calls"] += 1
            if state["calls"] == fail_at:
                state["failed"] = True
                raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 MiB")
        return real_addmm(input, mat1, mat2, **kwargs)

    monkeypatch.setattr(torch, "addmm", flaky)
    return state


def _fail_first_dense_block_scratch(monkeypatch):
    real_empty = torch.empty
    state = {"failed": False}

    def flaky(*size, **kwargs):
        shape = tuple(size[0]) if len(size) == 1 and isinstance(size[0], (tuple, list, torch.Size)) else tuple(size)
        device = kwargs.get("device")
        if (
            not state["failed"]
            and device is not None
            and torch.device(device).type == "cuda"
            and shape == (DENSE_ROWS, DENSE_BLOCK)
        ):
            state["failed"] = True
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 MiB")
        return real_empty(*size, **kwargs)

    monkeypatch.setattr(torch, "empty", flaky)
    return state


_BLOCK_RETRY_CONFIGS = {
    "grouped": {},
    "per_channel": {"group_size": -1},
    "desc_act": {"desc_act": True},
    "act_group_aware": {"act_group_aware": True},
    "static_groups": {"static_groups": True},
    "static_groups_desc_act": {"static_groups": True, "desc_act": True},
}


@pytest.mark.parametrize("fail_at", (2, 4))
@pytest.mark.parametrize("config", sorted(_BLOCK_RETRY_CONFIGS))
def test_block_retry_restarts_from_the_pre_pass_weight(monkeypatch, config, fail_at):
    overrides = _BLOCK_RETRY_CONFIGS[config]

    # Reference: the OOM hits the first block scratch allocation, before any
    # block touched ``W``, so the CPU retry is a clean block pass with the
    # same (device-computed) Hessian inverse.
    with monkeypatch.context() as patch:
        clean_state = _fail_first_dense_block_scratch(patch)
        reference = _dense_task("cuda", **overrides).quantize(blocksize=DENSE_BLOCK)
    assert clean_state["failed"] is True

    state = _fail_nth_block_update(monkeypatch, fail_at)
    retried = _dense_task("cuda", **overrides).quantize(blocksize=DENSE_BLOCK)

    assert state["failed"] is True
    # Q, scale, zero and g_idx must equal the clean restart; reusing the
    # partially error-propagated ``W`` changes most quantized values.
    for expected, actual in zip(reference[:4], retried[:4]):
        assert torch.equal(expected.cpu(), actual.cpu())


def _fail_first_cuda_cholesky_oom(monkeypatch):
    real_dispatch = gptq_mod.linalg_dispatch
    state = {"failed": False}

    def flaky(name, *args, **kwargs):
        tensor = args[0] if args else None
        device_type = (
            tensor.device.type if isinstance(tensor, torch.Tensor) else None
        )
        if name == "cholesky_ex" and device_type == "cuda" and not state["failed"]:
            state["failed"] = True
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return real_dispatch(name, *args, **kwargs)

    monkeypatch.setattr(gptq_mod, "linalg_dispatch", flaky)
    return state


def _fail_first_cuda_cholesky_inverse_oom(monkeypatch):
    """Fail the inverse step after the CUDA Cholesky factor already exists."""

    real_dispatch = gptq_mod.linalg_dispatch
    state = {"failed": False, "calls": []}

    def flaky(name, *args, **kwargs):
        tensor = args[0] if args else None
        device_type = (
            tensor.device.type if isinstance(tensor, torch.Tensor) else None
        )
        state["calls"].append((name, device_type))
        if (
            name == "cholesky_inverse"
            and device_type == "cuda"
            and not state["failed"]
        ):
            state["failed"] = True
            raise RuntimeError("cusolver error: CUSOLVER_STATUS_ALLOC_FAILED")
        return real_dispatch(name, *args, **kwargs)

    monkeypatch.setattr(gptq_mod, "linalg_dispatch", flaky)
    return state


def _fail_first_cuda_hessian_gather(monkeypatch):
    real_index_select = torch.index_select
    state = {"failed": False}

    def flaky(tensor, dim, index, **kwargs):
        if (
            not state["failed"]
            and dim == 0
            and tensor.device.type == "cuda"
            and tuple(tensor.shape) == (DENSE_COLUMNS, DENSE_COLUMNS)
        ):
            state["failed"] = True
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return real_index_select(tensor, dim, index, **kwargs)

    monkeypatch.setattr(torch, "index_select", flaky)
    return state


@pytest.mark.parametrize(
    ("stage", "overrides", "inject"),
    (
        ("Hessian inverse", {}, _fail_first_cuda_cholesky_oom),
        ("Hessian inverse", {"desc_act": True}, _fail_first_cuda_cholesky_oom),
        ("Hessian permutation", {"desc_act": True}, _fail_first_cuda_hessian_gather),
        (
            "act-group Hessian permutation",
            {"act_group_aware": True},
            _fail_first_cuda_hessian_gather,
        ),
    ),
)
def test_static_groups_cpu_fallback_matches_cpu_run(monkeypatch, stage, overrides, inject):
    overrides = {"static_groups": True, **overrides}
    # No dead channels: their tied Hessian diagonal would make the activation
    # order depend on the device's argsort tie-breaking.
    reference = _dense_task("cpu", dead_columns=(), **overrides).quantize(
        blocksize=DENSE_BLOCK
    )

    messages = []
    monkeypatch.setattr(
        "gptqmodel.quantization.gptq.log.warn",
        lambda message, *args, **kwargs: messages.append(
            message % args if args else message
        ),
    )
    state = inject(monkeypatch)
    retried = _dense_task("cuda", dead_columns=(), **overrides).quantize(
        blocksize=DENSE_BLOCK
    )

    assert state["failed"] is True
    assert f"during {stage} on" in "\n".join(messages)
    assert retried[0].device.type == "cuda"
    for expected, actual in zip(reference[:4], retried[:4]):
        assert torch.equal(expected.cpu(), actual.cpu())


def _dense_qqq_task(device, rows=DENSE_ROWS, columns=DENSE_COLUMNS, static_groups=True):
    generator = torch.Generator().manual_seed(4464)
    weight = torch.randn(rows, columns, generator=generator) * 0.05
    hessian = _dense_hessian(columns, generator)
    layer = torch.nn.Linear(columns, rows, bias=False, dtype=torch.float32, device=device)
    with torch.no_grad():
        layer.weight.copy_(weight.to(device))

    qcfg = QuantizeConfig(
        bits=4,
        group_size=32,
        desc_act=False,
        static_groups=static_groups,
        sym=True,
        damp_percent=0.01,
        placement=PlacementConfig(device=str(device)),
    )
    task = QQQ(layer, qcfg=qcfg)
    task.quantizer.configure(4, perchannel=True, sym=True, groupsize=32)
    task.H = hessian.to(device)
    task._materialized_samples = 4 * columns
    task.nsamples = 4 * columns
    return task


def test_qqq_static_groups_cpu_fallback_matches_cpu_run(monkeypatch):
    reference = _dense_qqq_task("cpu").quantize(blocksize=DENSE_BLOCK)

    state = _fail_first_cuda_cholesky_oom(monkeypatch)
    retried = _dense_qqq_task("cuda").quantize(blocksize=DENSE_BLOCK)

    assert state["failed"] is True
    assert retried[0].device.type == "cuda"
    for expected, actual in zip(reference[:4], retried[:4]):
        assert torch.equal(expected.cpu(), actual.cpu())


def test_qqq_late_inverse_step_failure_finishes_on_cpu(monkeypatch):
    """An OOM after the Cholesky step continues from the factor on the host.

    The input Hessian is released once its factor exists, so the retry must
    not need it.
    """

    reference = _dense_qqq_task("cpu").quantize(blocksize=DENSE_BLOCK)
    state = _fail_first_cuda_cholesky_inverse_oom(monkeypatch)
    messages = []
    monkeypatch.setattr(
        "gptqmodel.quantization.qqq.log.warn",
        lambda message, *args, **kwargs: messages.append(
            message % args if args else message
        ),
    )

    retried = _dense_qqq_task("cuda").quantize(blocksize=DENSE_BLOCK)

    assert state["failed"] is True
    assert state["calls"][:2] == [
        ("cholesky_ex", "cuda"),
        ("cholesky_inverse", "cuda"),
    ]
    assert ("cholesky_ex", "cpu") in state["calls"]
    assert ("cholesky_inverse", "cpu") in state["calls"]
    assert "falling back to CPU" in "\n".join(messages)
    assert retried[0].device.type == "cuda"
    for expected, actual in zip(reference[:4], retried[:4]):
        assert torch.equal(expected.cpu(), actual.cpu())


def test_qqq_releases_input_hessian_before_inverse_and_block_pass(monkeypatch):
    columns, rows = 2048, 64
    hessian_bytes = columns * columns * 4
    task = _dense_qqq_task("cuda", rows=rows, columns=columns, static_groups=False)

    real_recover = qqq_mod.recover_damped_hessian_factor
    recover_peaks = []
    hessian_refs = []
    alloc_after_recover = []
    hessian_alive_at_block_pass = []
    alloc_at_block_pass = []
    block_pass_started = False

    def measure_recover(*args, **kwargs):
        hessian = args[0] if args else kwargs["H"]
        hessian_refs.append(weakref.ref(hessian))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        factor, damp = real_recover(*args, **kwargs)
        torch.cuda.synchronize()
        recover_peaks.append(torch.cuda.max_memory_allocated() - baseline)
        alloc_after_recover.append(torch.cuda.memory_allocated())
        return factor, damp

    monkeypatch.setattr(qqq_mod, "recover_damped_hessian_factor", measure_recover)

    real_empty_like = torch.empty_like

    def observe_block_pass(tensor, *args, **kwargs):
        nonlocal block_pass_started
        if (
            not block_pass_started
            and recover_peaks
            and isinstance(tensor, torch.Tensor)
            and tuple(tensor.shape) == (rows, columns)
        ):
            block_pass_started = True
            hessian_alive_at_block_pass.append(hessian_refs[0]() is not None)
            alloc_at_block_pass.append(torch.cuda.memory_allocated())
        return real_empty_like(tensor, *args, **kwargs)

    monkeypatch.setattr(torch, "empty_like", observe_block_pass)

    task.quantize()
    torch.cuda.synchronize()

    # Measure the factorization on its own. The block pass can allocate a
    # backend-specific GEMM workspace unrelated to the Hessian, so the full
    # pass peak cannot isolate the Hessian lifetime. Holding the input
    # Hessian through the inverse adds a full matrix buffer above this bound.
    assert len(recover_peaks) == 1
    assert recover_peaks[0] < 3.5 * hessian_bytes, recover_peaks[0] / hessian_bytes
    # The input Hessian storage must be released before the block pass starts.
    assert block_pass_started is True
    assert hessian_alive_at_block_pass == [False]
    # The block pass starts after the input Hessian is released, so the live
    # allocation dropped by one Hessian buffer.
    assert alloc_after_recover[0] - alloc_at_block_pass[0] > 0.9 * hessian_bytes


def test_desc_act_hessian_gather_allocation_is_bounded(monkeypatch):
    task = _dense_task("cuda", dead_columns=(), desc_act=True)
    hessian = task.H.detach().clone()
    order = torch.argsort(hessian.diag(), descending=True, stable=True)
    expected = hessian.index_select(0, order).index_select(1, order)
    matrix_bytes = hessian.numel() * hessian.element_size()
    real_argsort = torch.argsort
    real_inverse = task.hessian_inverse
    baselines = []
    peaks = []

    def start_gather(tensor, *args, **kwargs):
        permutation = real_argsort(tensor, *args, **kwargs)
        if kwargs.get("descending") and tensor.numel() == DENSE_COLUMNS:
            baselines.append(torch.cuda.memory_allocated())
            torch.cuda.reset_peak_memory_stats()
        return permutation

    def check_permuted(matrix, *args, **kwargs):
        peaks.append(torch.cuda.max_memory_allocated() - baselines[0])
        torch.testing.assert_close(matrix, expected, rtol=0, atol=0)
        return real_inverse(matrix, *args, **kwargs)

    monkeypatch.setattr(torch, "argsort", start_gather)
    monkeypatch.setattr(task, "hessian_inverse", check_permuted)
    monkeypatch.setattr("gptqmodel.quantization.gptq._PERMUTE_CHUNK_VALUES", 8 * DENSE_COLUMNS)
    task.quantize(blocksize=DENSE_BLOCK)

    assert len(peaks) == 1
    assert peaks[0] < 1.5 * matrix_bytes
