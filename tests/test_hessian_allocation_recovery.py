# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Final Hessian allocation may retry on CPU without losing captured rows."""

import sys
from types import SimpleNamespace

import pytest
import torch

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig
from gptqmodel.looper.gptq_processor import GPTQProcessor
from gptqmodel.looper.module_looper import ModuleLooper
from gptqmodel.quantization import gptq as gptq_module
from gptqmodel.quantization.config import GPTQConfig
from gptqmodel.quantization.gptq import GPTQ
from gptqmodel.utils.load_policy import PlacementConfig


CPU = torch.device("cpu")
CUDA = torch.device("cuda:0")
COLUMNS = 64


def _captured_task(previous=False):
    task = GPTQ(torch.nn.Linear(COLUMNS, 32, bias=False), GPTQConfig(placement=PlacementConfig(device="cpu"), group_size=32))
    generator = torch.Generator().manual_seed(4)
    batches = [torch.randn(12, COLUMNS, generator=generator) for _ in range(8)]
    for index, batch in enumerate(batches):
        task.add_batch(batch, None)
        if previous and index == 2:
            task.finalize_hessian(CPU)
    rows = torch.cat(batches).double()
    expected = (rows.T @ rows) * (2.0 / len(rows))
    return task, expected


def _refuse_cuda_allocation(monkeypatch, error):
    zeros = torch.zeros
    refused = []

    def allocate(*args, **kwargs):
        if torch.device(kwargs.get("device") or CPU).type == "cuda":
            refused.append(kwargs["device"])
            raise error
        return zeros(*args, **kwargs)

    monkeypatch.setattr(gptq_module.torch, "zeros", allocate)
    return refused


def test_final_allocation_retries_on_cpu(monkeypatch):
    task, expected = _captured_task(previous=True)
    refused = _refuse_cuda_allocation(monkeypatch, torch.OutOfMemoryError())

    actual = task.finalize_hessian(CUDA)

    assert refused == [CUDA]
    assert actual.device == CPU
    assert task.nsamples == task._hessian_total_samples == 96
    assert not task._device_hessian_partials
    assert not task._device_sample_counts
    assert task._final_hessian_device_hint == CPU
    assert torch.isfinite(actual).all()
    assert float(torch.linalg.vector_norm(actual.double() - expected) / torch.linalg.vector_norm(expected)) < 1e-6


@pytest.mark.parametrize("error", [RuntimeError("device lost"), torch.OutOfMemoryError("CPU allocation")])
def test_failed_allocation_preserves_capture(monkeypatch, error):
    task, expected = _captured_task(previous=True)
    before = {key: tensor.clone() for key, tensor in task._device_hessian_partials.items()}
    counts = dict(task._device_sample_counts)
    previous = task.H.clone()
    zeros = torch.zeros
    attempts = []

    def allocate(*args, **kwargs):
        device = torch.device(kwargs.get("device") or CPU)
        attempts.append(device)
        if device.type == "cuda" and isinstance(error, torch.OutOfMemoryError):
            raise torch.OutOfMemoryError("CUDA allocation")
        raise error

    monkeypatch.setattr(gptq_module.torch, "zeros", allocate)
    with pytest.raises(RuntimeError) as caught:
        task.finalize_hessian(CUDA)
    assert caught.value is error
    assert attempts == ([CUDA, CPU] if isinstance(error, torch.OutOfMemoryError) else [CUDA])
    assert task._device_sample_counts == counts
    assert torch.equal(task.H, previous)
    for key, tensor in before.items():
        assert torch.equal(task._device_hessian_partials[key], tensor)
    monkeypatch.setattr(gptq_module.torch, "zeros", zeros)
    actual = task.finalize_hessian(CPU)
    assert task.nsamples == 96
    assert float(torch.linalg.vector_norm(actual.double() - expected) / torch.linalg.vector_norm(expected)) < 1e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("matrices", [0, 1])
@pytest.mark.parametrize("partials", [1, 2])
def test_cuda_reduction_out_of_memory_finishes_on_cpu(matrices, partials):
    """Let the real allocator refuse the result, or the copy of a partial into it."""
    columns = 2048
    task = GPTQ(torch.nn.Linear(columns, 8, bias=False), GPTQConfig(placement=PlacementConfig(device="cpu"), group_size=32))
    batches = [torch.randn(64, columns, generator=torch.Generator().manual_seed(seed)) for seed in range(partials)]
    if partials == 2:
        # The CUDA partial is reduced first and must survive the move to CPU.
        task.add_batch(batches[1].cuda(), None)
    task.add_batch(batches[0], None)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    limit = torch.cuda.memory_reserved() + matrices * columns * columns * 4 + (4 << 20)
    try:
        torch.cuda.set_per_process_memory_fraction(limit / torch.cuda.get_device_properties(0).total_memory)
        actual = task.finalize_hessian(CUDA)
        assert actual.device == CPU
        assert task.hessian_on_cpu_after_oom
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)
    rows = torch.cat(batches).double()
    expected = rows.T @ rows * (2 / len(rows))
    assert task.nsamples == len(rows)
    assert float(torch.linalg.vector_norm(actual.double() - expected) / torch.linalg.vector_norm(expected)) < 1e-6
    returned = task.finalize_hessian(CUDA)
    assert returned.device == CUDA and torch.equal(returned.cpu(), actual)


@pytest.mark.parametrize("previous, refused_copy", [(False, 2), (True, 1)])
def test_copy_out_of_memory_keeps_reduced_rows(monkeypatch, previous, refused_copy):
    task, expected = _captured_task(previous)
    if not previous:
        half = task._device_hessian_partials[CPU]
        task._device_hessian_partials = {CPU: half * 0.25, torch.device("cuda:1"): half * 0.75}
        count = task._device_sample_counts[CPU]
        task._device_sample_counts = {CPU: count // 4, torch.device("cuda:1"): count - count // 4}
    move = gptq_module.safe_move_to
    refused = []

    class CudaResult(torch.Tensor):
        """A CPU result that reports the requested CUDA device."""

        device = CUDA

    zeros = torch.zeros

    def allocate(*args, **kwargs):
        if kwargs.get("device") == CUDA:
            return zeros(*args, **{**kwargs, "device": CPU}).as_subclass(CudaResult)
        return zeros(*args, **kwargs)

    def transfer(tensor, device, *args, **kwargs):
        if isinstance(tensor, CudaResult):
            return tensor.as_subclass(torch.Tensor).clone()
        if torch.device(device).type == "cuda":
            refused.append(device)
            if len(refused) == refused_copy:
                raise torch.OutOfMemoryError("injected")
            return tensor
        return move(tensor, device, *args, **kwargs)

    monkeypatch.setattr(gptq_module.torch, "zeros", allocate)
    monkeypatch.setattr(gptq_module, "safe_move_to", transfer)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    actual = task.finalize_hessian(CUDA)
    assert refused == [CUDA] * refused_copy
    assert actual.device == CPU and task.hessian_on_cpu_after_oom
    assert task.nsamples == 96
    assert float(torch.linalg.vector_norm(actual.double() - expected) / torch.linalg.vector_norm(expected)) < 1e-6


@pytest.mark.parametrize("solver", ["subclass", "gsq"])
def test_other_solvers_still_raise(monkeypatch, solver):
    task, _ = _captured_task()
    if solver == "subclass":
        task.__class__ = type("OtherSolver", (GPTQ,), {})
    else:
        monkeypatch.setattr(task.qcfg, "gsq", object(), raising=False)
    refused = _refuse_cuda_allocation(monkeypatch, torch.OutOfMemoryError("target is full"))
    with pytest.raises(torch.OutOfMemoryError, match="target is full"):
        task.finalize_hessian(CUDA)
    assert refused == [CUDA]


def test_exl3_never_receives_a_cpu_hessian_for_a_cuda_target(monkeypatch):
    from gptqmodel.looper.exllamav3_processor import prepare_exl3_hessian

    task, _ = _captured_task()
    _refuse_cuda_allocation(monkeypatch, torch.OutOfMemoryError())
    finalize = task.finalize_hessian

    def refuse(self, device, *args, **kwargs):
        raise torch.OutOfMemoryError("target is full")

    def finalize_then_refuse(**kwargs):
        finalize(**kwargs)
        monkeypatch.setattr(torch.Tensor, "to", refuse)

    monkeypatch.setattr(task, "finalize_hessian", finalize_then_refuse)
    with pytest.raises(torch.OutOfMemoryError, match="target is full"):
        prepare_exl3_hessian(task, target_device=CUDA, module_full_name="proj")


def test_shared_hessians_survive_repeated_cuda_pressure(monkeypatch):
    leader, expected = _captured_task()
    follower, _ = _captured_task()
    reference, _ = _captured_task()
    for task in (leader, follower, reference):
        task.module.load_state_dict(leader.module.state_dict())
        task.quantizer.configure(perchannel=True)
    clean = reference.quantize()
    leader._final_hessian_device_hint = CUDA
    leader.module.target_device = follower.module.target_device = CUDA
    refused = _refuse_cuda_allocation(monkeypatch, torch.OutOfMemoryError())
    move = gptq_module.safe_move_to
    attempts = []

    def refuse_move(tensor, device, *args, **kwargs):
        if torch.device(device) == CUDA:
            attempts.append(tensor.shape)
            raise torch.OutOfMemoryError()
        return move(tensor, device, *args, **kwargs)

    monkeypatch.setattr(gptq_module, "safe_move_to", refuse_move)
    follower.adopt_hessian_from(leader)
    assert refused == [CUDA]
    assert leader.H.data_ptr() != follower.H.data_ptr()
    for task in (leader, follower):
        torch.testing.assert_close(task.H.double(), expected, rtol=1e-5, atol=1e-6)
        result = task.quantize()
        assert result[-1] == 96
        for actual, original in zip(result[:4], clean[:4]):
            assert torch.equal(actual, original)
    assert attempts == [(COLUMNS, COLUMNS)] * 3


@pytest.mark.parametrize(
    "device",
    [CPU, pytest.param(CUDA, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required"))],
)
def test_shared_projections_quantize_with_cpu_hessians(tmp_path, monkeypatch, device):
    from tests.test_gptq_processor_hessian_release_5026 import _rows, _tiny_model

    model = GPTQModel.load(
        str(_tiny_model(tmp_path / "tiny")),
        quantization=GPTQConfig(bits=4, group_size=32, placement=PlacementConfig(device=str(device)), offload=OffloadConfig(enabled=False)),
        backend=BACKEND.TORCH,
        dtypes=DtypeConfig(compute=torch.float16),
    )
    if device == CPU:
        # Exercise the real calibration, cohort selection and packing on CPU.
        monkeypatch.setattr(
            GPTQ, "_select_hessian_target_device", lambda self, requested: CUDA if self.columns == COLUMNS else CPU,
        )

    zeros, move, adopt = torch.zeros, gptq_module.safe_move_to, GPTQ.adopt_hessian_from
    pairs = []

    def allocate(*args, **kwargs):
        if kwargs.get("device") == CUDA and sys._getframe(1).f_code is GPTQ.materialize_global_hessian.__code__:
            raise torch.OutOfMemoryError()
        return zeros(*args, **kwargs)

    def transfer(tensor, target, *args, **kwargs):
        if tensor.device == CPU and torch.device(target) == CUDA and sys._getframe(1).f_code in (
            GPTQ.materialize_global_hessian.__code__, adopt.__code__,
        ):
            raise torch.OutOfMemoryError()
        return move(tensor, target, *args, **kwargs)

    def check_adoption(follower, leader):
        adopt(follower, leader)
        expected_device = CUDA if device == CUDA else CPU
        assert follower.H.device == leader.H.device == expected_device
        assert follower.nsamples == leader.nsamples > COLUMNS
        pairs.append((leader.name, follower.name))

    monkeypatch.setattr(torch, "zeros", allocate)
    monkeypatch.setattr(gptq_module, "safe_move_to", transfer)
    monkeypatch.setattr(GPTQ, "adopt_hessian_from", check_adoption)
    model.quantize(CalibrationConfig(dataset=_rows(), batch_size=1), backend=BACKEND.TORCH)
    assert any("self_attn" in name for name, _ in pairs)
    assert any("mlp" in name for name, _ in pairs)
    assert sum(name.endswith("qweight") for name in model.model.state_dict()) == 14


@pytest.mark.parametrize("replace", [False, True])
def test_processor_allows_only_the_recovered_hessian(monkeypatch, replace):
    task, _ = _captured_task()
    _refuse_cuda_allocation(monkeypatch, torch.OutOfMemoryError())
    task.finalize_hessian(CUDA)
    weight = SimpleNamespace(device=CUDA, data=SimpleNamespace(device=CUDA))
    task.module = SimpleNamespace(weight=weight)
    task.quantizer = None
    named = SimpleNamespace(name="q", full_name="self_attn.q", state={}, target_device=CUDA, module=task.module)
    processor = SimpleNamespace(tasks={"q": task}, lock=task.lock, draw_progress=lambda title: None)
    ModuleLooper._rehome_processor_task(None, processor, named, CUDA)

    class ReachedSolve(Exception):
        pass

    def solve():
        raise ReachedSolve

    monkeypatch.setattr(task, "quantize", solve)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    if replace:
        task.H = task.H.clone()
        with pytest.raises(AssertionError, match="GPTQ Hessian tensor"):
            GPTQProcessor.process(processor, named)
    else:
        with pytest.raises(ReachedSolve):
            GPTQProcessor.process(processor, named)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_successful_retry_keeps_hessian_on_cuda(monkeypatch):
    task, expected = _captured_task()
    with monkeypatch.context() as patch:
        _refuse_cuda_allocation(patch, torch.OutOfMemoryError())
        assert task.finalize_hessian(CUDA).device == CPU
    recovered = task.finalize_hessian(CUDA)
    assert recovered.device == CUDA
    assert not task.hessian_on_cpu_after_oom
    # Shared followers materialize the leader again without an explicit target.
    assert task.finalize_hessian() is recovered
    torch.testing.assert_close(recovered.cpu().double(), expected, rtol=1e-5, atol=1e-6)
