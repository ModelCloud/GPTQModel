# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Resume staging failures without replaying a committed Hessian prefix."""

import contextlib

import pytest
import torch

from gptqmodel.quantization import gptq as gptq_module
from gptqmodel.quantization.config import GPTQConfig, HessianConfig
from gptqmodel.quantization.gptq import GPTQ, release_workspace_cache
from gptqmodel.utils.load_policy import PlacementConfig


CPU = torch.device("cpu")
CUDA = torch.device("cuda:0")
COLUMNS = 64


class _CudaTensor(torch.Tensor):
    """CPU storage with a simulated transfer boundary, never a CUDA kernel."""

    @property
    def device(self):
        return CUDA

    def to(self, *args, **kwargs):
        device = kwargs.get("device", args[0] if args and isinstance(args[0], torch.device) else None)
        if device is not None and torch.device(device).type == "cpu":
            return self.as_subclass(torch.Tensor).to(*args, **kwargs).clone()
        return super().to(*args, **kwargs)


def _task(chunk_size=4, capped=False):
    return GPTQ(
        torch.nn.Linear(COLUMNS, 32, bias=False),
        GPTQConfig(placement=PlacementConfig(device="cpu"), group_size=32, desc_act=capped,
                   hessian=HessianConfig(chunk_size=chunk_size, sink_row_cap_median_multiple=2.0)),
    )


def _batches():
    generator = torch.Generator().manual_seed(17)
    batches = [torch.randn(12, COLUMNS, generator=generator) for _ in range(2)]
    for batch in batches:
        batch[-1] *= 20
    return batches


def _simulate_cuda(task, monkeypatch):
    borrow = task.borrow_materialized_chunk_fp32
    monkeypatch.setattr(gptq_module, "quant_blas_backend", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(gptq_module, "safe_move_to", lambda tensor, device, **kw: tensor.to(device=device, **kw))

    def materialize(chunk, rows):
        return borrow(chunk.as_subclass(torch.Tensor), rows)

    monkeypatch.setattr(task, "borrow_materialized_chunk_fp32", materialize)
    return materialize


@pytest.mark.parametrize("refused,failure_chunk,weighted,capped", [
    ("staging", 1, False, False), ("workspace", 2, False, False), ("staging", 3, True, True),
])
def test_refused_chunk_resumes_only_uncommitted_rows(monkeypatch, refused, failure_chunk, weighted, capped):
    task = _task(capped=capped)
    first, second = _batches()
    weights = torch.tensor([0., 1., 4.] * 4) if weighted else None
    # Independent whole-batch cap, then affinity weighting, before the dot product.
    expected = torch.zeros(COLUMNS, COLUMNS, dtype=torch.float64)
    for batch in (first, second):
        rows = batch.double()
        if capped:
            norms = torch.linalg.vector_norm(rows, dim=1)
            threshold = min(torch.quantile(norms, 0.999), 2 * norms.median())
            rows = rows * (threshold / norms).clamp(max=1).unsqueeze(1)
        if weights is not None:
            rows = rows * weights.double().sqrt().unsqueeze(1)
        expected += rows.T @ rows
    task.add_batch(first, None, row_weights=weights)
    partial = task._device_hessian_partials.pop(CPU).as_subclass(_CudaTensor)
    task._device_hessian_partials[CUDA] = partial
    task._device_sample_counts = {CUDA: 12}
    materialize = _simulate_cuda(task, monkeypatch)
    calls = []
    addmm = torch.Tensor.addmm_

    def refuse(step):
        if step == refused and calls == [(CUDA, 4)] * failure_chunk:
            raise torch.OutOfMemoryError(f"injected {step} failure")

    def fail(chunk, rows):
        calls.append((chunk.device, rows))
        refuse("staging")
        return materialize(chunk, rows)

    def product(tensor, *args, **kwargs):
        refuse("workspace")
        return addmm(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "addmm_", product)
    monkeypatch.setattr(task, "borrow_materialized_chunk_fp32", fail)
    matrix = second.as_subclass(_CudaTensor)
    # Weight transfers are already on the logical capture device.
    if weights is not None:
        weights = weights.as_subclass(_CudaTensor)
        monkeypatch.setattr(_CudaTensor, "to", _cuda_to)
    task.add_batch(matrix, None, row_weights=weights)
    actual = task._device_hessian_partials[CUDA]
    assert task.nsamples == 24
    assert task._device_sample_counts == {CUDA: 24}
    assert task.fwd_counter == 2
    assert calls == [(CUDA, 4)] * failure_chunk + [(CPU, 4)] * (4 - failure_chunk)
    assert actual.device == CPU
    torch.testing.assert_close(actual.double(), expected, rtol=2e-6, atol=2e-4)
    torch.testing.assert_close(task.finalize_hessian(CPU).double(), expected / 12, rtol=2e-6, atol=2e-5)


def _cuda_to(self, *args, **kwargs):
    device = kwargs.get("device")
    if device is not None:
        kwargs["device"] = CPU
    result = self.as_subclass(torch.Tensor).to(*args, **kwargs)
    return result.as_subclass(_CudaTensor) if device is not None and torch.device(device).type == "cuda" else result.clone()


@pytest.mark.parametrize("failure", ["staging", "write", "cpu_continuation"])
def test_failed_live_capture_refuses_reuse_and_finalization(monkeypatch, failure):
    task = _task()
    first, second = _batches()
    task.add_batch(first, None)
    partial = task._device_hessian_partials.pop(CPU).as_subclass(_CudaTensor)
    task._device_hessian_partials[CUDA] = partial
    task._device_sample_counts = {CUDA: 12}
    borrow = _simulate_cuda(task, monkeypatch)
    calls = []
    addmm = torch.Tensor.addmm_

    def fail(chunk, rows):
        calls.append(chunk.device)
        if len(calls) == 2:
            if failure == "staging":
                raise RuntimeError("device lost")
            if failure == "cpu_continuation":
                raise torch.OutOfMemoryError("injected")
        if chunk.device == CPU and failure == "cpu_continuation":
            raise torch.OutOfMemoryError("host exhausted")
        return borrow(chunk, rows)

    def uncertain_write(tensor, *args, **kwargs):
        result = addmm(tensor, *args, **kwargs)
        if len(calls) == 2:
            raise RuntimeError("CUBLAS_STATUS_ALLOC_FAILED")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(task, "borrow_materialized_chunk_fp32", fail)
        if failure == "write":
            patch.setattr(torch.Tensor, "addmm_", uncertain_write)
        with pytest.raises(RuntimeError):
            task.add_batch(second.as_subclass(_CudaTensor), None)
    assert len(calls) == (3 if failure == "cpu_continuation" else 2)
    assert task.nsamples == 12
    for operation in (lambda: task.add_batch(second, None), lambda: task.finalize_hessian(CPU),
                      lambda: task._captured_hessian_diagonal(CPU),
                      lambda: task.snapshot_hessian(CPU)):
        with pytest.raises(RuntimeError, match="create a new capture"):
            operation()


def test_cpu_retry_keeps_capture_source_key(monkeypatch):
    task = _task(None)
    first, _ = _batches()
    _simulate_cuda(task, monkeypatch)
    compute = task.compute_hessian_xtx

    def fail(matrix, **kwargs):
        if matrix.device == CUDA:
            raise torch.OutOfMemoryError("injected before GEMM")
        return compute(matrix, **kwargs)

    monkeypatch.setattr(task, "compute_hessian_xtx", fail)
    count, product, key = task.process_batch(first.as_subclass(_CudaTensor))
    assert count == len(first)
    assert product.device == CPU
    assert key == CUDA


def test_default_unchunked_prewrite_oom_retains_cpu_fallback(monkeypatch):
    task = _task(None)
    first, second = _batches()
    task.add_batch(first, None)
    task._device_hessian_partials[CUDA] = task._device_hessian_partials.pop(CPU).as_subclass(_CudaTensor)
    task._device_sample_counts = {CUDA: 12}
    _simulate_cuda(task, monkeypatch)
    compute = task.compute_hessian_xtx
    attempts = []

    def fail(matrix, **kwargs):
        attempts.append(matrix.device)
        if matrix.device == CUDA:
            raise torch.OutOfMemoryError("injected before GEMM")
        return compute(matrix, **kwargs)

    monkeypatch.setattr(task, "compute_hessian_xtx", fail)
    task.add_batch(second.as_subclass(_CudaTensor), None)
    assert attempts == [CUDA, CPU]
    rows = torch.cat((first, second))
    assert task.nsamples == len(rows)
    torch.testing.assert_close(task.finalize_hessian(CPU).double(), rows.double().T @ rows.double() * (2 / len(rows)),
                               rtol=2e-6, atol=2e-4)


@pytest.mark.parametrize("chunk_size", [None, 4])
def test_uncertain_write_invalidates_shared_capture(monkeypatch, chunk_size):
    task, follower = _task(chunk_size), _task(chunk_size)
    follower.share_hessian_state_from(task)
    first, second = _batches()
    task.add_batch(first, None)
    addmm = torch.Tensor.addmm_

    def fail(tensor, *args, **kwargs):
        addmm(tensor, *args, **kwargs)
        raise torch.OutOfMemoryError("injected after write")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "addmm_", fail)
        with pytest.raises(RuntimeError):
            task.add_batch(second, None)
    assert task.nsamples == follower.nsamples == 12
    with pytest.raises(RuntimeError, match="create a new capture"):
        follower.finalize_hessian(CPU)
    with pytest.raises(RuntimeError, match="create a new capture"):
        follower.snapshot_hessian(CPU)


def test_first_batch_product_failure_retries_the_whole_batch(monkeypatch):
    """No earlier rows are at risk, so the discarded sum must not end the capture."""
    task = _task()
    batches = _batches()
    weights = torch.tensor([0., 1., 4.] * 4)
    addmm = torch.Tensor.addmm_
    products = []

    def fail(tensor, *args, **kwargs):
        products.append(tensor.shape)
        addmm(tensor, *args, **kwargs)
        if len(products) == 2:
            raise RuntimeError("CUBLAS_STATUS_ALLOC_FAILED")
        return tensor

    with monkeypatch.context() as patch:
        # Report a CUDA capture source so an allocation failure is recoverable.
        patch.setattr(gptq_module, "get_device", lambda tensor: CUDA)
        patch.setattr(torch.cuda, "is_available", lambda: False)
        patch.setattr(torch.Tensor, "addmm_", fail)
        task.add_batch(batches[0], None, row_weights=weights)
    task.add_batch(batches[1], None, row_weights=weights)
    assert len(products) == 5
    assert task.nsamples == 24
    rows = torch.cat(batches).double() * weights.double().sqrt().repeat(2).unsqueeze(1)
    torch.testing.assert_close(task.finalize_hessian(CPU).double(), rows.T @ rows / 12, rtol=2e-6, atol=2e-4)


def test_rejected_weights_leave_the_capture_usable():
    task = _task()
    first, second = _batches()
    # The batch before the rejected one was itself added in place.
    task.add_batch(first, None)
    task.add_batch(first, None)
    with pytest.raises(ValueError, match="row_weights"):
        task.add_batch(second, None, row_weights=torch.ones(3))
    task.add_batch(second, None)
    rows = torch.cat((first, first, second)).double()
    torch.testing.assert_close(task.finalize_hessian(CPU).double(), rows.T @ rows / 18, rtol=2e-6, atol=2e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("chunk_size", [None, 4])
@pytest.mark.parametrize("live_partial", [False, True])
def test_cuda_refused_blas_workspace_continues_on_cpu(monkeypatch, chunk_size, live_partial):
    """Let the real allocator refuse the product's workspace after staging succeeded."""
    task = _task(chunk_size)
    first, second = _batches()
    batches = [first.cuda(), second.cuda()]
    if live_partial:
        task.add_batch(batches[0], None)
    addmm, mm = torch.Tensor.addmm_, torch.mm
    refused = []

    def watch(product):
        def run(*args, **kwargs):
            destination = kwargs.get("out", args[0])
            before = destination.cpu().clone()
            try:
                return product(*args, **kwargs)
            except torch.OutOfMemoryError:
                refused.append(torch.equal(destination.cpu(), before))
                raise
        return run

    # The workspace needs a new allocator segment; everything else here fits one small segment.
    small = torch.empty(1, device="cuda")
    torch.cuda.synchronize()
    release_workspace_cache()
    torch.cuda.empty_cache()
    device = small.device
    previous = torch.cuda.get_per_process_memory_fraction(device)
    limit = torch.cuda.memory_reserved(device) + (4 << 20)
    try:
        torch.cuda.set_per_process_memory_fraction(limit / torch.cuda.get_device_properties(device).total_memory, device)
        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "addmm_", watch(addmm))
            patch.setattr(torch, "mm", watch(mm))
            for batch in batches[int(live_partial):]:
                task.add_batch(batch, None)
    finally:
        torch.cuda.set_per_process_memory_fraction(previous, device)
    del small
    assert refused and (all(refused) or not live_partial)
    assert task.nsamples == 24
    rows = torch.cat((first, second)).double()
    torch.testing.assert_close(task.finalize_hessian(CPU).double(), rows.T @ rows / 12, rtol=2e-6, atol=2e-4)


@pytest.mark.parametrize("chunk_size", [None, 4])
@pytest.mark.parametrize("step,error", [
    ("_record_partial_ready", KeyboardInterrupt()), ("blas_exit", torch.OutOfMemoryError("after the product")),
])
def test_failure_after_the_product_refuses_reuse(monkeypatch, chunk_size, step, error):
    """Even an allocation failure must not replay rows that the sum already holds."""
    task = _task(chunk_size)
    first, second = _batches()
    task.add_batch(first, None)
    task._device_hessian_partials[CUDA] = task._device_hessian_partials.pop(CPU).as_subclass(_CudaTensor)
    task._device_sample_counts = {CUDA: 12}
    failures = []

    def fail(*args, **kwargs):
        # Fail once: a wrongly attempted retry would succeed and count the rows twice.
        if not failures:
            failures.append(step)
            raise error

    @contextlib.contextmanager
    def fail_on_exit(device):
        yield
        fail()

    with monkeypatch.context() as patch:
        _simulate_cuda(task, patch)
        if step == "blas_exit":
            patch.setattr(gptq_module, "quant_blas_backend", fail_on_exit)
        else:
            patch.setattr(task, step, fail)
        with pytest.raises(type(error)) as caught:
            task.add_batch(second.as_subclass(_CudaTensor), None)
    assert caught.value is error
    assert task.nsamples == 12
    for operation in (lambda: task.add_batch(second, None), lambda: task.finalize_hessian(CPU)):
        with pytest.raises(RuntimeError, match="create a new capture"):
            operation()


@pytest.mark.parametrize("batches_before", [0, 1])
def test_failure_after_merging_a_separate_product_refuses_reuse(monkeypatch, batches_before):
    task = _task()
    first, second = _batches()
    for _ in range(batches_before):
        task.add_batch(first, None)

    def fail(*args, **kwargs):
        raise RuntimeError("device lost")

    with monkeypatch.context() as patch:
        patch.setattr(task, "_prepare_inplace_partial", lambda *args, **kwargs: None)
        patch.setattr(task, "_record_partial_ready", fail)
        with pytest.raises(RuntimeError, match="device lost"):
            task.add_batch(second, None)
    assert task.nsamples == 12 * batches_before
    with pytest.raises(RuntimeError, match="create a new capture"):
        task.finalize_hessian(CPU)
