# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Consumers must observe a pending partial before copying or adding it."""

from types import SimpleNamespace

import pytest
import torch

from gptqmodel.quantization import gptq as gptq_module
from gptqmodel.quantization.config import GPTQConfig, HessianConfig
from gptqmodel.quantization.gptq import GPTQ
from gptqmodel.utils.load_policy import PlacementConfig


CPU = torch.device("cpu")
COLUMNS = 64


def _task():
    return GPTQ(
        torch.nn.Linear(COLUMNS, 32, bias=False),
        GPTQConfig(placement=PlacementConfig(device="cpu"), group_size=32, hessian=HessianConfig(chunk_size=4)),
    )


class _PendingWrite:
    def __init__(self, partial, value):
        self.partial = partial
        self.value = value
        self.waits = 0

    def synchronize(self):
        self.waits += 1
        self.partial.copy_(self.value)


def test_cpu_capture_waits_without_requesting_a_cuda_stream(monkeypatch):
    task = _task()
    matrix = torch.randint(-2, 3, (12, COLUMNS), generator=torch.Generator().manual_seed(1)).float()
    task.add_batch(matrix, None)
    partial = task._device_hessian_partials[CPU]
    expected = partial.clone()
    partial.zero_()
    event = _PendingWrite(partial, expected)
    task._device_hessian_partial_ready[CPU] = event

    def no_cuda_stream(*args):
        pytest.fail("CPU reader requested a CUDA stream")

    monkeypatch.setattr(torch.cuda, "current_stream", no_cuda_stream)
    task.add_batch(matrix, None)

    assert event.waits == 1
    assert task.nsamples == 24
    assert torch.equal(partial, 2 * expected)


@pytest.mark.parametrize("in_place", [True, False])
def test_partial_write_is_visible_before_the_move(monkeypatch, in_place):
    class RemotePartial(torch.Tensor):
        @property
        def device(self):
            return torch.device("cuda:0")

    task = _task()
    generator = torch.Generator().manual_seed(2)
    first, second = [torch.randint(-2, 3, (12, COLUMNS), generator=generator).float() for _ in range(2)]
    task.add_batch(first, None)
    expected = task._device_hessian_partials[CPU].clone()
    partial = torch.zeros_like(expected).as_subclass(RemotePartial)
    task._device_hessian_partials[CPU] = partial
    event = _PendingWrite(partial, expected)
    task._device_hessian_partial_ready[CPU] = event
    moved = []

    def move(tensor, device, **kwargs):
        assert tensor is partial
        assert device == CPU
        snapshot = tensor.as_subclass(torch.Tensor).clone()
        moved.append(snapshot.clone())
        return snapshot

    # The stand-in completes the pending write only when the consumer waits;
    # copying the zero-filled tensor before that wait loses the first batch.
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(wait_event=lambda e: e.synchronize()))
    monkeypatch.setattr(gptq_module, "safe_move_to", move)
    if not in_place:
        monkeypatch.setattr(task, "_prepare_inplace_partial", lambda *args, **kwargs: None)
    task.add_batch(second, None)

    assert event.waits == 1
    assert len(moved) == 1
    assert torch.equal(moved[0], expected)
    assert task.nsamples == 24
    assert torch.equal(task._device_hessian_partials[CPU], expected + second.T @ second)


def test_cuda_reader_waits_on_its_own_stream(monkeypatch):
    task = _task()
    producer, consumer = torch.device("cuda:0"), torch.device("cuda:1")
    event = object()
    task._device_hessian_partial_ready[producer] = event
    waits = []
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda device: SimpleNamespace(wait_event=lambda e: waits.append((device, e))),
    )

    task._wait_partial_ready(producer, on=consumer)

    assert waits == [(consumer, event)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_stream_capture_and_cpu_retry_keep_all_rows(monkeypatch):
    task = _task()
    generator = torch.Generator().manual_seed(3)
    batches = [torch.randn(12, COLUMNS, generator=generator) for _ in range(8)]
    streams = [torch.cuda.Stream() for _ in range(2)]
    borrow = task.borrow_materialized_chunk_fp32
    chunks = []

    def fail(chunk, rows):
        if chunk.device.type == "cuda":
            chunks.append(rows)
            if len(chunks) == 2:
                raise torch.OutOfMemoryError("injected")
        return borrow(chunk, rows)

    for index, batch in enumerate(batches):
        with torch.cuda.stream(streams[index % 2]):
            with monkeypatch.context() as patch:
                if index == 1:
                    patch.setattr(task, "borrow_materialized_chunk_fp32", fail)
                task.add_batch(batch.cuda(), None)
    actual = task.finalize_hessian(CPU).double()
    rows = torch.cat(batches).double()
    expected = (rows.T @ rows) * (2.0 / len(rows))
    assert chunks == [4, 4]
    assert task.nsamples == 96
    assert torch.isfinite(actual).all()
    assert float(torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected)) < 1e-6
