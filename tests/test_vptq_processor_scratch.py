# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""VPTQ processor scratch bounds for EoRA staging and pack payloads.

The processor must not widen both weight operands before the EoRA difference
and must not copy the full reconstructed weight into the host pack payload
while the live module already owns that matrix.
"""

from __future__ import annotations

import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.vptq_processor import VPTQProcessor
from gptqmodel.quantization.config import CalibrationConfig, VPTQConfig
from gptqmodel.quantization.vptq import VPTQ, VPTQQuantResult


def _iter_tensors(value):
    if torch.is_tensor(value):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_tensors(item)


class FullSizeAllocationCounter(TorchDispatchMode):
    """Count live full-size tensors of one dtype allocated inside the block."""

    def __init__(self, numel, dtype):
        super().__init__()
        self.numel = numel
        self.dtype = dtype
        self.max_live = 0
        self.total = 0
        self._live = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        for tensor in _iter_tensors(output):
            if (
                tensor.dtype == self.dtype
                and tensor.numel() == self.numel
                and tensor._base is None
                and tensor.untyped_storage().nbytes()
                == self.numel * tensor.element_size()
            ):
                if id(tensor) not in self._live:
                    self.total += 1
                    self._live[id(tensor)] = weakref.ref(tensor)
        for key, ref in list(self._live.items()):
            if ref() is None:
                del self._live[key]
        self.max_live = max(self.max_live, len(self._live))
        return output


class _FakeTask:
    nsamples = 4

    def __init__(self, result):
        self._result = result

    def quantize(self):
        return self._result, 0.1, 0.2

    def free(self):
        pass


def _processor_and_named(rows=192, columns=256, dtype=torch.float16):
    linear = torch.nn.Linear(columns, rows, bias=False, dtype=dtype)
    named = NamedModule(linear, name="proj", full_name="layer.0.proj", layer_index=0)
    processor = VPTQProcessor(
        tokenizer=None, qcfg=VPTQConfig(), calibration=CalibrationConfig()
    )
    processor.draw_progress = lambda *args, **kwargs: None
    processor.record_stat_row = lambda *args, **kwargs: None
    return processor, named


def _fake_result(weight, *, centroids=None):
    return VPTQQuantResult(
        centroids={1: torch.zeros(2, 4, dtype=torch.float16)}
        if centroids is None
        else centroids,
        indices={1: torch.zeros(1, 2, dtype=torch.int32)},
        res_centroids={},
        res_indices={},
        quantized_weight=weight,
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_vptq_processor_diff_uses_one_fp32_plane(dtype):
    """The EoRA diff must keep one FP32 plane, not two widened operands plus result."""

    processor, named = _processor_and_named(dtype=dtype)
    processor.calculate_w_wq_diff = True
    original = named.weight.detach().clone()
    source = named.weight.data
    reconstructed = (original.float() * 0.75).to(dtype)
    processor.tasks = {"proj": _FakeTask(_fake_result(reconstructed))}

    counter = FullSizeAllocationCounter(reconstructed.numel(), torch.float32)
    with counter:
        processor.process(named)

    expected = original.float() - reconstructed.float()
    assert torch.equal(named.state["w_wq_diff"], expected)
    assert named.state["w_wq_diff"].dtype is torch.float32
    assert torch.equal(source, original), "the EoRA diff mutated the live weight storage"
    assert counter.max_live == 1, (
        f"peak live FP32 full-size planes was {counter.max_live}; "
        "the diff must not stage two extra FP32 operands"
    )
    assert torch.equal(named.state["wq"], reconstructed)
    assert torch.equal(named.weight.data, reconstructed)


def test_vptq_processor_diff_does_not_mutate_fp32_weight():
    """An FP32 source must be copied before the in-place subtraction."""

    processor, named = _processor_and_named(dtype=torch.float32)
    processor.calculate_w_wq_diff = True
    original = named.weight.detach().clone()
    source = named.weight.data
    reconstructed = (original.float() * 0.75).to(torch.float32)
    processor.tasks = {"proj": _FakeTask(_fake_result(reconstructed))}

    processor.process(named)

    assert torch.equal(named.state["w_wq_diff"], original.float() - reconstructed.float())
    assert torch.equal(source, original)
    assert torch.equal(named.weight.data, reconstructed)


@pytest.mark.parametrize("calculate_diff", [False, True])
def test_vptq_processor_does_not_stage_dense_quantized_weight(calculate_diff):
    """The pack payload keeps codebooks, not a second full reconstructed weight."""

    processor, named = _processor_and_named()
    processor.calculate_w_wq_diff = calculate_diff
    original = named.weight.detach().clone()
    reconstructed = (original.float() * 0.5).to(original.dtype)
    centroids = {1: torch.arange(8, dtype=torch.float16).reshape(2, 4)}
    indices = {1: torch.tensor([[7, 3]], dtype=torch.int32)}
    result = VPTQQuantResult(
        centroids={1: centroids[1].clone()},
        indices={1: indices[1].clone()},
        res_centroids={},
        res_indices={},
        quantized_weight=reconstructed,
    )
    processor.tasks = {"proj": _FakeTask(result)}

    processor.process(named)

    staged = named.state["vptq_result"]
    assert staged.quantized_weight is None
    assert staged.centroids[1].device.type == "cpu"
    assert torch.equal(staged.centroids[1], centroids[1])
    assert torch.equal(staged.indices[1], indices[1])
    assert torch.equal(named.weight.data, reconstructed)


def test_vptq_processor_rejects_non_finite_weight_before_state():
    """A non-finite reconstruction fails before it reaches the pack payload."""

    processor, named = _processor_and_named()
    original = named.weight.detach().clone()
    bad = original.clone()
    bad[0, 0] = float("inf")
    processor.tasks = {"proj": _FakeTask(_fake_result(bad))}

    with pytest.raises(ValueError, match="non-finite"):
        processor.process(named)

    assert "vptq_result" not in named.state
    assert "w_wq_diff" not in named.state
    assert torch.equal(named.weight.data, original)


def test_vptq_solver_bounds_hessian_finite_checks(monkeypatch):
    """Check the final chunk for non-finite values without a full Hessian mask."""
    width = 3072
    solver = VPTQ(torch.nn.Linear(width, 16))
    hessian = torch.eye(width, dtype=torch.float64)
    hessian[-1, -1] = torch.nan
    isfinite = torch.isfinite

    def bounded_isfinite(tensor):
        assert tensor.numel() <= 1 << 23
        return isfinite(tensor)

    monkeypatch.setattr(torch, "isfinite", bounded_isfinite)
    with pytest.raises(ValueError, match="Hessian contains non-finite"):
        solver.quantize_weight(solver.layer.weight, hessian)
    assert not solver._hessian_is_usable(hessian)
    hessian[-1, -1] = 1
    assert solver._hessian_is_usable(hessian)
