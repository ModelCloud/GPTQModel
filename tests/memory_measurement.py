# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Shared accelerator peak-memory measurements for regression tests.

The tests separate the peak of the algorithm under test from the transient
workspace of the same-shape base operator.  CUDA and ROCm differ by an order of
magnitude in that workspace, so a single absolute budget cannot describe both.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from typing import Any, Callable, Sequence

import torch


MIB = 1 << 20


def _iter_tensors(value: Any):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _iter_tensors(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_tensors(item)
    elif is_dataclass(value):
        for field in fields(value):
            yield from _iter_tensors(getattr(value, field.name))


def tensor_bytes(value: Any, *, device: torch.device | None = None) -> int:
    """Return the unique storage bytes retained by tensors in ``value``."""
    seen: set[tuple[torch.device, int]] = set()
    total = 0
    for tensor in _iter_tensors(value):
        if device is not None and tensor.device != device:
            continue
        storage = tensor.untyped_storage()
        key = (tensor.device, storage.data_ptr())
        if not storage.nbytes() or key in seen:
            continue
        seen.add(key)
        total += storage.nbytes()
    return total


def _device(device: str | torch.device) -> torch.device:
    resolved = torch.device(device)
    if resolved.type != "cuda":
        raise ValueError("accelerator peak-memory measurement requires a CUDA or ROCm device")
    if resolved.index is None:
        resolved = torch.device("cuda", torch.cuda.current_device())
    return resolved


def _measure_once(action: Callable[[], Any], device: torch.device) -> tuple[int, Any]:
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    result = action()
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - baseline
    return peak, result


def _trial_action(
    action: Callable[[], Any] | None,
    setup: Callable[[], Callable[[], Any]] | None,
) -> Callable[[], Any]:
    if setup is not None:
        return setup()
    if action is None:
        raise ValueError("measure_peak_memory requires an action or a setup callable")
    return action


@dataclass(frozen=True)
class PeakMemoryReport:
    """Separated peak-memory measurements for one accelerator call."""

    cold_peak_bytes: int
    steady_peak_bytes: int
    baseline_operator_bytes: int
    returned_bytes: int

    @property
    def scratch_bytes(self) -> int:
        """Steady peak above the base-operator workspace and returned tensors."""
        return max(
            0,
            self.steady_peak_bytes
            - self.baseline_operator_bytes
            - self.returned_bytes,
        )

    def assert_within(
        self,
        scratch_allowance_bytes: int,
        *,
        label: str,
        include_returned: bool = True,
    ) -> None:
        limit = self.baseline_operator_bytes + scratch_allowance_bytes
        if include_returned:
            limit += self.returned_bytes
        assert self.steady_peak_bytes <= limit, (
            f"{label}: steady peak {self.steady_peak_bytes / MIB:.2f} MiB exceeds "
            f"{limit / MIB:.2f} MiB (baseline {self.baseline_operator_bytes / MIB:.2f} MiB, "
            f"returned {self.returned_bytes / MIB:.2f} MiB, scratch allowance "
            f"{scratch_allowance_bytes / MIB:.2f} MiB; cold peak "
            f"{self.cold_peak_bytes / MIB:.2f} MiB)"
        )


def measure_peak_memory(
    action: Callable[[], Any] | None = None,
    *,
    setup: Callable[[], Callable[[], Any]] | None = None,
    validate: Callable[[Any], None] | None = None,
    baseline_operator: Callable[[], Any] | None = None,
    baseline_setup: Callable[[], Callable[[], Any]] | None = None,
    baseline_matmul_shapes: Sequence[
        tuple[tuple[int, int], tuple[int, int], torch.dtype]
    ]
    | None = None,
    warmup: int = 0,
    device: str | torch.device = "cuda",
) -> PeakMemoryReport:
    """Measure cold, steady, base-operator and returned-tensor memory.

    ``setup`` builds fresh state and returns the measured action; allocations
    performed by ``setup`` are excluded from the measured window.  ``warmup``
    runs that many extra trials between the cold and steady measurements.
    Return tensors allocated by the action when their storage should count
    toward the returned-tensor allowance. Use ``include_returned=False`` if the
    action returns preallocated inputs.

    The baseline operator (or action from ``baseline_setup``) uses preallocated
    inputs. It runs the same cold and warmup trials before measurement, with
    fresh setup state for each trial. It may preallocate its output or return
    the newly allocated output so its bytes can be excluded from the workspace.
    When matmul baselines are also supplied, the largest workspace is used.
    """
    resolved = _device(device)
    if baseline_operator is not None and baseline_setup is not None:
        raise ValueError("pass only one of baseline_operator or baseline_setup")

    cold_peak, cold_result = _measure_once(_trial_action(action, setup), resolved)
    if validate is not None:
        validate(cold_result)
    del cold_result

    for _ in range(warmup):
        _trial_action(action, setup)()

    steady_peak, steady_result = _measure_once(_trial_action(action, setup), resolved)
    returned = tensor_bytes(steady_result, device=resolved)
    if validate is not None:
        validate(steady_result)
    del steady_result

    baseline = 0
    if baseline_operator is not None or baseline_setup is not None:
        for _ in range(1 + warmup):
            _trial_action(baseline_operator, baseline_setup)()
        peak, result = _measure_once(_trial_action(baseline_operator, baseline_setup), resolved)
        baseline = max(0, peak - tensor_bytes(result, device=resolved))
        del result
    for shape_a, shape_b, dtype in baseline_matmul_shapes or ():
        baseline = max(
            baseline,
            matmul_workspace_bytes(shape_a, shape_b, dtype=dtype, device=resolved),
        )

    return PeakMemoryReport(
        cold_peak_bytes=cold_peak,
        steady_peak_bytes=steady_peak,
        baseline_operator_bytes=baseline,
        returned_bytes=returned,
    )


def matmul_workspace_bytes(
    shape_a: tuple[int, int],
    shape_b: tuple[int, int],
    *,
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cuda",
) -> int:
    """Measure the steady workspace of ``mm(a, b, out=c)`` with preallocated tensors."""
    resolved = _device(device)
    a = torch.zeros(shape_a, dtype=dtype, device=resolved)
    b = torch.zeros(shape_b, dtype=dtype, device=resolved)
    out = torch.empty((shape_a[0], shape_b[1]), dtype=dtype, device=resolved)

    def action() -> None:
        torch.mm(a, b, out=out)

    action()
    torch.cuda.synchronize(resolved)
    peak, result = _measure_once(action, resolved)
    del result
    return peak
