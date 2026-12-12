# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Pick between dense torch and fused NFX-packed kernels per shape.

NF28 stores FP32 at 28 bits and NF12 stores BF16 at 12 bits, so a packed
operand is 12.5% / 25% smaller than the dense one. That only becomes wall-clock
time once the op is bandwidth bound: below the crossover the fixed dispatch
cost dominates and the packed path is *slower*, because it pays the same
launch latency and then spends ALU unpacking bits. On an M5 Ultra the
crossover for `vector_norm` sits near 512 MiB dense, and the packed path wins
about 10% above it.

The crossover is a property of the host, not of the format, so it is measured
rather than assumed. :func:`auto_vector_norm` times both paths the first time
it sees a shape, records the winner, and follows it on every later call. A
shape below :data:`MIN_AUTOTUNE_BYTES` is never packed: it cannot reach the
roofline, so the measurement would only add latency.

Nothing here encodes a dense tensor on its own. Packing costs a full pass over
the data, which is more than the op saves, so a caller must already hold the
packed stream (a checkpoint weight, a cached Hessian) for the fused path to
pay. :func:`auto_vector_norm` therefore takes ``packed`` as an optional
pre-existing encoding.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import torch


#: Smallest dense operand where the fused path can plausibly win. Below this
#: the op is dispatch-latency bound and packing only adds work.
MIN_AUTOTUNE_BYTES = 64 << 20

#: A recorded winner is followed when it wins by more than this. The decision
#: is made once per shape and then reused, so the gate only has to exceed the
#: measurement noise (best-of-N timing), not to protect against flapping; 0.5%
#: keeps a genuine sub-1% win instead of discarding it.
MARGIN = 0.005


@dataclass(frozen=True)
class Decision:
    """The measured cost of both paths for one ``(n, k, dtype)`` shape."""

    dense_ms: float
    packed_ms: float
    dense_bytes: int
    packed_bytes: int

    @property
    def speedup(self) -> float:
        return self.dense_ms / self.packed_ms if self.packed_ms else float("inf")

    @property
    def packed_wins(self) -> bool:
        """Whether packed is faster by more than :data:`MARGIN`."""

        return self.packed_ms * (1.0 + MARGIN) < self.dense_ms


_DECISIONS: dict[tuple[int, int, torch.dtype], Decision] = {}
_LOCK = threading.Lock()


def reset() -> None:
    """Forget every recorded decision (tests, benchmarks, config changes)."""

    with _LOCK:
        _DECISIONS.clear()


def record(n: int, k: int, dtype: torch.dtype, dense_ms: float, packed_ms: float) -> Decision:
    """Store the measured cost of both paths for ``(n, k, dtype)``."""

    decision = Decision(
        dense_ms=float(dense_ms),
        packed_ms=float(packed_ms),
        dense_bytes=_dense_bytes(n, k, dtype),
        packed_bytes=_packed_bytes(n, k, dtype),
    )
    with _LOCK:
        _DECISIONS[(int(n), int(k), dtype)] = decision
    return decision


def decision(n: int, k: int, dtype: torch.dtype) -> Decision | None:
    """Return the recorded decision for ``(n, k, dtype)``, or ``None``."""

    with _LOCK:
        return _DECISIONS.get((int(n), int(k), dtype))


def should_pack(n: int, k: int, dtype: torch.dtype) -> bool:
    """Whether a recorded measurement says the packed path wins this shape.

    Returns ``False`` for an unmeasured shape and for any shape below
    :data:`MIN_AUTOTUNE_BYTES`, so a caller that has not measured anything
    keeps the dense path.
    """

    if _dense_bytes(n, k, dtype) < MIN_AUTOTUNE_BYTES:
        return False
    found = decision(n, k, dtype)
    return found is not None and found.packed_wins


#: Element size and NFX group size per supported dtype.
_LAYOUT = {
    torch.bfloat16: (2, 12),
    torch.float32: (4, 28),
    torch.float64: (8, 57),
}


def _dense_bytes(n: int, k: int, dtype: torch.dtype) -> int:
    layout = _LAYOUT.get(dtype)
    return 0 if layout is None else int(n) * int(k) * layout[0]


def _packed_bytes(n: int, k: int, dtype: torch.dtype) -> int:
    """Packed payload size for an ``n x k`` matrix, ignoring the escape table."""

    layout = _LAYOUT.get(dtype)
    return 0 if layout is None else int(n) * (int(k) // 8) * layout[1]


def _time(fn, *, warmup: int = 3, repeats: int = 5) -> float:
    """Shortest wall time in milliseconds over synchronised runs."""

    for _ in range(warmup):
        fn()
    torch.mps.synchronize()
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        torch.mps.synchronize()
        best = min(best, time.perf_counter() - start)
    return best * 1e3


def auto_vector_norm(
    tensor: torch.Tensor,
    *,
    packed=None,
    ord: int = 2,
    dim: int | None = -1,
    keepdim: bool = False,
) -> torch.Tensor:
    """``torch.linalg.vector_norm``, using the fused packed kernel when it wins.

    ``packed`` is an optional ``(packed, escapes, exp_base)`` triple for
    ``tensor``. When it is absent, or the shape has not reached
    :data:`MIN_AUTOTUNE_BYTES`, the dense torch call is used directly.

    The first call for a shape times both paths and records the winner; every
    later call follows the record without measuring. Both paths are exact, so
    which one runs never changes the result beyond the kernel's own FP32
    reduction order.
    """

    from gptqmodel_nfx import fused_norm

    def dense():
        return torch.linalg.vector_norm(tensor, ord=ord, dim=dim, keepdim=keepdim)

    if packed is None or tensor.dim() != 2:
        return dense()
    if not torch.backends.mps.is_available():
        return dense()

    n, k = int(tensor.shape[0]), int(tensor.shape[1])
    if _dense_bytes(n, k, tensor.dtype) < MIN_AUTOTUNE_BYTES:
        return dense()

    packed_data, escapes, base = packed

    def fused():
        return fused_norm.vector_norm(
            packed_data, escapes, base, tensor.dtype, ord=ord, dim=dim, keepdim=keepdim
        )

    found = decision(n, k, tensor.dtype)
    if found is not None:
        return fused() if found.packed_wins else dense()

    # First sight of this shape: measure both, keep the winner's result.
    dense_result = dense()
    packed_result = fused()
    dense_ms = _time(dense)
    packed_ms = _time(fused)
    winner = record(n, k, tensor.dtype, dense_ms, packed_ms)
    return packed_result if winner.packed_wins else dense_result


__all__ = [
    "MARGIN",
    "MIN_AUTOTUNE_BYTES",
    "Decision",
    "auto_vector_norm",
    "decision",
    "record",
    "reset",
    "should_pack",
]
