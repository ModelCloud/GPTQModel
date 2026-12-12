# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Fused Metal reductions for ``torch.linalg.vector_norm``.

A norm is memory bound: every element is read once and only a scalar per
output survives.  These kernels read the input straight into FP32 registers
and reduce inside the threadgroup, so nothing as large as ``x * x`` or
``|x| ** p`` is ever materialised.  One threadgroup owns one output element,
each thread strides over the reduction axis, and the per-thread partials are
combined by a shared-memory tree.  A full-tensor reduction (``dim=None`` or a
one-dimensional input) splits the flat array into fixed-size chunks, reduces
each chunk in its own threadgroup, and folds the chunk partials in a second,
tiny launch.

The reduction pattern (grid-stride loads, per-thread partials, tree reduction
in threadgroup memory) follows Mark Harris, *Optimizing Parallel Reduction in
CUDA*, NVIDIA Developer Technology:
https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf

Clean-room implementation from the described math; no third-party kernel code
is copied.

Performance envelope
--------------------
The Metal path is only advertised where it was measured to beat native
``torch.linalg.vector_norm`` on the MPS backend.  That is the *generic*
p-norm regime: ``ord`` a finite, non-zero real that is not ``1`` or ``2``
(``0.5``, ``1.5``, ``3``, ``-2``, ...), a tensor of at least
:data:`SUPPORTED_MIN_NUMEL` elements, and enough parallel work for the chosen
axis: a full reduction, a last-axis reduction with at least :data:`MIN_ROWS`
rows, or a non-last axis with an inner extent of at least
:data:`MIN_STRIDED_INNER` (see :func:`vector_norm_supported`).  For
``ord in {0, 1, 2, inf, -inf}`` and for small tensors torch's specialised
reductions are faster on this host, so the dispatcher falls back.  FP16/BF16
operands accumulate in FP32 and the result is written in the dtype torch
would return (``dtype`` overrides).
"""

from __future__ import annotations

import math
import sys
import threading
from typing import Optional

import torch

from ._bridge import kernel, metal_enabled, move_to_torch, mx, to_mx


#: Threads per reduction threadgroup.  A power of two keeps the tree reduction
#: a plain halving loop.
THREADS = 256

#: Threads per threadgroup for the last-axis (row) reduction.  Wider groups
#: give each row more in-flight ``float4`` loads, which is what the 8192-wide
#: benchmark row is limited by; the generic tree reduction still uses
#: :data:`THREADS` because the strided kernel is laid out for eight warps.
ROW_THREADS = 512

#: Threads per threadgroup for the vectorised FP32 p-norm row kernel.  Eight
#: warps leave room for four adjacent ``float4`` loads per thread per step
#: (64 contiguous bytes each) while keeping the block small enough that every
#: threadgroup issues its loads early; measured fastest of the row layouts on
#: the 8192-wide benchmark row.
ROW_VEC_THREADS = 256

#: Elements reduced per threadgroup by the full-tensor (two-stage) path.
CHUNK = 1 << 16

#: Shortest reduction length the row/strided kernels accept.
MIN_REDUCTION = 256

#: Smallest tensor the Metal path is advertised for.  Below this torch's
#: generic p-norm still wins on the host these kernels were tuned on.
SUPPORTED_MIN_NUMEL = 64 * 1024 * 1024

#: Fewest threadgroups the strided kernel needs to saturate the device.
MIN_STRIDED_GROUPS = 256

#: Narrowest inner extent (elements after the reduced axis) the strided kernel
#: was measured to win with.  Below it the launch is latency bound.
MIN_STRIDED_INNER = 8192

#: Fewest rows the row-per-threadgroup kernel needs to saturate the device.
MIN_ROWS = 256

#: Reduction modes shared with the Metal sources below.
_MODE_L2 = 0
_MODE_L1 = 1
_MODE_MAX = 2
_MODE_MIN = 3
_MODE_COUNT = 4
_MODE_P = 5

_TORCH_TO_MX = (
    {
        torch.float32: mx.float32,
        torch.float16: mx.float16,
        torch.bfloat16: mx.bfloat16,
    }
    if mx is not None
    else {}
)


# The per-element accumulation, shared verbatim by the row, strided and
# first-stage kernels.  ``idx`` is the flat element index expression.
_ACCUMULATE = r"""
            const float v = float(X[%(idx)s]);
            const float a = metal::fabs(v);
            if (MODE == 0) {
                acc += v * v;
            } else if (MODE == 1) {
                acc += a;
            } else if (MODE == 2) {
                acc = metal::fmax(acc, a);
            } else if (MODE == 3) {
                acc = metal::fmin(acc, a);
            } else if (MODE == 4) {
                acc += (v != 0.0f) ? 1.0f : 0.0f;
            } else {
                /* ``ord=3`` is the hot path; repeated multiply beats the
                   generic pow and the branch is warp-uniform. */
                acc += (p == 3.0f) ? a * a * a : metal::pow(a, p);
            }
"""

# The threadgroup tree reduction and final transform.  Max/min combine by
# comparison; everything else adds the partials.
_FINISH = r"""
    threadgroup float red[THREADS];
    red[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint span = uint(THREADS) >> 1; span > 0u; span >>= 1) {
        if (tid < span) {
            if (MODE == 2) {
                red[tid] = metal::fmax(red[tid], red[tid + span]);
            } else if (MODE == 3) {
                red[tid] = metal::fmin(red[tid], red[tid + span]);
            } else {
                red[tid] += red[tid + span];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float value = red[0];
        if (MODE == 0) {
            value = metal::sqrt(value);
        } else if (MODE == 5) {
            value = metal::pow(value, 1.0f / p);
        }
        %(store)s
    }
"""

#: One threadgroup per output element, reducing the *last* axis.  ``row`` is
#: the flat outer index, so each threadgroup's loads are contiguous.
_ROW_SOURCE = (
    r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.x;
    const ulong base = ulong(row) * ulong(K);
    const float p = P[0];
    float acc = (MODE == 2) ? 0.0f : ((MODE == 3) ? INFINITY : 0.0f);
    for (uint k = tid; k < uint(K); k += uint(THREADS)) {
"""
    + _ACCUMULATE % {"idx": "base + ulong(k)"}
    + r"""
    }
"""
    + _FINISH % {"store": "Out[row] = T(value);"}
)

#: FP32 ``ord=p`` row reduction with 128-bit loads and a two-level
#: (simdgroup then threadgroup) reduction.  Only instantiated for contiguous
#: last-axis reductions whose length is a multiple of four, which lets each
#: thread read ``float4`` values.  Four *adjacent* vectors are loaded per
#: thread per step: that is 64 contiguous bytes and four independent loads in
#: flight, so a warp covers a 2 KiB run and the memory pipeline stays full
#: with fewer threadgroups.  ``CUBIC`` selects the multiply form of ``|x|**3``
#: at compile time; every other exponent uses ``metal::pow``.
_ROW_VEC_SOURCE = r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.x;
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;
    const uint n4 = uint(K) / 4u;
    const uint base = row * n4;
    const device float4* X4 = reinterpret_cast<const device float4*>(X);
    const float p = P[0];
    float acc = 0.0f;
    for (uint k = tid * 4u; k < n4; k += uint(THREADS) * 4u) {
        #pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            const uint idx = k + u;
            if (idx < n4) {
                const float4 v = X4[base + idx];
                const float4 a = metal::fabs(v);
                if (CUBIC == 1) {
                    acc += a.x * a.x * a.x + a.y * a.y * a.y
                         + a.z * a.z * a.z + a.w * a.w * a.w;
                } else {
                    acc += metal::pow(a.x, p) + metal::pow(a.y, p)
                         + metal::pow(a.z, p) + metal::pow(a.w, p);
                }
            }
        }
    }
    acc = simd_sum(acc);
    threadgroup float warps[THREADS / 32];
    if (lane == 0u) {
        warps[warp] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float value = 0.0f;
        for (uint w = 0u; w < uint(THREADS) / 32u; ++w) {
            value += warps[w];
        }
        Out[row] = T(metal::pow(value, 1.0f / p));
    }
"""

#: One threadgroup per block of 32 outputs when the reduced axis is not the
#: last one.  Lane ``l`` owns output ``l`` of the block, so a load covers 32
#: consecutive ``inner`` elements; the eight warps split ``K`` and the first
#: warp folds their partials.
_STRIDED_SOURCE = (
    r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = tid & 31u;
    const uint group = tid >> 5u;
    const uint blocks = (uint(INNER) + 31u) / 32u;
    const uint task = threadgroup_position_in_grid.x;
    const uint outer = task / blocks;
    const uint block = task - outer * blocks;
    const uint col = block * 32u + lane;
    const float p = P[0];
    float acc = (MODE == 2) ? 0.0f : ((MODE == 3) ? INFINITY : 0.0f);
    if (col < uint(INNER)) {
        const ulong base = ulong(outer) * ulong(K) * ulong(INNER) + ulong(col);
        for (uint k = group; k < uint(K); k += 8u) {
"""
    + _ACCUMULATE % {"idx": "base + ulong(k) * ulong(INNER)"}
    + r"""
        }
    }
    threadgroup float part[THREADS];
    part[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float value = part[tid];
        for (uint g = 1u; g < 8u; ++g) {
            const float other = part[g * 32u + tid];
            if (MODE == 2) {
                value = metal::fmax(value, other);
            } else if (MODE == 3) {
                value = metal::fmin(value, other);
            } else {
                value += other;
            }
        }
        if (col < uint(INNER)) {
            if (MODE == 0) {
                value = metal::sqrt(value);
            } else if (MODE == 5) {
                value = metal::pow(value, 1.0f / p);
            }
            Out[ulong(outer) * ulong(INNER) + ulong(col)] = T(value);
        }
    }
"""
)

#: First stage of a full-tensor reduction: one threadgroup per ``CHUNK``
#: elements, writing FP32 partials.
_FULL_STAGE1_SOURCE = (
    r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint block = threadgroup_position_in_grid.x;
    const ulong start = ulong(block) * ulong(CHUNK);
    const ulong end = metal::min(start + ulong(CHUNK), ulong(N));
    const float p = P[0];
    float acc = (MODE == 2) ? 0.0f : ((MODE == 3) ? INFINITY : 0.0f);
    for (ulong i = start + ulong(tid); i < end; i += ulong(THREADS)) {
"""
    + _ACCUMULATE % {"idx": "i"}
    + r"""
    }
    threadgroup float red[THREADS];
    red[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint span = uint(THREADS) >> 1; span > 0u; span >>= 1) {
        if (tid < span) {
            if (MODE == 2) {
                red[tid] = metal::fmax(red[tid], red[tid + span]);
            } else if (MODE == 3) {
                red[tid] = metal::fmin(red[tid], red[tid + span]);
            } else {
                red[tid] += red[tid + span];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        Out[block] = red[0];
    }
"""
)

#: Second stage: fold the chunk partials (already ``|x|^p`` sums or extrema)
#: and apply the norm's outer transform.
_FULL_STAGE2_SOURCE = r"""
    const uint tid = thread_position_in_threadgroup.x;
    const float p = P[0];
    float acc = (MODE == 2) ? 0.0f : ((MODE == 3) ? INFINITY : 0.0f);
    for (uint i = tid; i < uint(N); i += uint(THREADS)) {
        const float v = float(X[i]);
        if (MODE == 2) {
            acc = metal::fmax(acc, v);
        } else if (MODE == 3) {
            acc = metal::fmin(acc, v);
        } else {
            acc += v;
        }
    }
    threadgroup float red[THREADS];
    red[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint span = uint(THREADS) >> 1; span > 0u; span >>= 1) {
        if (tid < span) {
            if (MODE == 2) {
                red[tid] = metal::fmax(red[tid], red[tid + span]);
            } else if (MODE == 3) {
                red[tid] = metal::fmin(red[tid], red[tid + span]);
            } else {
                red[tid] += red[tid + span];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float value = red[0];
        if (MODE == 0) {
            value = metal::sqrt(value);
        } else if (MODE == 5) {
            value = metal::pow(value, 1.0f / p);
        }
        Out[0] = T(value);
    }
"""


def _row_kernel():
    return kernel("vector_norm_row_v2", ["X", "P"], ["Out"], _ROW_SOURCE)


_ROW_VEC_LOCK = threading.Lock()
_ROW_VEC_KERNEL = None
#: ``p`` is a kernel argument, not a template value, so one tiny immutable
#: array per distinct exponent can be shared by every call.
_EXPONENT_CACHE: dict[float, object] = {}


def _exponent(p: float):
    cached = _EXPONENT_CACHE.get(p)
    if cached is None:
        cached = mx.array([p], dtype=mx.float32)
        _EXPONENT_CACHE[p] = cached
    return cached


def _row_vec_kernel():
    """Return the cached FP32 vectorised row kernel.

    Built directly instead of through :func:`_bridge.kernel` so it can request
    Metal's ``fast`` math mode (the reduction itself is exact enough: FP32
    accumulation plus a single multiply or ``pow`` per element).  The source is
    fixed, so one compiled kernel per process is enough; the lock mirrors the
    bridge's compile serialisation.
    """

    global _ROW_VEC_KERNEL
    if _ROW_VEC_KERNEL is not None:
        return _ROW_VEC_KERNEL
    with _ROW_VEC_LOCK:
        if _ROW_VEC_KERNEL is None:
            import hashlib

            digest = hashlib.sha256(_ROW_VEC_SOURCE.encode("utf-8")).hexdigest()[:16]
            _ROW_VEC_KERNEL = mx.fast.metal_kernel(
                name=f"gptqmodel_torch_linalg_vector_norm_row_vec_{digest}",
                input_names=["X", "P"],
                output_names=["Out"],
                source=_ROW_VEC_SOURCE,
                compile_options={"math_mode": "fast"},
                ensure_row_contiguous=False,
            )
    return _ROW_VEC_KERNEL


def _strided_kernel():
    return kernel("vector_norm_strided_v2", ["X", "P"], ["Out"], _STRIDED_SOURCE)


def _full_stage1_kernel():
    return kernel("vector_norm_full1_v2", ["X", "P"], ["Out"], _FULL_STAGE1_SOURCE)


def _full_stage2_kernel():
    return kernel("vector_norm_full2_v2", ["X", "P"], ["Out"], _FULL_STAGE2_SOURCE)


def _normalise_dim(dim, ndim: int) -> Optional[int]:
    """Return a non-negative single axis, or ``None`` for ``dim is None``."""

    if dim is None:
        return None
    if isinstance(dim, bool) or not isinstance(dim, int):
        return None
    if dim < 0:
        dim += ndim
    if dim < 0 or dim >= ndim:
        return None
    return dim


def _mode_of(ord) -> Optional[int]:
    """Map a torch norm order to a kernel mode, or ``None`` if unsupported."""

    if isinstance(ord, bool) or not isinstance(ord, (int, float)):
        return None
    value = float(ord)
    if math.isnan(value):
        return None
    if value == 0.0:
        return _MODE_COUNT
    if value == 2.0:
        return _MODE_L2
    if value == 1.0:
        return _MODE_L1
    if value == math.inf:
        return _MODE_MAX
    if value == -math.inf:
        return _MODE_MIN
    return _MODE_P


def _reduction_shape(x: torch.Tensor, axis: Optional[int]):
    """Split ``x`` into ``(outer, reduction length, inner)``."""

    if axis is None:
        return 1, x.numel(), 1
    outer = 1
    for size in x.shape[:axis]:
        outer *= size
    inner = 1
    for size in x.shape[axis + 1:]:
        inner *= size
    return outer, x.shape[axis], inner


def _p_norm_regime(x: torch.Tensor, ord, dim) -> bool:
    """Whether the call lands in the measured generic-p-norm winning regime."""

    if _mode_of(ord) != _MODE_P:
        return False
    if x.numel() < SUPPORTED_MIN_NUMEL:
        return False
    axis = _normalise_dim(dim, x.dim())
    if dim is not None and axis is None:
        return False
    outer, length, inner = _reduction_shape(x, axis)
    if length < MIN_REDUCTION:
        return False
    if axis is None or (outer == 1 and inner == 1):
        # Two-stage full reduction: parallelism comes from the chunk count.
        return (x.numel() + CHUNK - 1) // CHUNK >= 2
    if inner == 1:
        return outer >= MIN_ROWS
    return (
        inner >= MIN_STRIDED_INNER
        and outer * ((inner + 31) // 32) >= MIN_STRIDED_GROUPS
    )


def _publish() -> None:
    """Keep the package-level lazy export pointing at the callables.

    ``gptqmodel_torch.linalg.__getattr__`` imports the submodule and then looks
    the name up on it.  When the op and its module share a name, Python's
    import machinery has already bound the *module* on the package by then, so
    ``getattr(package, "vector_norm")`` would hand back the module.  Rebind the
    two public callables on first use; harmless once the package is fixed.
    """

    package = sys.modules.get(__package__)
    if package is not None:
        package.__dict__["vector_norm"] = vector_norm
        package.__dict__["vector_norm_supported"] = vector_norm_supported


def vector_norm_supported(
    x: torch.Tensor,
    ord: float = 2,
    dim=None,
    dtype: Optional[torch.dtype] = None,
) -> bool:
    """Whether :func:`vector_norm` has a measured-winning Metal kernel here.

    Cheap by construction: shape, dtype, device and order checks only.  The
    predicate never compiles a kernel and never synchronises.

    Only the generic p-norm regime is advertised, because on this host torch's
    specialised ``0/1/2/±inf`` reductions are faster.  Within it the call must
    be a full reduction (``dim=None``), a last-axis reduction with at least
    :data:`MIN_ROWS` rows, or a non-last axis whose inner extent is at least
    :data:`MIN_STRIDED_INNER`.  The kernel itself is exercised by the parity
    tests through the internal entry point.
    """

    _publish()
    if not metal_enabled() or not isinstance(x, torch.Tensor):
        return False
    if x.device.type != "mps" or x.dtype not in _TORCH_TO_MX:
        return False
    if x.dim() == 0 or not x.is_contiguous():
        return False
    if dtype is not None and dtype not in _TORCH_TO_MX:
        return False
    # torch requires the requested dtype to be at least as wide as the input
    # (``float16 -> bfloat16`` and ``float32 -> float16`` both raise).
    if dtype is not None and torch.promote_types(x.dtype, dtype) != dtype:
        return False
    return _p_norm_regime(x, ord, dim)


def _vector_norm_metal(
    x: torch.Tensor,
    ord: float,
    dim,
    keepdim: bool,
    dtype: Optional[torch.dtype],
) -> torch.Tensor:
    """Run the kernel without the envelope check (used by the parity tests)."""

    axis = _normalise_dim(dim, x.dim())
    outer, length, inner = _reduction_shape(x, axis)
    mode = _mode_of(ord)
    if mode is None:
        raise ValueError(f"unsupported norm order {ord!r}")
    out_dtype = dtype if dtype is not None else x.dtype
    p = float(ord) if mode == _MODE_P else 0.0
    mx_dtype = _TORCH_TO_MX[out_dtype]

    source = to_mx(x)
    exponent = _exponent(p)
    template = [
        ("MODE", int(mode)),
        ("THREADS", int(THREADS)),
        ("T", mx_dtype),
    ]
    if axis is None or (outer == 1 and inner == 1):
        total = x.numel()
        blocks = (total + CHUNK - 1) // CHUNK
        partials = _full_stage1_kernel()(
            inputs=[source, exponent],
            template=template + [("N", int(total)), ("CHUNK", int(CHUNK))],
            grid=(blocks * THREADS, 1, 1),
            threadgroup=(THREADS, 1, 1),
            output_shapes=[(blocks,)],
            output_dtypes=[mx.float32],
        )[0]
        output = _full_stage2_kernel()(
            inputs=[partials, exponent],
            template=template + [("N", int(blocks))],
            grid=(THREADS, 1, 1),
            threadgroup=(THREADS, 1, 1),
            output_shapes=[(1,)],
            output_dtypes=[mx_dtype],
        )[0]
    elif inner == 1:
        if (
            mode == _MODE_P
            and x.dtype is torch.float32
            and length % 4 == 0
        ):
            output = _row_vec_kernel()(
                inputs=[source, exponent],
                template=[
                    ("THREADS", int(ROW_VEC_THREADS)),
                    ("T", mx_dtype),
                    ("K", int(length)),
                    ("CUBIC", 1 if p == 3.0 else 0),
                ],
                grid=(outer * ROW_VEC_THREADS, 1, 1),
                threadgroup=(ROW_VEC_THREADS, 1, 1),
                output_shapes=[(outer,)],
                output_dtypes=[mx_dtype],
            )[0]
        else:
            output = _row_kernel()(
                inputs=[source, exponent],
                template=[
                    ("MODE", int(mode)),
                    ("THREADS", int(ROW_THREADS)),
                    ("T", mx_dtype),
                    ("K", int(length)),
                ],
                grid=(outer * ROW_THREADS, 1, 1),
                threadgroup=(ROW_THREADS, 1, 1),
                output_shapes=[(outer,)],
                output_dtypes=[mx_dtype],
            )[0]
    else:
        blocks = (inner + 31) // 32
        output = _strided_kernel()(
            inputs=[source, exponent],
            template=template
            + [("K", int(length)), ("INNER", int(inner))],
            grid=(outer * blocks * THREADS, 1, 1),
            threadgroup=(THREADS, 1, 1),
            output_shapes=[(outer, inner)],
            output_dtypes=[mx_dtype],
        )[0]

    mx.eval(output)
    result = move_to_torch(output)
    if result.device != x.device or result.dtype != out_dtype:
        result = result.to(device=x.device, dtype=out_dtype)
    if axis is None:
        return result.reshape((1,) * x.dim()) if keepdim else result.reshape(())
    if keepdim:
        shape = list(x.shape)
        shape[axis] = 1
        return result.reshape(shape)
    return result.reshape(
        [size for index, size in enumerate(x.shape) if index != axis]
    )


def vector_norm(
    x: torch.Tensor,
    ord: float = 2,
    dim=None,
    keepdim: bool = False,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """``torch.linalg.vector_norm`` computed by a fused Metal reduction.

    The kernel implements ``ord in {0, 1, 2, inf, -inf}`` and any finite real
    ``p`` (``(sum |x|**p) ** (1/p)``), but the public entry point only accepts
    the measured-winning envelope described by :func:`vector_norm_supported`
    and raises ``ValueError`` elsewhere so callers fall back to torch.

    FP16/BF16 inputs accumulate in FP32; the result keeps the caller's device
    and torch's output dtype rules (``dtype`` overrides).
    """

    _publish()
    if not vector_norm_supported(x, ord=ord, dim=dim, dtype=dtype):
        raise ValueError(
            "vector_norm Metal kernel does not support this call: it is validated "
            f"for generic p-norms on contiguous MPS tensors of at least "
            f"{SUPPORTED_MIN_NUMEL} elements, dim=None or one integer axis, with "
            "enough parallel work for that axis"
        )
    return _vector_norm_metal(x, ord, dim, keepdim, dtype)


__all__ = [
    "CHUNK",
    "MIN_REDUCTION",
    "MIN_ROWS",
    "MIN_STRIDED_GROUPS",
    "MIN_STRIDED_INNER",
    "ROW_THREADS",
    "ROW_VEC_THREADS",
    "SUPPORTED_MIN_NUMEL",
    "THREADS",
    "vector_norm",
    "vector_norm_supported",
]
