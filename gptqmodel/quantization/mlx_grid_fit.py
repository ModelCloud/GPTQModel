# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Fuse a weight group's grid fit into one Metal dispatch.

``Quantizer.find_params`` fits one ``(scale, zero, code_lo, code_hi)`` per row
from a group of weights. On MPS that costs about twenty small kernel launches
over a few thousand elements, so a 4096-wide module pays the dispatch latency
32 times and the fit ends up roughly a fifth of the whole block pass.

Every one of those ops is elementwise or a row reduction, so the whole fit is
one thread per row here. Arithmetic follows ``find_params`` operation for
operation in FP32 -- including ``_affine_scale``'s overflow guard,
``_floor_scale_for_storage`` and ``_finite_code_bounds`` -- so the four outputs
are bit-identical to the torch path.
"""

from __future__ import annotations

from functools import lru_cache


try:  # CPU-only hosts must still import the quantization pipeline.
    import mlx.core as mx
except ImportError:  # pragma: no cover - non-Apple installs
    mx = None


#: Below this many elements the dispatch overhead is not worth the hand-off.
MIN_ELEMENTS = 256 * 1024

#: Env switch to force the torch fit (``1`` disables the kernel).
DISABLE_ENV = "GPTQMODEL_DISABLE_MLX_GRID_FIT"

_SOURCE = r"""
    uint row = thread_position_in_grid.x;
    uint base = row * G;
    // Fold the ``min(x, 0)`` / ``max(x, 0)`` clamp into the reduction: min and
    // max are exact, so their order does not matter.
    float lo = 0.0f;
    float hi = 0.0f;
    bool nan_seen = false;
    for (uint k = 0; k < G; ++k) {
        float v = x[base + k];
        if (v != v) nan_seen = true;
        lo = metal::min(lo, v);
        hi = metal::max(hi, v);
    }
    // ``aminmax`` propagates NaN and ``metal::min/max`` do not, so put it back
    // before any arithmetic and let the rest follow torch's rounding.
    if (nan_seen) { lo = NAN; hi = NAN; }
    if (SYM) { hi = metal::max(metal::abs(lo), hi); lo = -hi; }
    bool both_zero = SYM ? (hi == 0.0f) : (lo == 0.0f && hi == 0.0f);
    if (both_zero) { lo = lo - 1.0f; hi = hi + 1.0f; }

    // _affine_scale, including the guard for a span that overflows to inf.
    float s;
    if (GROUPWISE) {
        s = hi / float(MAXQ);
    } else {
        float span = hi - lo;
        bool wide = metal::isfinite(hi) && metal::isfinite(lo) && metal::isinf(span);
        s = wide ? (hi / float(MAXQ) - lo / float(MAXQ)) : (span / float(MAXQ));
    }
    // _floor_scale_for_storage
    if (s >= 0.0f && s < scale_min[row]) s = scale_min[row];
    float z;
    if (GROUPWISE) z = 0.0f;
    else if (SYM) z = float((MAXQ + 1) / 2);
    else z = metal::rint(-lo / s);

    // _finite_code_bounds
    float clo = 0.0f;
    float chi = float(MAXQ);
    if (HAS_LIMIT) {
        float lim = value_limit[row];
        bool usable = metal::isfinite(s) && (s > 0.0f) && metal::isfinite(lim) && (lim >= 0.0f);
        float safe_s = usable ? s : 1.0f;
        float safe_l = usable ? lim : 0.0f;
        float steps = metal::floor(safe_l / safe_s);
        if (safe_s * steps > safe_l) steps = steps - 1.0f;
        steps = usable ? metal::max(steps, 0.0f) : float(MAXQ);
        float tlo = GROUPWISE ? -steps : (z - steps);
        float thi = GROUPWISE ? steps : (z + steps);
        float lmin = GROUPWISE ? -float(MAXQ) : 0.0f;
        // Ternary clamps: ``metal::clamp`` drops NaN, ``torch.clamp`` keeps it.
        clo = tlo < lmin ? lmin : (tlo > float(MAXQ) ? float(MAXQ) : tlo);
        chi = thi < 0.0f ? 0.0f : (thi > float(MAXQ) ? float(MAXQ) : thi);
        clo = clo < chi ? clo : chi;
    }
    scale[row] = s;
    zero[row] = z;
    code_lo[row] = clo;
    code_hi[row] = chi;
"""


def grid_fit_available() -> bool:
    """Whether this host can run the fused grid fit."""

    if mx is None:
        return False
    import torch

    if not torch.backends.mps.is_available():
        return False
    from ..utils.env import env_flag

    return not env_flag(DISABLE_ENV, "0")


@lru_cache(maxsize=32)
def _kernel(group: int):
    if mx is None:  # pragma: no cover - non-Apple installs
        raise RuntimeError("mlx.core is not installed")
    return mx.fast.metal_kernel(
        name="gptqmodel_grid_fit",
        input_names=["x", "scale_min", "value_limit"],
        output_names=["scale", "zero", "code_lo", "code_hi"],
        source=_SOURCE,
    )


#: ``(value, rows, dtype, device)`` -> materialized row vector.
#:
#: ``torch.as_tensor(1e-8, device="mps")`` costs ~0.2 ms on its own, which is
#: more than the whole kernel: it is a host-to-device scalar transfer, and the
#: fit runs once per group. The bound and the floor are constant per module, so
#: the row vectors are built once with ``torch.full`` and reused.
_SCALAR_ROWS = {}


def _per_row(value, rows: int, like):
    """Broadcast a scalar or ``[rows]`` value to a contiguous row vector."""

    import torch

    if torch.is_tensor(value):
        tensor = value.to(device=like.device, dtype=like.dtype).reshape(-1)
        if tensor.numel() == 1:
            tensor = tensor.reshape(1).expand(rows)
        elif tensor.numel() != rows:
            raise ValueError("grid fit inputs must hold one value per row")
        return tensor.contiguous()

    key = (float(value), rows, like.dtype, str(like.device))
    cached = _SCALAR_ROWS.get(key)
    if cached is None:
        cached = torch.full(
            (rows,), float(value), dtype=like.dtype, device=like.device
        )
        if len(_SCALAR_ROWS) >= 64:
            _SCALAR_ROWS.clear()
        _SCALAR_ROWS[key] = cached
    return cached


def fit_grid_mlx(
    x,
    *,
    scale_min,
    value_limit,
    maxq: int,
    sym: bool,
    groupwise: bool,
):
    """Fit one row grid per row of ``x`` on Metal.

    ``x`` is the ``[rows, group]`` FP32 group, ``scale_min`` and
    ``value_limit`` are scalars or ``[rows]`` vectors. Returns
    ``(scale, zero, code_lo, code_hi)`` as ``[rows, 1]`` tensors on ``x``'s
    device; ``code_lo``/``code_hi`` are ``None`` when ``value_limit`` is
    ``None``, matching :func:`~gptqmodel.quantization.quantizer._finite_code_bounds`.
    """

    import torch

    if mx is None:
        raise RuntimeError("mlx.core is not installed")
    if x.dim() != 2:
        raise ValueError("x must be rank-2")
    rows, group = x.shape
    if not rows or not group:
        raise ValueError("x must be nonempty")

    has_limit = value_limit is not None
    scale_min_rows = _per_row(scale_min, rows, x)
    limit_rows = (
        _per_row(value_limit, rows, x) if has_limit else x.new_zeros(rows)
    )
    # ``contiguous()`` may enqueue a copy, so the flush comes after it; the
    # prepared tensors stay in scope until the kernel has been evaluated.
    prepared = [t.detach().contiguous() for t in (x, scale_min_rows, limit_rows)]
    if x.device.type == "mps":
        torch.mps.synchronize()
    from gptqmodel_torch.linalg._bridge import to_mx as _to_mx

    arrays = [_to_mx(t) for t in prepared]

    kernel = _kernel(group)
    outputs = kernel(
        inputs=arrays,
        template=[
            ("G", group),
            ("MAXQ", int(maxq)),
            ("SYM", int(bool(sym))),
            ("GROUPWISE", int(bool(groupwise))),
            ("HAS_LIMIT", int(has_limit)),
        ],
        grid=(rows, 1, 1),
        threadgroup=(min(rows, 256), 1, 1),
        output_shapes=[(rows, 1)] * 4,
        output_dtypes=[mx.float32] * 4,
    )
    # ``mx.eval`` blocks until the outputs are materialized, so no separate
    # queue flush is needed before torch reads the buffers.
    mx.eval(*outputs)
    from gptqmodel_torch.linalg._bridge import array_to_torch

    scale, zero, code_lo, code_hi = (
        array_to_torch(array, device=x.device, dtype=x.dtype) for array in outputs
    )
    if not has_limit:
        return scale, zero, None, None
    return scale, zero, code_lo, code_hi


__all__ = [
    "DISABLE_ENV",
    "MIN_ELEMENTS",
    "fit_grid_mlx",
    "grid_fit_available",
]
