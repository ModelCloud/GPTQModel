# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Fused NF12/NF28 decode plus vector norm.

``vector_norm`` reads the packed stream directly, decodes each eight-value
group inside a Metal kernel, and reduces the requested ``|x| ** ord`` powers
without writing a dense matrix to global memory.  NF12 is decoded to FP32 for
the reduction and rounded once to BF16 on output; NF28 is reduced in FP32.

Apple Metal has no FP64 arithmetic.  NF57 therefore uses the exact CPU
fallback (``gptqmodel_nfx.decode`` + ``torch.linalg.vector_norm``) and is not
claimed as a fused GPU path.

Importing this module does not import MLX.  If MLX or its Metal backend is
unavailable, every format falls back to the reference Torch codec path.
"""

from __future__ import annotations

import threading
import weakref
from functools import lru_cache

import torch

from gptqmodel_nfx._mlx_bridge import to_mx, to_torch
from gptqmodel_torch.mlx_bridge import move_to_torch


_GROUP = 8
_THREADS = 256
#: Warps (32 lanes) per threadgroup; each warp reduces one matrix row with a
#: single ``simd_sum`` instead of an eight-step threadgroup tree.  This keeps
#: the per-row cost at one shuffle reduction and removes the barrier chain
#: that dominated the old one-row-per-threadgroup kernel.
_ROWS_PER_TG = _THREADS // 32
_NF28_GROUP_BYTES = 28
_NF57_GROUP_BYTES = 57
_NF12_GROUP_BYTES = 12


def _dtype_name(dtype: torch.dtype) -> str:
    if dtype == torch.bfloat16:
        return "nf12"
    if dtype == torch.float32:
        return "nf28"
    if dtype == torch.float64:
        return "nf57"
    raise TypeError(
        "NFX vector_norm covers bfloat16 (NF12), float32 (NF28) and "
        f"float64 (NF57), got {dtype}"
    )


def _group_bytes(dtype: torch.dtype) -> int:
    return {
        torch.bfloat16: _NF12_GROUP_BYTES,
        torch.float32: _NF28_GROUP_BYTES,
        torch.float64: _NF57_GROUP_BYTES,
    }[dtype]


def _max_exp_base(dtype: torch.dtype) -> int:
    if dtype == torch.bfloat16:
        from gptqmodel_nfx.nf12 import codec

        return codec.MAX_EXP_BASE
    from gptqmodel_nfx import nf28, nf57

    return (nf28.SPEC if dtype == torch.float32 else nf57.SPEC).max_exp_base


def _check_shape(dtype: torch.dtype, n: int, k: int) -> None:
    if dtype == torch.bfloat16:
        from gptqmodel_nfx.nf12 import codec

        codec.check_shape(n, k)
    else:
        from gptqmodel_nfx import nf28, nf57
        from gptqmodel_nfx.core import check_shape

        check_shape(nf28.SPEC if dtype == torch.float32 else nf57.SPEC, n, k)


def _resolve_shape(
    packed: torch.Tensor,
    dtype: torch.dtype,
    n: int | None,
    k: int | None,
) -> tuple[int, int]:
    if not torch.is_tensor(packed) or packed.dtype != torch.uint8:
        raise TypeError("packed must be a uint8 Torch tensor")
    if packed.dim() != 2:
        raise ValueError(f"packed must be 2-D, got shape {tuple(packed.shape)}")
    group_bytes = _group_bytes(dtype)
    width = int(packed.shape[1])
    if width % group_bytes:
        raise ValueError(
            f"packed row width {width} is not a multiple of the {group_bytes}-byte group"
        )
    n_inferred = int(packed.shape[0])
    k_inferred = width // group_bytes * _GROUP
    if n is not None and int(n) != n_inferred:
        raise ValueError(f"n={n} does not match packed.shape[0]={n_inferred}")
    if k is not None and int(k) != k_inferred:
        raise ValueError(f"k={k} does not match the packed row width ({k_inferred})")
    _check_shape(dtype, n_inferred, k_inferred)
    return n_inferred, k_inferred


def _check_escapes(escapes: torch.Tensor, dtype: torch.dtype) -> None:
    if not torch.is_tensor(escapes):
        raise TypeError("escapes must be a Torch tensor")
    if escapes.dim() != 2 or escapes.shape[1] != _GROUP:
        raise TypeError(f"escapes must be [E, {_GROUP}], got {tuple(escapes.shape)}")
    expected = {
        torch.bfloat16: torch.int16,
        torch.float32: torch.int32,
        torch.float64: torch.int64,
    }[dtype]
    if escapes.dtype != expected:
        raise TypeError(f"escapes for {dtype} must be {expected}, got {escapes.dtype}")


#: Escape-index validation is a full pass over the packed buffer, so it is
#: memoized per live packed tensor. The key carries the tensor's address, size,
#: dtype and mutation counter; the stored weakref proves the entry still
#: belongs to the same object, so an address reused after a free cannot hit.
_VALIDATED: dict = {}
_VALIDATED_LOCK = threading.Lock()


def _validation_key(packed, escapes, dtype):
    return (
        packed.data_ptr(),
        packed.numel(),
        packed.dtype,
        packed._version,
        escapes.data_ptr(),
        int(escapes.shape[0]),
        dtype,
    )


def _check_escape_indices(
    packed: torch.Tensor, escapes: torch.Tensor, dtype: torch.dtype
) -> None:
    """Reject corrupt escape indexes before a kernel reads out of bounds."""

    # No early return for an empty table: a corrupt group can zero its meta
    # plane and claim to be escaped, which would index an empty table.
    key = _validation_key(packed, escapes, dtype)
    with _VALIDATED_LOCK:
        ref = _VALIDATED.get(key)
        if ref is not None and ref() is packed:
            return
    _scan_escape_indices(packed, escapes, dtype)
    with _VALIDATED_LOCK:
        if len(_VALIDATED) > 128:
            _VALIDATED.clear()
        _VALIDATED[key] = weakref.ref(packed)


def _scan_escape_indices(
    packed: torch.Tensor, escapes: torch.Tensor, dtype: torch.dtype
) -> None:
    """One vectorized pass: the slow part, run at most once per tensor."""

    limit = int(escapes.shape[0])
    if dtype == torch.bfloat16:
        super_atom = packed.reshape(-1, 3, 512)
        meta = super_atom[:, 0].reshape(-1, 32, 4, 4).permute(0, 2, 1, 3).reshape(-1, 4)
        escaped = (meta == 0).all(1)
        low = (
            super_atom[:, 1:]
            .reshape(-1, 2, 32, 2, 8)
            .permute(0, 1, 3, 2, 4)
            .reshape(-1, 8)
        )
        index = (
            low[:, 0].to(torch.int64)
            | (low[:, 1].to(torch.int64) << 8)
            | (low[:, 2].to(torch.int64) << 16)
            | (low[:, 3].to(torch.int64) << 24)
        )
        if bool(((index >= limit) & escaped).any()):
            raise ValueError("escape index out of range")
        return

    group_bytes = _group_bytes(dtype)
    rows = packed.reshape(-1, group_bytes)
    meta_bytes = _GROUP * (1 + 4) // 8
    index_bytes = rows[:, meta_bytes : meta_bytes + 4].to(torch.int64)
    index = (
        index_bytes[:, 0]
        | (index_bytes[:, 1] << 8)
        | (index_bytes[:, 2] << 16)
        | (index_bytes[:, 3] << 24)
    )
    escaped = (rows[:, :meta_bytes] == 0).all(1)
    if bool(((index >= limit) & escaped).any()):
        raise ValueError("escape index out of range")


def _validate(ord, dim, keepdim) -> None:
    if ord not in (2, 3):
        raise ValueError(f"fused NFX vector_norm supports ord=2 or ord=3, got {ord!r}")
    if dim not in (None, -1, 1):
        raise ValueError(f"fused NFX vector_norm supports dim=None, -1 or 1, got {dim!r}")
    if not isinstance(keepdim, bool):
        raise TypeError(f"keepdim must be bool, got {type(keepdim).__name__}")


@lru_cache(maxsize=1)
def _load_mlx():
    """Return ``mlx.core`` when its Metal backend is usable, else ``None``."""

    try:
        import mlx.core as mx

        if not mx.metal.is_available():
            return None
        mx.default_device()
    except Exception:
        return None
    return mx


def _nf28_source(ord: int, root: bool = False) -> str:
    power = "x * x" if ord == 2 else "fabs(x) * x * x"
    if root:
        finish = (
            "if (lane == 0u && row < N) out[row] = sqrt(total);"
            if ord == 2
            else "if (lane == 0u && row < N) out[row] = pow(total, 1.0f / 3.0f);"
        )
    else:
        finish = "if (lane == 0u && row < N) out[row] = total;"
    return f"""
uint tg = threadgroup_position_in_grid.x;
uint tid = thread_position_in_threadgroup.x;
uint K = (uint)dims[1];
uint N = (uint)dims[0];
uint groups_per_row = K / 8u;
uint base = (uint)exp_base[0];
uint r = tid >> 5;
uint lane = tid & 31u;
uint row = tg * {_ROWS_PER_TG}u + r;

float acc = 0.0f;
if (row < N) {{
  for (uint g = lane; g < groups_per_row; g += 32u) {{
    device const uchar* p = packed + ((ulong)row * groups_per_row + g) * 28ul;
    float v[8];
    if (!nfx28_words(p, base, v)) {{
      uint idx = nfx28_escape_index(p);
      for (uint i = 0; i < 8; ++i) v[i] = as_type<float>(escapes[(ulong)idx * 8ul + i]);
    }}
    for (uint i = 0; i < 8; ++i) {{
      float x = v[i];
      acc = fma({power}, 1.0f, acc);
    }}
  }}
}}
float total = simd_sum(acc);
{finish}
"""


def _nf12_source(ord: int, root: bool = False) -> str:
    power = "v * v" if ord == 2 else "fabs(v) * v * v"
    if root:
        finish = (
            "if (lane32 == 0u && row < N) out[row] = sqrt(total);"
            if ord == 2
            else "if (lane32 == 0u && row < N) out[row] = pow(total, 1.0f / 3.0f);"
        )
    else:
        finish = "if (lane32 == 0u && row < N) out[row] = total;"
    return f"""
uint tg = threadgroup_position_in_grid.x;
uint tid = thread_position_in_threadgroup.x;
uint K = (uint)dims[1];
uint N = (uint)dims[0];
uint kb_count = K / 64u;
uint groups_per_row = kb_count * 16u;
uint r = tid >> 5;
uint lane32 = tid & 31u;
uint row = tg * {_ROWS_PER_TG}u + r;
uint nb = row >> 4;
uint rh = (row >> 3) & 1u;
uint g = row & 7u;
uint base = (uint)exp_base[0];

float acc = 0.0f;
if (row < N) {{
  for (uint q = lane32; q < groups_per_row; q += 32u) {{
    uint kb = q >> 4;
    uint rem = q & 15u;
    uint j = rem >> 2;
    uint t = rem & 3u;
    uint lane = 4u * g + t;
    ulong sbase = ((ulong)nb * kb_count + kb) * 1536ul;
    ulong mbase = sbase + lane * 16ul + j * 4ul;
    ulong lbase = sbase + 512ul + (j >> 1) * 512ul + lane * 16ul + (j & 1u) * 8ul;
    uint m0 = packed[mbase + 0ul];
    uint m1 = packed[mbase + 1ul];
    uint m2 = packed[mbase + 2ul];
    uint m3 = packed[mbase + 3ul];
    bool escaped = ((m0 | m1 | m2 | m3) == 0u);
    if (escaped) {{
      uint idx = (uint)packed[lbase] | ((uint)packed[lbase + 1ul] << 8)
               | ((uint)packed[lbase + 2ul] << 16) | ((uint)packed[lbase + 3ul] << 24);
      for (uint ch = 0; ch < 2u; ++ch) {{
        for (uint p = 0; p < 2u; ++p) {{
          uint bits = (uint)escapes[(ulong)idx * 8ul + 4ul * ch + 2ul * rh + p];
          float v = as_type<float>(bits << 16);
          acc = fma({power}, 1.0f, acc);
        }}
      }}
    }} else {{
      uint mb[2];
      mb[0] = (rh == 0u) ? m0 : m1;
      mb[1] = (rh == 0u) ? m2 : m3;
      for (uint ch = 0; ch < 2u; ++ch) {{
        uint m = mb[ch];
        for (uint p = 0; p < 2u; ++p) {{
          uint sign = (p == 0u) ? (m >> 7) : ((m >> 6) & 1u);
          uint off = (p == 0u) ? (m & 7u) : ((m >> 3) & 7u);
          uint high = (sign << 7) + base + off;
          uint low = (uint)packed[lbase + ch * 4ul + 2ul * rh + p];
          float v = as_type<float>(((high << 8) | low) << 16);
          acc = fma({power}, 1.0f, acc);
        }}
      }}
    }}
  }}
}}
float total = simd_sum(acc);
{finish}
"""


@lru_cache(maxsize=8)
def _nf28_kernel(ord: int, root: bool):
    import mlx.core as mx

    from gptqmodel_nfx.mlx import _HEADER

    return mx.fast.metal_kernel(
        name=f"gptqmodel_nf28_norm_p{ord}{'_root' if root else ''}",
        input_names=["packed", "escapes", "exp_base", "dims"],
        output_names=["out"],
        header=_HEADER,
        source=_nf28_source(ord, root),
        compile_options={"math_mode": "safe"},
    )


@lru_cache(maxsize=8)
def _nf12_kernel(ord: int, root: bool):
    import mlx.core as mx

    from gptqmodel_nfx.mlx import _HEADER

    return mx.fast.metal_kernel(
        name=f"gptqmodel_nf12_norm_p{ord}{'_root' if root else ''}",
        input_names=["packed", "escapes", "exp_base", "dims"],
        output_names=["out"],
        header=_HEADER,
        source=_nf12_source(ord, root),
        compile_options={"math_mode": "safe"},
    )


def _mlx_vector_norm(
    packed: torch.Tensor,
    escapes: torch.Tensor,
    exp_base: int,
    dtype: torch.dtype,
    ord: int,
    dim: int | None,
    keepdim: bool,
    n: int,
    k: int,
) -> torch.Tensor:
    mx = _load_mlx()
    assert mx is not None

    # ``dim is None`` needs the raw sum of powers so the single global root can
    # run after ``mx.sum``; a per-row reduction can fold the root into the
    # kernel and save one dispatch.
    root = dim is not None
    kernel = _nf12_kernel(ord, root) if dtype == torch.bfloat16 else _nf28_kernel(ord, root)

    # Keep both operands on their own device. DLPack hands MLX a view of the
    # unified-memory buffer the caller already owns; a host round trip would
    # move the whole packed matrix to the CPU and back on every call, which
    # costs more than the kernel (235 MB at 8192 rows).
    packed_mx = to_mx(packed)
    escapes_mx = to_mx(escapes)

    out = kernel(
        inputs=[
            packed_mx,
            escapes_mx,
            mx.array([exp_base], dtype=mx.int32),
            mx.array([n, k], dtype=mx.int32),
        ],
        output_shapes=[(n,)],
        output_dtypes=[mx.float32],
        grid=(((n + _ROWS_PER_TG - 1) // _ROWS_PER_TG) * _THREADS, 1, 1),
        threadgroup=(_THREADS, 1, 1),
    )[0]

    if dim is None:
        total = mx.sum(out)
        value = mx.sqrt(total) if ord == 2 else mx.power(total, 1.0 / 3.0)
        tensor = _result_to_torch(value, packed, dtype)
        if keepdim:
            tensor = tensor.reshape(1, 1)
    else:
        value = out
        tensor = _result_to_torch(value, packed, dtype)
        if keepdim:
            tensor = tensor.unsqueeze(-1)
    return tensor


def _result_to_torch(value, packed: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Move the reduced result to the caller's device without a host round trip.

    A Metal destination keeps MLX's unified-memory buffer as a zero-copy
    DLPack view.  ``copy_to_torch`` would materialise a host copy and then
    copy it back to MPS, which on a small ``(n,)`` result costs more than the
    reduction itself and was hiding the kernel's real speedup.
    """

    device = packed.device
    if device.type == "mps":
        return move_to_torch(value, device=device, dtype=dtype)
    return to_torch(value, device=device, dtype=dtype)


def _torch_fallback(
    packed: torch.Tensor,
    escapes: torch.Tensor,
    exp_base: int,
    dtype: torch.dtype,
    ord: int,
    dim: int | None,
    keepdim: bool,
    n: int,
    k: int,
) -> torch.Tensor:
    device = packed.device
    if dtype == torch.bfloat16:
        from gptqmodel_nfx.nf12 import codec

        weight = codec.decode(
            packed.detach().cpu(),
            escapes.detach().cpu(),
            int(exp_base),
            n=n,
            k=k,
        )
    else:
        from gptqmodel_nfx import decode

        weight = decode(
            packed.detach().cpu(),
            escapes.detach().cpu(),
            int(exp_base),
            dtype,
            n=n,
            k=k,
        )
    result = torch.linalg.vector_norm(weight, ord=ord, dim=dim, keepdim=keepdim)
    return result.to(device)


def vector_norm(
    packed: torch.Tensor,
    escapes: torch.Tensor,
    exp_base: int,
    dtype: torch.dtype,
    *,
    ord: int = 2,
    dim: int | None = None,
    keepdim: bool = False,
    n: int | None = None,
    k: int | None = None,
) -> torch.Tensor:
    """Decode an NFX matrix in-kernel and return its vector norm.

    ``packed`` is the canonical codec stream for ``dtype``: NF12 (``uint8``,
    BF16), NF28 (``uint8``, FP32) or NF57 (``uint8``, FP64).  ``dim=-1`` (or
    ``1``) reduces each row of the 2-D matrix; ``dim=None`` reduces the whole
    matrix.  ``ord`` is 2 or 3.

    NF12 decodes each BF16 value to FP32 for the reduction and rounds the
    result once to BF16.  NF28 reduces in FP32.  NF57 has no Metal FP64
    arithmetic and uses the exact CPU ``decode`` + ``torch.linalg.vector_norm``
    fallback.  The same fallback is used for every format when MLX/Metal is
    absent.
    """

    _validate(ord, dim, keepdim)
    _dtype_name(dtype)
    n_resolved, k_resolved = _resolve_shape(packed, dtype, n, k)
    _check_escapes(escapes, dtype)
    max_base = _max_exp_base(dtype)
    if not isinstance(exp_base, int) or not 0 <= exp_base <= max_base:
        raise ValueError(f"exp_base must be an int in [0, {max_base}], got {exp_base!r}")
    _check_escape_indices(packed, escapes, dtype)

    if dtype == torch.float64 or _load_mlx() is None:
        return _torch_fallback(
            packed,
            escapes,
            exp_base,
            dtype,
            ord,
            dim,
            keepdim,
            n_resolved,
            k_resolved,
        )
    return _mlx_vector_norm(
        packed,
        escapes,
        exp_base,
        dtype,
        ord,
        dim,
        keepdim,
        n_resolved,
        k_resolved,
    )


__all__ = ["vector_norm"]
