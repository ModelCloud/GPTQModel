# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Traceable GPTQ projection group. Every checkpoint operand is an explicit input."""

import ctypes
import functools
from dataclasses import dataclass
from pathlib import Path

import torch

from ._packed_cuda import driver


@dataclass(frozen=True, slots=True)
class StripeTraits:
    """Each warp reduces one output row after the shared K reduction."""

    warps_per_block: int
    min_input_width: int

    @property
    def max_rows(self):
        return self.warps_per_block

    @property
    def threads(self):
        return 32 * self.warps_per_block


STRIPE_TRAITS = StripeTraits(warps_per_block=8, min_input_width=512)


_MAX_TILE_BYTES = 128 << 20
_SOURCE = Path(__file__).resolve().parents[3] / "gptqmodel_ext/gptq_block/projection.cu"
_TYPES = ((ctypes.c_void_p,) * 5 + (ctypes.c_int,) * 5) * 3 + (ctypes.c_void_p,) * 2 + (ctypes.c_int,) * 3


@functools.cache
def _kernel(device, dtype, scale_dtype, route, rows=1):
    from gptqmodel_torch._nvrtc import compile_cuda

    major, minor = torch.cuda.get_device_capability(device)
    symbol = "int4" if route in ("small", "mma") else route
    return compile_cuda(_SOURCE, f"cutlass_project_{symbol}".encode(), [
        f"-arch=sm_{major}{minor}", f"-DBF16={int(dtype == torch.bfloat16)}", f"-DSMALL={int(route == 'small')}",
        f"-DSTRIPE_WARPS={STRIPE_TRAITS.warps_per_block}", f"-DSTRIPE_ROWS={rows}", f"-DSCALE_BF16={int(scale_dtype == torch.bfloat16)}",
    ])


class _Unavailable(Exception):
    """The installed SDK cannot launch a bias epilogue for this layout."""


class _BlasLt:
    """One device-local SDK handle. All launch descriptors are invocation-local."""

    def __init__(self):
        # Match the CUDA major already loaded by the framework.
        self.lib = ctypes.CDLL("libcublasLt.so." + torch.version.cuda.split(".")[0])
        self.handle = ctypes.c_void_p()
        self._check(self.lib.cublasLtCreate(ctypes.byref(self.handle)))

    def __del__(self):
        if getattr(self, "handle", None):
            self.lib.cublasLtDestroy(self.handle)

    @staticmethod
    def _check(status):
        if status in (3, 15):  # CUBLAS_STATUS_ALLOC_FAILED / NOT_SUPPORTED
            raise _Unavailable
        if status:
            raise RuntimeError(f"INT4 projection cuBLASLt status {status}")

    def project(self, x, weight, bias, out, offset, width, m, n, k, stream):
        lib = self.lib
        dtype = 2 if x.dtype == torch.float16 else 14  # CUDA_R_16F / CUDA_R_16BF
        ptr = ctypes.c_void_p
        desc, a, b, d = ptr(), ptr(), ptr(), ptr()
        try:
            # Column-major W^T @ X^T, FP32 compute and scale. Each output
            # column is one token; broadcast the width-element bias over M.
            # CUBLAS_COMPUTE_32F, CUDA_R_32F. No reduced-precision split-K workspace.
            self._check(lib.cublasLtMatmulDescCreate(ctypes.byref(desc), 68, 0))
            if bias is not None:
                epilogue = ctypes.c_int(4)  # CUBLASLT_EPILOGUE_BIAS
                address = ptr(bias.data_ptr())
                self._check(lib.cublasLtMatmulDescSetAttribute(desc, 7, ctypes.byref(epilogue), ctypes.sizeof(epilogue)))
                self._check(lib.cublasLtMatmulDescSetAttribute(desc, 8, ctypes.byref(address), ctypes.sizeof(address)))
            for layout, rows, cols, ld in ((a, width, k, width), (b, k, m, k), (d, width, m, n)):
                self._check(lib.cublasLtMatrixLayoutCreate(ctypes.byref(layout), dtype, ctypes.c_uint64(rows),
                                                           ctypes.c_uint64(cols), ctypes.c_int64(ld)))
            alpha, beta = ctypes.c_float(1), ctypes.c_float(0)
            dst = ptr(out.data_ptr() + offset * 2)
            self._check(lib.cublasLtMatmul(
                self.handle, desc, ctypes.byref(alpha), ptr(weight.data_ptr()), a, ptr(x.data_ptr()), b,
                ctypes.byref(beta), dst, d, dst, d, None, None, ctypes.c_size_t(0), ptr(stream)))
        finally:
            for layout in (a, b, d):
                if layout:
                    lib.cublasLtMatrixLayoutDestroy(layout)
            if desc:
                lib.cublasLtMatmulDescDestroy(desc)


@functools.cache
def _blas(device):
    try:
        return _BlasLt()
    except (OSError, AttributeError):
        return None


def _prefill(x, out, args, k, n, m, stream, scale_dtype):
    from gptqmodel_torch._nvrtc import _check

    blas = _blas(x.device)
    if blas is None:
        raise _Unavailable
    # Evenly sized tiles avoid a tiny final GEMM. Reuse storage on the
    # launch stream and keep the decoded tile at or below 128 MiB.
    limit = _MAX_TILE_BYTES // (2 * k) // 128 * 128
    if not limit:
        raise _Unavailable
    tiles = (n + limit - 1) // limit
    cols = min(n, ((n + tiles * 128 - 1) // (tiles * 128)) * 128)
    weight = x.new_empty((k, cols))
    bias = x.new_empty((cols,)) if args[4] else None
    _, decode = _kernel(x.device, x.dtype, scale_dtype, "stage")
    for start in range(0, n, cols):
        width = min(cols, n - start)
        params = (*args, weight.data_ptr(), bias.data_ptr() if bias is not None else 0, start, width, k)
        _check(driver.cuLaunchKernel(decode, (width + 127) // 128, min(k // 8, 65535), 1,
                                     128, 1, 1, 0, stream, (params, _TYPES), 0))
        blas.project(x, weight, bias, out, start, width, m, n, k, stream)


def _pack_arguments(k, operands):
    """Validate and bind static launch arguments while the caller owns the operands."""
    biased = operands[4].numel() != 0
    widths = []
    args = []
    for i in range(0, len(operands), 5):
        w, z, s, g, b = operands[i:i + 5]
        width = w.shape[1]
        if (not width or width % 8 or w.shape != (k // 8, width) or g.shape != (k,)
                or g.dtype != torch.int32 or not g.is_contiguous() or not s.shape[0]
                or z.shape != (s.shape[0], width // 8) or s.shape[1] != width
                or b.shape != (width if biased else 0,) or not b.is_contiguous()
                or any(t.stride(1) != 1 or t.stride(0) * t.shape[0] >= 2**31 for t in (w, z, s))):
            return None
        widths.append(width)
        args.extend((w.data_ptr(), z.data_ptr(), s.data_ptr(), g.data_ptr(), b.data_ptr() if biased else 0,
                     width, s.shape[0], w.stride(0), z.stride(0), s.stride(0)))
    for _ in range(3 - len(widths)):
        args.extend(args[-10:])
    return widths, args


class StripeLaunch:
    """A validated native launch. Keep every owner alive alongside its device pointer."""

    def __init__(self, x, operands, guard):
        self.guard = guard
        self.operands = operands
        self.k = x.shape[-1]
        self.device = x.device
        self.dtype = x.dtype
        widths, args = _pack_arguments(self.k, operands)
        self.n = sum(widths)
        self.args = tuple(args)
        self.functions = {}
        self.down = None
        self.activation = None

    def buffers(self, x):
        # One reusable scratch tuple per dispatcher and shape, outside graph pools.
        widths = (self.n,) if self.down is None else (self.n, self.down.k, self.down.n)
        return tuple(x.new_empty((*x.shape[:-1], width)) for width in widths)

    def __call__(self, x, buffers=None):
        from gptqmodel_torch._nvrtc import _check

        m = x.numel() // self.k
        if not 1 <= m <= STRIPE_TRAITS.max_rows:
            raise ValueError("Row count exceeds native projection launch geometry")
        fn = self.functions.get(m)
        if fn is None:
            _, fn = _kernel(self.device, self.dtype, self.operands[2].dtype, "stripes", m)
            self.functions[m] = fn
        out = buffers[0] if buffers else x.new_empty((*x.shape[:-1], self.n))
        params = (*self.args, x.data_ptr(), out.data_ptr(), self.k, self.n, m)
        stream = torch.cuda.current_stream(self.device).cuda_stream
        _check(driver.cuLaunchKernel(fn, (self.n + 31) // 32, 1, 1, STRIPE_TRAITS.threads, 1, 1, 0, stream, (params, _TYPES), 0))
        if self.down is None:
            return out
        width = self.down.k
        hidden = buffers[1] if buffers else x.new_empty((*x.shape[:-1], width))
        params = (out.data_ptr(), hidden.data_ptr(), width, m * width)
        types = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int)
        _check(driver.cuLaunchKernel(self.activation, (m * width + 255) // 256, 1, 1,
                                     256, 1, 1, 0, stream, (params, types), 0))
        return self.down(hidden, buffers[2:] if buffers else None)

    def prefill_into(self, x, out):
        """Bound large-M launch. The staged weight tile dies inside _prefill."""
        stream = torch.cuda.current_stream(self.device).cuda_stream
        _prefill(x, out, self.args, self.k, self.n, x.numel() // self.k, stream, self.operands[2].dtype)

    def bind_down(self, down):
        _, self.activation = _kernel(self.device, self.dtype, self.dtype, "silu")
        self.down = down


def _cuda(x, operands):
    from gptqmodel_torch._nvrtc import _check

    k = x.shape[-1]
    m = x.numel() // k
    packed = _pack_arguments(k, operands)
    if packed is None:
        return None
    widths, args = packed
    n = sum(widths)
    if max(k * n, m * n, m * k) >= 2**31 or m > 65535 * 16:
        return None
    small = k <= 128 and m <= 256 and n <= 4096
    out = x.new_empty((m, n))
    with torch.cuda.device(x.device):
        stream = torch.cuda.current_stream(x.device).cuda_stream
        if k >= 512 and m > 1 and x.data_ptr() % 16 == 0:
            try:
                _prefill(x, out, args, k, n, m, stream, operands[2].dtype)
                return out.reshape(*x.shape[:-1], n)
            except (_Unavailable, torch.cuda.OutOfMemoryError):
                # Recompute every column, including any already written tiles.
                pass
        if k >= STRIPE_TRAITS.min_input_width and m <= STRIPE_TRAITS.max_rows:
            route, rows = "stripes", 1 if m == 1 else STRIPE_TRAITS.max_rows
            grid, threads = ((n + 31) // 32, 1, 1), STRIPE_TRAITS.threads
        else:
            route, rows = ("small" if small else "mma"), 1
            grid = ((max(widths) + 31) // 32, m if small else (m + 15) // 16, len(widths))
            threads = 32 if small else 128
        _, fn = _kernel(x.device, x.dtype, operands[2].dtype, route, rows)
        args.extend((x.data_ptr(), out.data_ptr(), k, n, m))
        _check(driver.cuLaunchKernel(fn, *grid, threads, 1, 1, 0, stream, (tuple(args), _TYPES), 0))
    return out.reshape(*x.shape[:-1], n)


_lib = torch.library.Library("gptqmodel", "FRAGMENT")
_lib.define("project_int4_group(Tensor x, Tensor[] operands) -> Tensor")


@torch.library.impl(_lib, "project_int4_group", "CUDA")
def _project(x, operands):
    if (x.is_contiguous() and not x.is_neg() and driver is not None and not torch.version.hip and len(operands) in (10, 15)
            and x.dtype in (torch.float16, torch.bfloat16) and x.numel() and x.shape[-1] % 8 == 0
            and torch.cuda.get_device_capability(x.device)[0] >= 8
            and operands[2].dtype in (torch.float16, torch.bfloat16)
            and all(t.device == x.device and not t.is_neg() and t.dtype == dtype
                    for t, dtype in zip(operands, (torch.int32, torch.int32, operands[2].dtype, torch.int32, x.dtype) * 3))):
        result = _cuda(x, operands)
        if result is not None:
            return result
    raise ValueError("Invalid native INT4 group operands")


project_int4_group = torch.ops.gptqmodel.project_int4_group.default
# Only registered implementations may be advertised by a fusion layout.
COMPILED_PROJECTIONS = {4: project_int4_group}
HAS_NATIVE_PROJECTION = driver is not None and not torch.version.hip


@torch.library.register_fake("gptqmodel::project_int4_group")
def _shape(x, operands):
    return x.new_empty((*x.shape[:-1], sum(w.shape[1] for w in operands[::5])))
