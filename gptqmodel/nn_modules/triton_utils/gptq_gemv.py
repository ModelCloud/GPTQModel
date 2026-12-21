"""Fused GPTQ GEMV for single-token (batch-1) decode.

``TorchLinear`` normally dequantizes the whole weight matrix and then calls
``torch.matmul``, which materializes an ``in_features x out_features``
activation-dtype tensor and launches a separate GEMM. For batch-1 decode that
is dominated by that dequantize + GEMM pair. This kernel dequantizes the
low-bit weights inside the matrix-vector product, so the packed weights are
read once and no dequantized weight buffer is ever written.

When an FP32 reduction overflows before cancelling back into range, the
affected output entries are recomputed in FP64 with Neumaier compensation;
finite entries keep the original FP32 cast. See
``docs/triton-dispatch.md#bf16-cancellation-overflow-repair``.

Supports 2/4/8-bit GPTQ weights packed into ``int32`` words (the 10-1-10-1-10
3-bit layout is not handled here and falls back).

The block shape below was measured on gfx950 (MI350X/MI355X) across the
projection shapes of Qwen2.5-0.5B and larger 7B-32B style models
(K,N in 896..17408). ``BLOCK_K=512, BLOCK_N=8, num_warps=8`` was the fastest
configuration for every shape tested, and the fused path was 1.5x-2.9x faster
than the dequantize + matmul path.

The launch constants live in a per-architecture table. ``cdna4`` holds exactly
the measured gfx950 values above (``block_k`` cap 512, ``block_n`` 8,
``num_warps`` 8). ``rdna4`` (gfx1200/gfx1201/gfx1250) uses ``block_n=16`` /
``num_warps=4``, measured on an AMD Radeon AI PRO R9700 (``gfx1201``, HIP
7.16.26385, torch 2.16.0.dev20261029+rocm10.1), 4-bit, N == K, single token,
median of 60 iterations.  Per-shape ``block_k`` cap stays 512.

Measured decode latency (both tiles launched on the same gfx1201 device):

======  =============  =============  ========
K       cdna tile      rdna4 tile     gain
======  =============  =============  ========
2048    54.9 us        50.2 us        1.09x
3584    66.1 us        61.5 us        1.08x
4096    69.7 us        65.3 us        1.07x
5120    81.7 us        78.4 us        1.04x
======  =============  =============  ========

RDNA4 is wave32, so ``num_warps=4`` covers 128 lanes of a CTA against CDNA's
wave64 ``num_warps=8`` (512 lanes).  The wider ``block_n`` with fewer warps is
what wins at every K in the table above; the one measured exception is
K=8192/N=2048, where ``num_warps=8`` was marginally faster (44.1 vs 45.6 us),
so the shipped tile trades that single point for the rest.

Ada (RTX 4090, SM 8.9) uses ``max_block_k=256, block_n=8, num_warps=8``.  It
was selected from a sweep over ``block_k`` in {256, 512, 1024}, ``block_n`` in
{4, 8, 16, 32} and ``num_warps`` in {4, 8} measured on one 4090 (torch
2.15.0+cu132, Triton 3.9.0, 4-bit gs=128, FP16, single token, median of 80
iterations with ``torch.cuda.synchronize`` around every launch, alternating
hot and 256 MiB L2-flushed iterations).  ``block_k=256`` had the lowest
worst-case regret of the tested tiles (hot max 1.079x / mean 1.017x of the
per-shape best, L2-flushed max 1.252x / mean 1.083x).  Against the
A100-derived default ``(512, 8, 8)`` it wins on the larger projections:

======  =========  ======  ==========  ==========  ==========
K       N           M       (256,8,8)   (512,8,8)   note
======  =========  ======  ==========  ==========  ==========
896     128         1       16.0/16.4   15.9/16.4   ~equal (hot/flushed us)
896     1280        1       16.3/16.4   16.0/17.1   ~equal
2048    1024        1       16.2/20.7   16.3/20.5   ~equal
2048    2048        1       16.4/24.1   16.8/24.6   1.02x
3584    3584        1       21.3/37.7   22.5/38.5   1.06x
4096    4096        1       22.2/40.1   24.2/40.9   1.09x
4096    11008       1       36.8/60.4   43.0/67.7   1.17x
5120    5120        1       27.7/47.0   33.3/58.2   1.20x
5120    12288       1       45.1/72.7   53.3/81.9   1.18x
8192    2048        1       25.4/48.7   27.3/49.2   1.07x
======  =========  ======  ==========  ==========  ==========

A larger ``block_k`` (1024) with ``block_n=8`` is faster at a few large-N /
small-K shapes (e.g. 8192x2048: 23.6/40.7 us) but its worst-case regret rises
to 1.80x, so it is deliberately not shipped.
"""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from gptqmodel.utils.triton_jit import jit as triton_jit

from ...utils.arch import arch_class, normalize_arch, tuning_family
from .gptq_decode import decode_gptq_weight_row, neumaier_update
from .gptq_indexing import g_idx_offsets


class GemvLaunch(NamedTuple):
    """Resolved launch constants for :func:`gptq_gemv` on one arch class."""

    max_block_k: int
    block_n: int
    num_warps: int


# ``block_k`` is the cap of ``min(cap, max(32, 1 << (in_features - 1).bit_length()))``;
# keeping the power-of-two formula means a small ``in_features`` still gets one
# K tile, while large projections stop at the measured cap.
_GEMV_LAUNCH_CONFIGS: dict[str, GemvLaunch] = {
    # Measured on gfx950 (MI350X/MI355X) across K,N in 896..17408.
    "cdna4": GemvLaunch(max_block_k=512, block_n=8, num_warps=8),
    # Measured on gfx1201 (R9700): block_n=16 / num_warps=4 beats the
    # block_n=8 tile at K=2048 (1.09x), K=3584 (1.08x), K=4096 (1.07x) and
    # K=5120 (1.04x).  At K=8192/N=2048 the (block_n=16, num_warps=8) tile was
    # marginally best (44.1 vs 45.6 us); num_warps=4 is kept because it wins at
    # every other measured K.  See the module docstring table and
    # docs/rocm-rdna4.md.
    "rdna4": GemvLaunch(max_block_k=512, block_n=16, num_warps=4),
    # Measured on RTX 4090 (SM 8.9).  ``block_k=256`` has the lowest
    # worst-case regret of the tested tiles and beats the (512, 8, 8) default
    # by 1.02x-1.20x on the large projections; see the module docstring table.
    "ada": GemvLaunch(max_block_k=256, block_n=8, num_warps=8),
}

_DEFAULT_GEMV_LAUNCH = GemvLaunch(max_block_k=512, block_n=8, num_warps=8)

# Module-level defaults kept for callers that import the constants directly.
GEMV_MAX_BLOCK_K = _DEFAULT_GEMV_LAUNCH.max_block_k
GEMV_BLOCK_N = _DEFAULT_GEMV_LAUNCH.block_n
GEMV_NUM_WARPS = _DEFAULT_GEMV_LAUNCH.num_warps


def launch_config(arch=None) -> GemvLaunch:
    """Return the GEMV launch constants for an architecture string or device.

    Resolves through the shared :func:`gptqmodel.utils.arch.tuning_family`
    vocabulary, so a device, a ``gfx*``/``sm_*`` string, or a ``(major, minor)``
    capability tuple all reach the ``cdna4``/``rdna4``/``ada`` entries.  Anything
    unregistered keeps the A100-tested default (which equals the Ada values, but
    stays a distinct default so an unmeasured GPU never inherits a tuned tile).
    """

    if arch is None:
        # Explicit "no architecture information": keep the portable default
        # rather than silently inheriting whatever device happens to be current.
        return _DEFAULT_GEMV_LAUNCH
    family = tuning_family(arch) if not isinstance(arch, str) else _family_from_str(arch)
    return _GEMV_LAUNCH_CONFIGS.get(family, _DEFAULT_GEMV_LAUNCH)


def _family_from_str(arch: str) -> str:
    """Classify a string through the shared family vocabulary (keeps defaults)."""

    name = normalize_arch(arch)
    if not name.startswith("gfx") and not name.startswith("sm_"):
        return arch_class(name)
    return tuning_family(name)


def block_k_for(in_features: int, arch=None) -> int:
    """Return the ``block_k`` tile for ``in_features`` under ``arch``."""

    cap = launch_config(arch).max_block_k
    return min(cap, max(32, 1 << (in_features - 1).bit_length()))


@triton_jit(do_not_specialize=["bias_stride"])
def _gptq_gemv_kernel(
    x_ptr, qweight_ptr, scales_ptr, qzeros_ptr, g_idx_ptr, input_scale_ptr,
    bias_ptr, out_ptr, bias_stride,
    in_features: tl.constexpr, out_features: tl.constexpr,
    num_groups: tl.constexpr, g_idx_stride: tl.constexpr,
    block_k: tl.constexpr, block_n: tl.constexpr,
    bits: tl.constexpr,
    has_input_scale: tl.constexpr,
    has_bias: tl.constexpr,
    bias_is_double: tl.constexpr,
):
    pack_factor: tl.constexpr = 32 // bits
    maxq: tl.constexpr = (1 << bits) - 1
    # FP16 weights are rounded to the activation dtype and cannot overflow
    # FP32. BF16 activations (and SINQ's FP32 folded weight) can, so those
    # paths check the result and retry only nonfinite outputs in FP64.
    NEEDS_RETRY: tl.constexpr = (x_ptr.dtype.element_ty != tl.float16) or has_input_scale
    row = tl.program_id(1)
    cols = tl.program_id(0) * block_n + tl.arange(0, block_n)
    col_mask = cols < out_features
    offsets = tl.arange(0, block_k)
    accumulator = tl.full((block_k, block_n), 0, tl.float32)

    for chunk in range(tl.cdiv(in_features, block_k)):
        rows = chunk * block_k + offsets
        row_mask = rows < in_features
        mask = row_mask[:, None] & col_mask[None, :]
        activations = tl.load(
            x_ptr + row * in_features + rows, row_mask, other=0,
        ).to(tl.float32)
        group_offsets = g_idx_offsets(rows, in_features, g_idx_stride)
        groups = tl.load(g_idx_ptr + group_offsets, row_mask, other=0)
        groups = tl.where(groups < 0, groups + num_groups, groups)
        mask = mask & (groups[:, None] >= 0) & (groups[:, None] < num_groups)
        weight_words = tl.load(
            qweight_ptr + (rows[:, None] // pack_factor) * out_features + cols[None, :],
            mask, other=0,
        )
        zero_words = tl.load(
            qzeros_ptr
            + groups[:, None] * (out_features // pack_factor)
            + cols[None, :] // pack_factor,
            mask, other=0,
        )
        scales = tl.load(
            scales_ptr + groups[:, None] * out_features + cols[None, :],
            mask, other=0,
        ).to(tl.float32)
        codes = (weight_words >> ((rows[:, None] % pack_factor) * bits)) & maxq
        zeros = (zero_words >> ((cols[None, :] % pack_factor) * bits)) & maxq
        weights = (codes - zeros).to(tl.float32) * scales
        if has_input_scale:
            # Fold into FP32 weights before the reduction. Scaling an
            # activation first can overflow even when its contribution fits.
            input_scale = tl.load(
                input_scale_ptr + rows, row_mask, other=1.0,
            ).to(tl.float32)
            weights = weights * input_scale[:, None]
        else:
            weights = weights.to(x_ptr.dtype.element_ty).to(tl.float32)
        accumulator += activations[:, None] * weights

    result = tl.sum(accumulator, axis=0)
    if has_bias:
        bias = tl.load(bias_ptr + cols * bias_stride, col_mask, other=0.0)
    if NEEDS_RETRY:
        nonfinite = ~(tl.abs(result) <= 3.4028234663852886e38) & col_mask
        if tl.sum(nonfinite.to(tl.int32), axis=0) > 0:
            # Recompute in FP64 with Neumaier compensation so a small term
            # survives even when it falls between two cancelling huge terms.
            # Finite FP32 outputs stay bitwise unchanged.
            acc = tl.zeros((block_n,), tl.float64)
            comp = tl.zeros((block_n,), tl.float64)
            for k in range(in_features):
                xv = tl.load(x_ptr + row * in_features + k).to(tl.float64)
                weights = decode_gptq_weight_row(
                    qweight_ptr, scales_ptr, qzeros_ptr, g_idx_ptr,
                    k, cols, col_mask,
                    in_features, out_features, num_groups, g_idx_stride, bits,
                )
                if has_input_scale:
                    input_scale = tl.load(input_scale_ptr + k).to(tl.float32)
                    weights = (weights * input_scale).to(tl.float64)
                else:
                    weights = weights.to(x_ptr.dtype.element_ty).to(tl.float64)
                acc, comp = neumaier_update(acc, comp, xv * weights)
            wide_result = acc + comp
            if has_bias:
                wide_result = wide_result + bias.to(tl.float64)
                if bias_is_double:
                    finite_result = result.to(tl.float64) + bias
                else:
                    finite_result = result + bias.to(tl.float32)
            else:
                finite_result = result
            final_result = tl.where(
                nonfinite, wide_result, finite_result.to(tl.float64)
            )
            tl.store(
                out_ptr + row * out_features + cols,
                final_result.to(out_ptr.dtype.element_ty),
                col_mask,
            )
        else:
            if has_bias:
                if bias_is_double:
                    stored_result = (result.to(tl.float64) + bias).to(
                        out_ptr.dtype.element_ty
                    )
                else:
                    stored_result = (result + bias.to(tl.float32)).to(
                        out_ptr.dtype.element_ty
                    )
            else:
                stored_result = result.to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + row * out_features + cols, stored_result, col_mask)
    else:
        if has_bias:
            if bias_is_double:
                stored_result = (result.to(tl.float64) + bias).to(
                    out_ptr.dtype.element_ty
                )
            else:
                stored_result = (result + bias.to(tl.float32)).to(
                    out_ptr.dtype.element_ty
                )
        else:
            stored_result = result.to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row * out_features + cols, stored_result, col_mask)


def gptq_gemv(x: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor,
              qzeros: torch.Tensor, g_idx: torch.Tensor,
              out_dtype: torch.dtype = None, bits: int = 4, *,
              input_scale: torch.Tensor | None = None,
              bias: torch.Tensor | None = None) -> torch.Tensor:
    in_features = x.shape[1]
    out_features = qweight.shape[1]
    if bias is not None:
        if bias.dim() != 1 or bias.shape[0] != out_features:
            raise ValueError("gptq_gemv bias must be 1-D and match out_features")
        if bias.device != x.device:
            raise ValueError("gptq_gemv bias must be on the same device as x")
        if bias.dtype not in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
        ):
            raise ValueError("gptq_gemv bias must be a floating-point tensor")
    # Flatten preserves a 1-D view and its element stride.
    g_idx = g_idx.flatten()
    g_idx_stride = g_idx.stride(0)
    cfg = launch_config(x.device)
    block_k = block_k_for(in_features, x.device)
    block_n = cfg.block_n
    # An unused scale pointer keeps one kernel signature; the constexpr below
    # removes the load entirely for ordinary GPTQ calls.
    input_scale_ptr = x if input_scale is None else input_scale
    bias_ptr = x if bias is None else bias
    bias_stride = 0 if bias is None else bias.stride(0)
    output = torch.empty(
        (x.shape[0], out_features), device=x.device, dtype=x.dtype if out_dtype is None else out_dtype,
    )
    with torch.cuda.device(x.device):
        _gptq_gemv_kernel[(triton.cdiv(out_features, block_n), x.shape[0])](
            x, qweight, scales, qzeros, g_idx, input_scale_ptr,
            bias_ptr, output, bias_stride,
            in_features, out_features, scales.shape[0], g_idx_stride,
            block_k, block_n, bits,
            input_scale is not None,
            bias is not None,
            bias is not None and bias.dtype == torch.float64,
            num_warps=cfg.num_warps,
        )
    return output
