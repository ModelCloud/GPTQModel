# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""Quantize weights onto a Tenstorrent block-float grid.

The two formats are called ``bf8_b`` and ``bf4_b`` here: one shared power-of-two
exponent per 16 values plus a fixed mantissa width per element (6 stored bits
for ``bf8_b``, 2 for ``bf4_b``). They are **not** an industry format -- the nearest
standard is OCP microscaling (MX, an ``E8M0`` scale per 32 values) and NVIDIA's
``NVFP4`` (a per-16 ``FP8`` scale) -- so a checkpoint cannot be exchanged with
either. ``hw/dtypes.md`` records the exact bit layout. The names are the vendor
spelling with ``bfloat`` shortened to ``bf``; the ``_b`` is kept because it is
load-bearing -- upstream ``DataFormat::Bfp4`` without it is the 5-bit-exponent
family, while ``Bfp4_b`` is the 8-bit one this quantizer implements.

``ttnn`` spells them ``bfloat8_b`` / ``bfloat4_b``; that spelling is used only
at the vendor call site, because outside it ``bfloat8_b`` reads like an 8-bit
bfloat (there is no such type) and is easily mistaken for OCP FP8 E4M3, which
it is not.

They are *storage* formats the unpack stage expands in the data path, so a weight
stored that way reaches the FPU with no dequant op in the graph. Converting an
existing int4 GPTQ checkpoint into them is not viable (measured ~9.8 %
normalized error for 4-bit, because GPTQ is uniform int4 with a zero point and
block-float is symmetric with one shared exponent per 16 values).

What *is* viable is quantizing onto that grid in the first place: GPTQ's solve is
grid-agnostic -- it needs a quantizer ``Q`` and its error, then minimises
Hessian-weighted error column by column. This module supplies ``Q`` for the
Tenstorrent grid so the quantizer can target a natively-supported format and
produce a checkpoint that needs no dequant at inference.

Grid definition (from ``tech_reports/data_formats``): values are grouped into
blocks of 16 that share one exponent, taken from the largest magnitude in the
block. Each value keeps a sign and the remaining bits of mantissa, with one
mantissa bit implicit:

===========  =====  ===========  ===================
format       bits   stored mant  representable levels
===========  =====  ===========  ===================
``bf8_b``       8        6        ~127 per exponent
``bf4_b``       4        2        7 per exponent
``bf2_b``       2        0        1 per exponent
===========  =====  ===========  ===================

``bf2_b`` is the degenerate member: one sign bit and one magnitude bit, so a
block can only hold ``{-1, 0, +1} x 2**exponent``.  It is supported here so the
grid can be measured, not because a model should be stored in it -- three levels
cannot represent weights.  ``ttnn`` exposes no ``bfloat2_b`` attribute either,
so a ``bf2_b`` checkpoint cannot be loaded by the Tenstorrent runtime today.

Rounding is round-to-nearest-even, matching the hardware behaviour described in
that report.
"""

from __future__ import annotations

from collections import Counter
from typing import List, Optional, Sequence, Tuple, Union

import torch

from ..nn_modules.qlinear._numerics import fp32_epilogue_context
from ..quantization.quantizer import _neutralize_dead_columns
from .calibration import iter_calibration_windows
from .metal_linalg import inv as _metal_inv
from .metal_linalg import pinv as _metal_pinv
from .torch_linalg import cholesky_upper


#: Canonical name per width. Use these outside the ttnn call site.
TT_BLOCKFLOAT_DTYPES = {2: "bf2_b", 4: "bf4_b", 8: "bf8_b"}
#: The attribute ``ttnn`` exposes for the same storage format. Only the code
#: that actually calls ttnn should use these spellings.
TT_BLOCKFLOAT_VENDOR_ATTRS = {4: "bfloat4_b", 8: "bfloat8_b"}
#: Bits per element, keyed by the canonical name.
BLOCKFLOAT_BITS = {name: bits for bits, name in TT_BLOCKFLOAT_DTYPES.items()}


def tt_blockfloat_dtype(bits: int) -> str:
    """Return the canonical name (``bf4_b`` / ``bf8_b``) for a storage width."""

    try:
        return TT_BLOCKFLOAT_DTYPES[int(bits)]
    except (KeyError, TypeError, ValueError):
        raise ValueError(
            f"no Tenstorrent block-float format at {bits!r} bits; "
            f"supported widths are {sorted(TT_BLOCKFLOAT_DTYPES)}"
        ) from None


def ttnn_blockfloat_attr(bits: int) -> str:
    """Return the ``ttnn`` attribute name for the same storage format.

    Only call sites that talk to ttnn should use this spelling; everything else
    reports the canonical ``bf*`` name.
    """

    try:
        return TT_BLOCKFLOAT_VENDOR_ATTRS[int(bits)]
    except (KeyError, TypeError, ValueError):
        raise ValueError(
            f"ttnn has no block-float dtype at {bits!r} bits; "
            f"supported widths are {sorted(TT_BLOCKFLOAT_VENDOR_ATTRS)}"
        ) from None


def resolve_blockfloat_dtype(dtype, config=None) -> torch.dtype:
    """Turn a caller's dtype request into a concrete ``torch.dtype``.

    ``None`` and ``"auto"`` mean *the model's own precision*, which is what
    ``from_pretrained`` does for every other quantized checkpoint: Llama-3.2-1B
    declares ``bfloat16``, so it stays ``bfloat16``. This path used to hard-code
    ``float32``, which doubled the resident size of the model and slowed the
    calibration replay for no numerical gain:

    * the Hessian is accumulated in ``float32`` regardless of the model dtype
      (see :func:`collect_layer_hessians`), and
    * every value the block-float grid can store is exactly representable in
      ``bfloat16`` -- ``bf4_b`` keeps 3 significant bits and ``bf8_b`` keeps 7,
      while ``bfloat16`` carries 8 -- so the solved weights survive bf16 storage
      without rounding.

    An explicit ``torch.dtype`` is honoured. A string name is accepted for CLI
    use. Anything else (notably the "not provided" sentinel the loader's dtype
    normaliser returns) falls back to the checkpoint's declared dtype.
    """

    if isinstance(dtype, torch.dtype):
        return dtype

    if isinstance(dtype, str):
        name = dtype.strip().lower().replace("torch.", "")
        if name != "auto":
            resolved = getattr(torch, name, None)
            if isinstance(resolved, torch.dtype):
                return resolved
            raise ValueError(
                f"unknown dtype {dtype!r}; use 'auto', 'float32', 'bfloat16' or 'float16'"
            )

    declared = getattr(config, "torch_dtype", None) if config is not None else None
    if isinstance(declared, torch.dtype):
        return declared
    if isinstance(declared, str):
        resolved = getattr(torch, declared.replace("torch.", ""), None)
        if isinstance(resolved, torch.dtype):
            return resolved

    return torch.float32


#: Values per shared exponent.
BLOCKFLOAT_BLOCK = 16

#: Shared exponents the 8-bit field can store. The field holds ``e + 127`` with
#: the usual bias, so a candidate beyond either end has no representable
#: ``2**e``: ``+128`` overflows to infinity and ``-128`` is not a normal scale.
#: Neither is a grid point, so neither may take part in the per-block search.
BLOCKFLOAT_EXPONENT_MIN = -127
BLOCKFLOAT_EXPONENT_MAX = 127


#: Buffer names transformers deliberately keeps in float32 inside a bf16 model.
#: ``from_pretrained`` never casts them -- they are built with an explicit
#: ``.float()`` and are absent from the checkpoint -- so a blanket ``.to(dtype)``
#: narrows them and changes the rotary frequencies.
_FP32_PINNED_BUFFERS = ("inv_freq",)


def _is_pinned_fp32(name: str, model) -> bool:
    """Whether ``name`` must stay float32 even when the model is bf16."""

    if name.endswith(_FP32_PINNED_BUFFERS):
        return True
    keep = getattr(model, "_keep_in_fp32_modules", None) or ()
    return any(fragment in name for fragment in keep)


def _cast_model_dtype(model, dtype: torch.dtype) -> None:
    """Move a model to ``dtype`` the way ``from_pretrained`` does.

    A blanket ``model.to(dtype)`` is not equivalent: it also narrows buffers
    that Hugging Face intentionally keeps in float32 (Llama's rotary
    ``inv_freq``), which changes the rotary frequencies and therefore the
    logits. Casting per tensor lets those be handled explicitly.

    Pinned tensors are converted *to* float32 rather than skipped: some models
    declare ``_keep_in_fp32_modules`` (GPT-OSS lists its norms), and
    ``_from_config`` initializes them in the checkpoint's dtype. Skipping them
    would leave bf16 norms in an explicitly-fp32 load, and copying a float32
    norm payload into a bf16 parameter rounds it (1.001 -> 1.0).
    """

    for name, parameter in model.named_parameters():
        if not parameter.is_floating_point():
            continue
        target = torch.float32 if _is_pinned_fp32(name, model) else dtype
        if parameter.dtype is not target:
            parameter.data = parameter.data.to(target)
    for name, buffer in model.named_buffers():
        if not buffer.is_floating_point():
            continue
        target = torch.float32 if _is_pinned_fp32(name, model) else dtype
        if buffer.dtype is not target:
            buffer.data = buffer.data.to(target)


def _sync_config_dtype(config, dtype: torch.dtype) -> None:
    """Keep ``dtype`` and its deprecated ``torch_dtype`` mirror in agreement.

    ``to_dict`` serialises both, and transformers prefers ``dtype`` when it
    reads a checkpoint. Updating only one means an explicit load override is
    silently reverted on the next load, and a re-save writes a config that
    contradicts its own weights.
    """

    config.dtype = dtype
    # Write the deprecated mirror directly: the property setter logs a warning
    # on every call, and this runs on every load.
    if "torch_dtype" in getattr(config, "__dict__", {}):
        config.__dict__["torch_dtype"] = dtype


def stored_mantissa_bits(total_bits: int) -> int:
    """Return the explicitly stored mantissa bits for a block-float width."""

    # One sign bit, one implicit mantissa bit, the rest are stored mantissa.
    # At two bits there is no room for a stored mantissa: the single magnitude
    # bit is the whole value, so the grid is {-1, 0, +1} times the exponent.
    return max(total_bits - 2, 0)


def _block_base_exponent(blocks: torch.Tensor) -> torch.Tensor:
    """Exact binade index of each block maximum, shaped like the block axis.

    ``floor(log2(m))`` is the binade index, but ``torch.log2`` rounds to nearest
    and is therefore not exact at a power of two: ``log2(float32.max)`` returns
    ``128.0`` although the value lies in binade 127, and the same one-step-high
    reading happens just below every ``2**k``. The IEEE-754 exponent field is
    exact, so decoding it cannot inherit that rounding.

    A zero block keeps the existing convention of being scaled by
    ``float32.tiny`` (binade -126) so all of its codes stay zero. A non-finite
    block maximum is rejected: the storage format has no NaN or infinity.
    """

    if blocks.device.type == "cpu":
        # Reduce first so the absolute-value scratch is one value per block.
        minimum, maximum = torch.aminmax(blocks, dim=-1, keepdim=True)
        magnitude = torch.maximum(-minimum, maximum)
    else:
        magnitude = blocks.abs().amax(dim=-1, keepdim=True)
    if not bool(torch.isfinite(magnitude).all()):
        raise ValueError(
            "block-float storage cannot represent a non-finite value; "
            "every block maximum must be finite"
        )
    # Clamping to ``tiny`` first keeps the historical zero-block convention (all
    # codes zero) and guarantees a normal value, whose exponent field is exactly
    # the binade index.
    safe = magnitude.clamp_min(torch.finfo(torch.float32).tiny).contiguous()
    fields = (safe.view(torch.int32) >> 23) & 0xFF
    return (fields - 127).to(torch.float32)


def quantize_blockfloat(
    weight: torch.Tensor, total_bits: int, *, block: int = BLOCKFLOAT_BLOCK
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Round ``weight`` onto a block-float grid.

    Returns ``(dequantized, shared_exponent)``. The last dimension is split into
    blocks of ``block`` values that share one exponent, which is how the hardware
    stores it. The result is what the FPU would see after the unpack stage
    expands the stored format.
    """

    if weight.dim() < 1:
        raise ValueError("weight must have at least one dimension")
    if block <= 0:
        raise ValueError(f"block must be positive, got {block}")
    if total_bits not in (2, 4, 8):
        raise ValueError(
            f"unsupported block-float width {total_bits}; expected 2, 4 or 8"
        )

    x = weight.to(torch.float32)
    shape = x.shape
    last = shape[-1]
    pad = (-last) % block
    if pad:
        x = torch.nn.functional.pad(x, (0, pad))
    blocks = x.reshape(*shape[:-1], x.shape[-1] // block, block)

    # Shared exponent from the block maximum; the binade index keeps the largest
    # value inside the mantissa range rather than scaling it out.
    base_exponent = _block_base_exponent(blocks)
    base_scale = torch.pow(2.0, base_exponent)

    mant_bits = stored_mantissa_bits(total_bits)
    # ``mant_bits`` explicit bits plus one implicit leading bit.
    levels = float(1 << mant_bits)
    # Clamp to the representable range for an exponent: [0, 2) in normalised
    # space with one implicit bit, i.e. below 2x the shared scale.
    limit = 2.0 - 1.0 / levels
    # Rank the candidates inside the block's own binade: scale the block by its
    # base scale once and measure each candidate on that normalised grid.
    # Dividing and multiplying by a power of two is exact, so the grid and the
    # codes are unchanged, but every squared error is now O(1) instead of
    # O(2**(2*exponent)). Comparing the raw errors instead pins the base
    # candidate at both extremes -- they overflow to ``inf`` for large blocks
    # (no candidate is ``< inf``) and underflow to ``0`` for tiny ones (a strict
    # ``<`` never replaces the incumbent) -- even when another exponent is the
    # closer one by a wide margin.
    unit = blocks / base_scale

    def _round_unit(delta: float) -> torch.Tensor:
        step = 2.0**delta
        rounded = torch.round(unit / step * levels) / levels
        return rounded.clamp(min=-limit, max=limit) * step

    def _error(candidate: torch.Tensor) -> torch.Tensor:
        return (candidate - unit).pow(2).sum(dim=-1, keepdim=True)

    # The binade index of the block maximum is not always the exponent with the
    # lowest error: the grid only reaches ``limit * 2**exp``, so a block whose
    # maximum sits in the top quarter of a binade clips by up to ``2 - limit``
    # of its largest value. Neighbouring exponents trade that clipping against a
    # coarser step, and the winner differs per block. Pick it per block by
    # measured squared error; the grid itself is unchanged.
    cpu = unit.device.type == "cpu"
    precision = torch.finfo(unit.dtype)
    # Bound FP32 rounding in the subtraction, square, and sum of up to
    # ``block`` nonnegative residuals. Also allow for underflow per residual.
    score_error = (block + 4) * precision.eps
    score_underflow = block * precision.tiny
    best_unit = _round_unit(0.0)
    best_err = _error(best_unit)
    best_exp = base_exponent
    for delta in (-1, 1):
        candidate_exp = base_exponent + delta
        # A neighbour past the stored range has no representable scale: on the
        # largest binade ``+1`` is ``2**128``, which is inf, and ``0 * inf``
        # makes the rounded block NaN. Reject the candidate outright -- its
        # NaN/inf error must never be compared, because it cannot win and a
        # later candidate would then be compared against the poisoned value.
        usable = (candidate_exp >= BLOCKFLOAT_EXPONENT_MIN) & (
            candidate_exp <= BLOCKFLOAT_EXPONENT_MAX
        )
        cand_unit = _round_unit(delta)
        err = _error(cand_unit)
        # ``unit`` is O(1) by construction, so a usable candidate's error is
        # finite; a non-finite one could only come from a non-finite input,
        # which ``_block_base_exponent`` has already rejected.
        take = usable & (err < best_err)
        if cpu:
            close = usable & ((err - best_err).abs() <= (err + best_err) * score_error + score_underflow)
            if bool(close.any()):
                # Compare close scores in FP64 starting from the original
                # residuals. Keep the incumbent when the scores really tie.
                rows = close.squeeze(-1)
                target = unit[rows].double()
                contender = (cand_unit[rows] - target).square_().sum(dim=-1)
                incumbent = (best_unit[rows] - target).square_().sum(dim=-1)
                take[rows] = (contender < incumbent).unsqueeze(-1)
        best_unit = torch.where(take.expand_as(best_unit), cand_unit, best_unit)
        best_exp = torch.where(take, candidate_exp, best_exp)
        best_err = torch.where(take, err, best_err)

    exponent = best_exp
    best = best_unit * base_scale
    out = best.reshape(*shape[:-1], x.shape[-1])
    if pad:
        out = out[..., :last]
    return out.contiguous(), exponent.squeeze(-1)


def quantize_bf8(weight: torch.Tensor) -> torch.Tensor:
    """Round ``weight`` the way ``bf8_b`` storage would round it."""

    return quantize_blockfloat(weight, 8)[0]


def quantize_bf4(weight: torch.Tensor) -> torch.Tensor:
    """Round ``weight`` the way ``bf4_b`` storage would round it."""

    return quantize_blockfloat(weight, 4)[0]


def quantize_bf2(weight: torch.Tensor) -> torch.Tensor:
    """Round ``weight`` the way ``bf2_b`` storage would round it.

    The grid is ``{-1, 0, +1} x 2**exponent`` per 16-value block, so this is a
    three-level quantiser.  It exists to measure what that grid costs, not as a
    recommended weight format.
    """

    return quantize_blockfloat(weight, 2)[0]


# Compatibility aliases using the vendor spelling. Prefer the ``bf*`` names:
# they keep the origin of the format explicit and cannot be mistaken for an
# industry format such as OCP FP8 or MX.
quantize_bfloat8_b = quantize_bf8
quantize_bfloat4_b = quantize_bf4
quantize_bfloat2_b = quantize_bf2


def quantize_uniform_int4(weight: torch.Tensor, *, group_size: int = 128) -> torch.Tensor:
    """Reference: symmetric uniform int4 with a per-group scale (GPTQ's grid)."""

    x = weight.to(torch.float32)
    last = x.shape[-1]
    groups = (last + group_size - 1) // group_size
    pad = groups * group_size - last
    if pad:
        x = torch.nn.functional.pad(x, (0, pad))
    blocks = x.reshape(*x.shape[:-1], groups, group_size)
    scale = blocks.abs().amax(dim=-1, keepdim=True) / 7.0
    scale = scale.clamp_min(torch.finfo(torch.float32).tiny)
    q = torch.round(blocks / scale).clamp(-8, 7)
    out = (q * scale).reshape(*x.shape[:-1], x.shape[-1])
    return (out[..., :last] if pad else out).contiguous()


def relative_error(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    """Normalized L1 error, the metric used elsewhere in this repository."""

    ref = reference.to(torch.float32)
    return float((candidate.to(torch.float32) - ref).abs().sum() / ref.abs().sum().clamp_min(1e-6))


def _entropy_bits(weight: torch.Tensor, *, group_size: int = 128) -> float:
    """Approximate bits/element a shared-exponent format adds for its exponents."""

    last = weight.shape[-1]
    return 8.0 / group_size if last % BLOCKFLOAT_BLOCK == 0 else 0.0


__all__ = [
    "BLOCKFLOAT_BITS",
    "BLOCKFLOAT_BLOCK",
    "BLOCKFLOAT_EXPONENT_MAX",
    "BLOCKFLOAT_EXPONENT_MIN",
    "TT_BLOCKFLOAT_DTYPES",
    "TT_BLOCKFLOAT_VENDOR_ATTRS",
    "quantize_bfloat2_b",
    "quantize_bfloat4_b",
    "quantize_bfloat8_b",
    "quantize_blockfloat",
    "quantize_bf2",
    "quantize_bf4",
    "quantize_bf8",
    "quantize_uniform_int4",
    "relative_error",
    "stored_mantissa_bits",
    "tt_blockfloat_dtype",
    "ttnn_blockfloat_attr",
]


def _block_exponents(weight: torch.Tensor, block: int = BLOCKFLOAT_BLOCK) -> torch.Tensor:
    """Shared exponent per 16-wide block along the storage axis.

    The hardware groups 16 consecutive values of a row, so the exponent must be
    fixed from that grouping -- not per output channel -- or the solve produces
    values the format cannot store.
    """

    w = weight.to(torch.float32)
    pad = (-w.shape[-1]) % block
    if pad:
        w = torch.nn.functional.pad(w, (0, pad))
    blocks = w.reshape(*w.shape[:-1], -1, block)
    return _block_base_exponent(blocks).squeeze(-1)


def _round_with_exponents(
    x: torch.Tensor, exponents: torch.Tensor, bits: int, block: int = BLOCKFLOAT_BLOCK
) -> torch.Tensor:
    """Round ``x`` onto a *fixed* set of block exponents.

    The exponents must be storable ones. An out-of-range value has no
    representable scale -- ``2**128`` is inf -- so rounding through it would
    turn the block into NaN instead of failing.
    """

    exponents = exponents.to(torch.float32)
    if bool(
        ((exponents < BLOCKFLOAT_EXPONENT_MIN) | (exponents > BLOCKFLOAT_EXPONENT_MAX)).any()
    ):
        raise ValueError(
            "block-float exponents must lie in "
            f"[{BLOCKFLOAT_EXPONENT_MIN}, {BLOCKFLOAT_EXPONENT_MAX}], got "
            f"{sorted({int(v) for v in exponents.reshape(-1).tolist()})[:8]}"
        )
    w = x.to(torch.float32)
    last = w.shape[-1]
    pad = (-last) % block
    if pad:
        w = torch.nn.functional.pad(w, (0, pad))
    blocks = w.reshape(*w.shape[:-1], -1, block)
    scale = torch.pow(2.0, exponents)
    levels = float(1 << stored_mantissa_bits(bits))
    q = torch.round(blocks / scale * levels) / levels
    q = q.clamp(min=-(2.0 - 1.0 / levels), max=(2.0 - 1.0 / levels))
    out = (q * scale).reshape(*w.shape[:-1], w.shape[-1])
    return (out[..., :last] if pad else out).contiguous()


def _inverse_upper_factor(h: torch.Tensor) -> torch.Tensor:
    """Return ``chol_upper(H^-1)``, through Metal when this host can do it.

    The Metal kernel computes the same object in one Cholesky plus a triangular
    inverse and lands closer to the FP64 reference than the ``inv`` plus upper
    Cholesky pair it replaces, so it is preferred wherever it applies. Anything
    the kernel rejects -- an asymmetric or non-FP32 Hessian, a factor that is
    not finite -- falls through to the torch sequence unchanged.
    """

    try:
        from ..utils import mlx_linalg

        if mlx_linalg.metal_factor_supported(h):
            return mlx_linalg.inverse_cholesky_factor(h)
    except Exception:  # pragma: no cover - Metal unavailable or not positive definite
        pass

    try:
        hinv = _metal_inv(h)
    except Exception:  # pragma: no cover - singular Hessian
        hinv = _metal_pinv(h)
    try:
        return cholesky_upper(hinv)
    except Exception:
        # Damping left the inverse non-positive-definite (a rank-deficient
        # Hessian). Nudge the diagonal so the factor exists rather than falling
        # back to the plain inverse, which is the update this function exists to
        # avoid.
        eye = torch.eye(hinv.shape[0], dtype=hinv.dtype, device=hinv.device)
        jitter = torch.finfo(hinv.dtype).eps * torch.diag(hinv).abs().mean()
        return cholesky_upper(hinv + eye * jitter.clamp_min(1e-12))


def gptq_solve_blockfloat(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    *,
    bits: int = 4,
    damp: float = 0.01,
    block: int = BLOCKFLOAT_BLOCK,
    grid: str = "blockfloat",
    block_axis: str = "in",
    act_order: bool = False,
) -> torch.Tensor:
    """GPTQ error-feedback solve whose quantizer is the block-float grid.

    GPTQ'"'s algorithm is grid-agnostic: it needs a quantizer `Q(w)` and its error,
    then solves column by column minimising Hessian-weighted error. Nothing in the
    derivation requires a uniform grid -- that is only what GPTQ implementations
    conventionally use because it packs cleanly into nibbles.

    Substituting a Tenstorrent block-float grid therefore produces weights that are
    **natively `bf4_b`/`bf8_b` as stored**, so inference needs no dequant
    step at all: the unpack stage expands the checkpoint in the data path.

    `hessian` is `[in_features, in_features]` (``X^T X`` over calibration data).
    Returns the quantized weights with the same shape as `weight`
    (`[out_features, in_features]`), using GPTQ'"'s usual ordering: the reduction
    dimension is the *last* axis and `hessian` indexes it.

    This is the honest form of "GPTQ for bf4_b". Re-encoding an int4 checkpoint onto
    this grid is not the same thing and measures far worse.

    ``block_axis`` picks which axis of ``weight`` the 16-value exponent blocks run
    along:

    * ``"in"`` (default, the historical layout): blocks of 16 consecutive input
      features of one output row. Exponents are fixed from the original weights.
    * ``"out"``: blocks of 16 consecutive *output* features of one input column.
      This is the layout a Tenstorrent device stores for ``ttnn.linear(x, W^T)``,
      whose weight operand is ``[in_features, out_features]`` and whose block
      floats share one exponent per 16 values along the last dim. An ``"in"``
      checkpoint uploaded that way is silently re-quantized (measured on a p300c:
      3.4-5.0 % weight error for bf4_b, ~8 % output error); an ``"out"`` result
      uploads with zero drift. A block now lies inside one GPTQ column, so its
      exponent is chosen when the column is quantized (after error feedback, by
      the same lowest-error search as :func:`quantize_blockfloat`), and
      ``act_order`` column permutation never splits a block.

    ``act_order`` quantizes columns in descending Hessian-diagonal order. It is
    only valid with ``block_axis="out"``: with ``"in"`` a permutation would split
    the shared-exponent blocks.
    """

    if block_axis not in ("in", "out"):
        raise ValueError(f"block_axis must be 'in' or 'out', got {block_axis!r}")
    if block_axis == "out":
        return _gptq_solve_blockfloat_out(
            weight, hessian, bits=bits, damp=damp, block=block, grid=grid,
            act_order=act_order,
        )
    if act_order:
        raise ValueError(
            "act_order permutes input columns, which splits block_axis='in' "
            "exponent blocks; use block_axis='out'"
        )

    w = weight.detach().to(torch.float32, copy=True)
    if w.dim() != 2:
        raise ValueError(f"weight must be 2-D, got {tuple(w.shape)}")
    out_features, in_features = w.shape
    if tuple(hessian.shape) != (in_features, in_features):
        raise ValueError(
            f"hessian must be [{in_features}, {in_features}], got {tuple(hessian.shape)}"
        )
    if bits not in (2, 4, 8):
        raise ValueError(f"bits must be 2, 4 or 8, got {bits}")
    if grid not in ("blockfloat", "uniform"):
        raise ValueError(f"grid must be 'blockfloat' or 'uniform', got {grid!r}")
    use_blockfloat = grid == "blockfloat"

    h = hessian.detach().to(torch.float32, copy=True)
    # Damp as GPTQ does, so a rank-deficient Hessian still inverts.
    _neutralize_dead_columns(h, w)
    mean = torch.mean(torch.diag(h))
    h += torch.eye(in_features, dtype=h.dtype) * (damp * mean)

    # GPTQ updates a column with the *remaining-variable* inverse, which is the
    # upper Cholesky factor U of H^-1 (H^-1 = U^T U), not H^-1 itself. Using the
    # plain inverse makes every correction too small, because row i of H^-1 is
    # not the conditional covariance left after columns 0..i are frozen.
    #
    # This is not the same as ``triu(cholesky(H))``: that is the lower factor of
    # H, whose ``triu`` keeps only the diagonal and disables error feedback
    # entirely. The factor has to be taken of the inverse, and it is upper.
    hinv = _inverse_upper_factor(h)

    # The hardware fixes one exponent per 16-wide block of a row, so derive those
    # exponents from the *original* weights before the solve starts. Recomputing
    # them per column would let them drift and would make the result un-storable.
    fixed_scales = torch.pow(2.0, _block_exponents(w, block)) if use_blockfloat else None
    levels = float((1 << stored_mantissa_bits(bits)) if use_blockfloat else (1 << (bits - 1)) - 1)

    q = torch.zeros_like(w)
    with fp32_epilogue_context(w.device.type):
        for i in range(in_features):
            col = w[:, i]
            if use_blockfloat:
                # Snap the adjusted column onto the original row-block grid.
                block_idx = i // block
                scale = fixed_scales[:, block_idx:block_idx + 1]
                unit = torch.round(col.unsqueeze(-1) / scale * levels) / levels
                unit = unit.clamp(min=-(2.0 - 1.0 / levels), max=(2.0 - 1.0 / levels))
                quant = (unit * scale).squeeze(-1)
            else:
                # Symmetric uniform grid with a per-column scale: GPTQ's usual choice.
                scale = col.abs().max().clamp_min(torch.finfo(torch.float32).tiny) / levels
                quant = torch.round(col / scale).clamp(-levels - 1, levels) * scale
            q[:, i] = quant
            err = (col - quant) / hinv[i, i]
            if i + 1 < in_features:
                w[:, i + 1:] -= err.unsqueeze(-1) @ hinv[i, i + 1:].unsqueeze(0)
    return q


def quantize_blockfloat_column(
    column: torch.Tensor, bits: int, *, block: int = BLOCKFLOAT_BLOCK
) -> torch.Tensor:
    """Round a 1-D column onto the grid with one exponent per ``block`` entries.

    Identical rule to :func:`quantize_blockfloat` (``floor(log2(max))`` and both
    neighbours, lowest squared error wins), applied to consecutive entries of
    the column. This is the per-column quantizer of the ``block_axis="out"``
    solve.
    """

    if column.dim() != 1 or column.numel() % block:
        raise ValueError(
            f"column must be 1-D with a multiple of {block} entries, got {tuple(column.shape)}"
        )
    return quantize_blockfloat(column.reshape(-1, block), bits, block=block)[0].reshape(-1)


def _gptq_solve_blockfloat_out(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    *,
    bits: int,
    damp: float,
    block: int,
    grid: str,
    act_order: bool,
    lazy_block: int = 128,
) -> torch.Tensor:
    """``block_axis="out"`` GPTQ solve (see :func:`gptq_solve_blockfloat`).

    Uses GPTQ's lazy-batch update: error feedback inside a ``lazy_block`` of
    columns is applied immediately and propagated to the remaining columns with
    one GEMM per batch, which is exact and turns the rank-1 tail updates into a
    matrix multiply.
    """

    w = weight.detach().to(torch.float32, copy=True)
    if w.dim() != 2:
        raise ValueError(f"weight must be 2-D, got {tuple(w.shape)}")
    out_features, in_features = w.shape
    if tuple(hessian.shape) != (in_features, in_features):
        raise ValueError(
            f"hessian must be [{in_features}, {in_features}], got {tuple(hessian.shape)}"
        )
    if bits not in (2, 4, 8):
        raise ValueError(f"bits must be 2, 4 or 8, got {bits}")
    if grid != "blockfloat":
        raise ValueError("block_axis='out' only applies to grid='blockfloat'")
    if out_features % block:
        raise ValueError(
            f"block_axis='out' needs out_features divisible by {block}, got {out_features}"
        )

    # float64 for the factorisation: an 8192-wide damped Hessian loses enough in
    # float32 that the Cholesky of its inverse can fail on real activations.
    h = hessian.detach().to(torch.float64, copy=True)
    _neutralize_dead_columns(h, w)
    perm = None
    if act_order:
        perm = torch.argsort(torch.diag(h), descending=True, stable=True)
        w = w[:, perm]
        h = h[perm][:, perm]
    h += torch.eye(in_features, dtype=h.dtype) * (damp * torch.mean(torch.diag(h)))
    try:
        hinv = torch.cholesky_inverse(torch.linalg.cholesky(h))
        hinv = cholesky_upper(hinv)
    except Exception:
        hinv = torch.linalg.inv(h)
        eye = torch.eye(in_features, dtype=hinv.dtype)
        jitter = torch.finfo(torch.float32).eps * torch.diag(hinv).abs().mean()
        hinv = cholesky_upper(hinv + eye * jitter.clamp_min(1e-12))
    hinv = hinv.to(torch.float32)

    q = torch.zeros_like(w)
    with fp32_epilogue_context(w.device.type):
        for i1 in range(0, in_features, lazy_block):
            i2 = min(i1 + lazy_block, in_features)
            w1 = w[:, i1:i2].clone()
            err1 = torch.zeros_like(w1)
            hinv1 = hinv[i1:i2, i1:i2]
            for i in range(i2 - i1):
                col = w1[:, i]
                quant = quantize_blockfloat_column(col, bits, block=block)
                q[:, i1 + i] = quant
                err = (col - quant) / hinv1[i, i]
                w1[:, i:] -= err.unsqueeze(1) @ hinv1[i, i:].unsqueeze(0)
                err1[:, i] = err
            if i2 < in_features:
                w[:, i2:] -= err1 @ hinv[i1:i2, i2:]
    if perm is not None:
        q = q[:, torch.argsort(perm, stable=True)]
    return q


__all__ += [
    "BLOCKFLOAT_SAVE_FORMAT_VERSION",
    "decompose_blockfloat",
    "load_blockfloat_into_model",
    "recompose_blockfloat",
    "expand_native_layer",
    "load_native_checkpoint_into_dense_model",
    "read_blockfloat_checkpoint",
    "save_blockfloat_checkpoint",
    "collect_layer_hessians",
    "is_on_blockfloat_grid",
    "quantize_blockfloat_column",
    "quantize_model_blockfloat",
]


# --- end-to-end: quantize a dense model onto the TT block-float grid ---------
#
# The grid quantizer above is per-layer. This is the pipeline that turns a dense
# checkpoint into one whose weights are natively bf4_b/bf8_b, by
# collecting per-layer Hessians over calibration text and running the GPTQ solve
# against the grid. The result needs no inference-time dequant: the unpack stage
# expands it in the data path.

# There is deliberately no default calibration text. A single synthetic passage
# still tunes GPTQ's error feedback to that passage even when the windows stride
# correctly: on OPT-125M, 409 tokens of one passage gave perplexity 296 against
# 18.3 dense, while real text at the same sample budget gave 20.3. Calibration
# data is model- and domain-specific, so the caller must supply it.


def _decoder_blocks(model) -> list:
    """Return the transformer blocks in order, for the common HF layouts."""

    for path in ("model.decoder.layers", "model.layers", "transformer.h",
                 "gpt_neox.layers", "model.encoder.layers"):
        node = model
        try:
            for part in path.split("."):
                node = getattr(node, part)
        except AttributeError:
            continue
        return list(node)
    raise ValueError(
        "could not locate decoder blocks; expected one of model.decoder.layers, "
        "model.layers, transformer.h, gpt_neox.layers, model.encoder.layers"
    )


def _calibration_gram(x: torch.Tensor, cache: dict) -> tuple[torch.Tensor, int]:
    """Reuse identical activation views and accumulate their Gram in FP32."""
    try:
        version = x._version
    except RuntimeError:
        # Inference tensors can change in place without advancing a counter.
        version = None
    key = None if version is None else (x.device, x.dtype, x.data_ptr(), tuple(x.shape), x.stride(), version)
    cached = cache.get(key) if key is not None else None
    if cached is not None:
        return cached[1], cached[2]

    xf = x.detach().to(torch.float32).reshape(-1, x.shape[-1])
    with fp32_epilogue_context(x.device.type):
        gram = xf.T @ xf
    if key is not None:
        # Retain the source while the window is live so its allocation cannot
        # be reused by a different view with the same metadata.
        cache[key] = (x, gram, xf.shape[0])
    return gram, xf.shape[0]


def collect_layer_hessians(
    model,
    tokenizer,
    *,
    layers: Optional[list] = None,
    text: Union[str, Sequence[str]],
    nsamples: int = 32,
    seqlen: int = 256,
) -> dict:
    """Collect ``X^T X`` for every quantizable linear, by replaying calibration text.

    Returns ``{layer_name: hessian}`` with one float32 Hessian per layer, plus the
    total sample count under the key ``"__nsamples__"``. Hooks capture each
    linear's input activations in order, so the Hessian lines up with the weights
    the solve will quantize.
    """

    import torch.nn as nn

    blocks = layers if layers is not None else _decoder_blocks(model)
    targets: dict = {}
    for index, block in enumerate(blocks):
        for name, module in block.named_modules():
            if isinstance(module, nn.Linear):
                targets[f"{index}.{name}"] = module
    if not targets:
        raise ValueError("no nn.Linear modules found inside the decoder blocks")

    hessians = dict.fromkeys(targets)
    counts = dict.fromkeys(targets, 0)
    # q/k/v share one input, and so do gate/up, so ``X^T X`` is computed once per
    # distinct activation rather than once per linear. Keyed on the tensor's
    # address with the tensor kept alive, so a freed buffer cannot alias a later
    # layer's input; the cache is cleared for every window. The reuse is exact --
    # it is the same matrix for the same activation.
    window_cache: dict = {}

    def make_hook(name):
        def hook(_module, inputs, _output):
            h, rows = _calibration_gram(inputs[0], window_cache)
            hessians[name] = h if hessians[name] is None else hessians[name] + h
            counts[name] += rows
        return hook

    handles = [module.register_forward_hook(make_hook(name))
               for name, module in targets.items()]
    # Only decoder activations are needed, so run the backbone and skip the output
    # projection: the lm_head GEMM is about 20 % of a forward pass on a 1B model
    # and its logits are never read here. Models without a usable ``.model``
    # backbone fall back to the full forward. This does not change any activation
    # the hooks see.
    backbone = getattr(model, "model", None)
    runner = model
    if (
        isinstance(backbone, nn.Module)
        and type(backbone).forward is not nn.Module.forward  # not a bare container
    ):
        runner = backbone
    try:
        model.eval()
        runner.eval()
        with torch.no_grad():
            # Windowing lives in one place so a quantizer cannot reintroduce the
            # "same passage every sample" bug that made this Hessian useless.
            for window in iter_calibration_windows(
                tokenizer, text, seqlen=seqlen, nsamples=nsamples
            ):
                window_cache.clear()
                runner(window)
    finally:
        for handle in handles:
            handle.remove()

    out = {name: h for name, h in hessians.items() if h is not None}
    out["__nsamples__"] = nsamples
    return out


def quantize_model_blockfloat(
    model,
    tokenizer,
    *,
    bits=4,
    damp: float = 0.01,
    nsamples: int = 32,
    text: Union[str, Sequence[str]],
    embed_bits: Optional[int] = None,
    verbose: bool = False,
    block_axis: str = "in",
    act_order: bool = False,
    sequential: bool = False,
    seqlen: int = 256,
) -> dict:
    """Quantize every decoder linear onto the TT block-float grid, in place.

    Returns a report of ``{layer_name: {"norm_l1": ..., "on_grid": bool}}``. The
    weights are replaced with grid-quantized values, so saving the model yields a
    checkpoint that loads as native ``bf4_b``/``bf8_b`` with no dequant.

    ``bits`` may be a single width or a pattern -> width mapping (see
    :func:`_layer_bits`). Widths are chosen per layer, so a checkpoint can keep
    ``bf4_b`` on the projections that tolerate it and spend ``bf8_b`` on
    the ones that carry the most output error.

    ``embed_bits`` also snaps the input embedding onto the grid. An embedding is
    a lookup table with no Hessian, so it is rounded rather than solved; without
    this the writer finds an off-grid table and stores it dense, silently
    ignoring the requested width. The tied head follows automatically because it
    shares the embedding's storage.

    ``sequential=True`` runs GPTQ the standard way: decoder blocks are
    quantized one at a time, and each block's Hessians are collected from the
    outputs of the blocks *already quantized* before it, so later layers
    calibrate against the activations they will actually see.  The default
    collects every Hessian from the dense model in one pass.  Measured on
    Llama-3.2-1B-Instruct (out-axis, act-order, 128 x 512-token windows) the
    sequential checkpoint reached held-out perplexity +1.6 % over dense.

    ``block_axis``/``act_order`` are forwarded to :func:`gptq_solve_blockfloat`.
    With ``block_axis="out"`` the embedding is also blocked along the vocabulary
    (16 consecutive tokens per hidden channel), which is the layout a tied head
    ``E^T [hidden, vocab]`` stores on device.
    """

    from .logger import setup_logger

    log = setup_logger()
    if sequential:
        report = _quantize_sequential(
            model, tokenizer, bits=bits, damp=damp, nsamples=nsamples, seqlen=seqlen,
            text=text, block_axis=block_axis, act_order=act_order, verbose=verbose,
        )
        if embed_bits is not None:
            report.update(
                _quantize_embedding_on_grid(
                    model, int(embed_bits), verbose=verbose, block_axis=block_axis
                )
            )
        return report

    hessians = collect_layer_hessians(
        model, tokenizer, nsamples=nsamples, text=text, seqlen=seqlen
    )
    hessians.pop("__nsamples__", None)

    blocks = _decoder_blocks(model)
    report = {}
    for index, block in enumerate(blocks):
        for name, module in block.named_modules():
            key = f"{index}.{name}"
            h = hessians.get(key)
            if h is None:
                continue
            layer_bits = _layer_bits(bits, key)
            try:
                report[key] = _solve_module_onto_grid(
                    module, h, bits=layer_bits, damp=damp,
                    block_axis=block_axis, act_order=act_order,
                )
            except Exception as exc:
                log.warning(f"TTBlockFloat: skipping {key}: {exc}")
                continue
            if verbose:
                log.info(f"TTBlockFloat: {key} norm_l1={report[key]['norm_l1']:.4f} on_grid=True")

    if embed_bits is not None:
        report.update(
            _quantize_embedding_on_grid(
                model, int(embed_bits), verbose=verbose, block_axis=block_axis
            )
        )
    return report


class _StopForward(Exception):
    """Raised by the capture hook once the last decoder block's inputs are seen."""


def _write_blockfloat_replay_weight(module, quantized, bits, block_axis):
    """Validate the values that replay and checkpoint packing will consume."""
    dtype = module.weight.dtype
    stored = quantized.to(dtype)
    if not bool(torch.isfinite(stored).all()) or not is_on_blockfloat_grid(stored, bits, block_axis=block_axis):
        raise ValueError(f"block-float result cannot be stored on its finite grid in {dtype}")
    norm_l1 = relative_error(module.weight.detach(), stored)
    with torch.no_grad():
        module.weight.copy_(stored)
    return {"norm_l1": norm_l1, "on_grid": True, "bits": bits}


def _solve_module_onto_grid(module, hessian, *, bits, damp, block_axis, act_order):
    quantized = gptq_solve_blockfloat(
        module.weight.detach(), hessian, bits=bits, damp=damp, grid="blockfloat",
        block_axis=block_axis, act_order=act_order,
    )
    return _write_blockfloat_replay_weight(module, quantized, bits, block_axis)


def _quantize_sequential(
    model, tokenizer, *, bits, damp, nsamples, seqlen, text, block_axis, act_order, verbose
) -> dict:
    """Block-by-block GPTQ: calibrate each block on its quantized predecessors' outputs.

    A decoder block's side inputs (attention mask, rotary embeddings, position
    ids, cache positions) belong to that block, not to the first one. Hybrid
    attention models such as Gemma2/3 build a different causal mask per
    ``attention_type``, so replaying block 0's kwargs through every block would
    calibrate a full-attention layer on the sliding-window mask (and vice
    versa). Capture the kwargs of every block from one dense forward, then
    replay each block with its own; only the hidden states are propagated
    through the quantized blocks.
    """

    import torch.nn as nn

    from .logger import setup_logger

    log = setup_logger()
    blocks = _decoder_blocks(model)
    windows = list(iter_calibration_windows(tokenizer, text, seqlen=seqlen, nsamples=nsamples))
    if not windows:
        raise ValueError("no calibration windows")

    # Capture what every block receives -- hidden states plus whatever the
    # backbone passes alongside (rotary embeddings, masks, cache positions) --
    # by stopping the forward at the last block's entry.  Those side inputs do
    # not depend on the weights being quantized, so each block replays with the
    # ones its own native forward saw.  The shared tensors (a mask, a rotary
    # tuple) are references, so this does not copy them per block.
    captured_extras: List[list] = [[] for _ in blocks]
    captured_hidden: List[torch.Tensor] = []

    def _capture(block_index):
        def hook(_module, args, kwargs):
            # Keep only the side inputs.  Holding every block's input hidden
            # state would retain the whole dense activation chain (one
            # [1, seqlen, hidden] tensor per block per window) for no reason:
            # replay only needs block 0's input, then propagates its own.
            captured_extras[block_index].append(
                (
                    args[1:],
                    {
                        k: v
                        for k, v in kwargs.items()
                        if k not in ("hidden_states", "cache", "past_key_values", "past_key_value", "use_cache")
                    },
                )
            )
            if block_index == 0:
                captured_hidden.append(args[0])
            if block_index == len(blocks) - 1:
                raise _StopForward
        return hook

    backbone = getattr(model, "model", None)
    runner = backbone if isinstance(backbone, nn.Module) and type(backbone).forward is not nn.Module.forward else model
    handles = [
        block.register_forward_pre_hook(_capture(index), with_kwargs=True)
        for index, block in enumerate(blocks)
    ]
    model.eval()
    try:
        with torch.no_grad():
            for window in windows:
                try:
                    runner(window)
                except _StopForward:
                    # Expected: the last block's pre-hook stops the forward
                    # once every block's inputs are captured.
                    continue
    finally:
        for handle in handles:
            handle.remove()
    if len(captured_hidden) != len(windows) or any(
        len(block_captured) != len(windows) for block_captured in captured_extras
    ):
        raise RuntimeError("failed to capture every decoder block's inputs")
    hidden = captured_hidden
    extras = captured_extras

    def _run(block, block_index, index):
        args, kwargs = extras[block_index][index]
        out = block(hidden[index], *args, use_cache=False, **kwargs)
        return out[0] if isinstance(out, tuple) else out

    report = {}
    for block_index, block in enumerate(blocks):
        targets = {name: m for name, m in block.named_modules() if isinstance(m, nn.Linear)}
        sums = dict.fromkeys(targets)
        rows = dict.fromkeys(targets, 0)
        shared: dict = {}

        def _hook(name):
            def hook(_module, inputs, _output):
                gram, count = _calibration_gram(inputs[0], shared)
                sums[name] = gram if sums[name] is None else sums[name] + gram
                rows[name] += count
            return hook

        handles = [m.register_forward_hook(_hook(n)) for n, m in targets.items()]
        try:
            with torch.no_grad():
                for index in range(len(hidden)):
                    shared.clear()
                    _run(block, block_index, index)
        finally:
            for h in handles:
                h.remove()
        shared.clear()
        for name, module in targets.items():
            if sums[name] is None:
                continue
            key = f"{block_index}.{name}"
            layer_bits = _layer_bits(bits, key)
            hessian = sums[name] / max(rows[name], 1)
            try:
                report[key] = _solve_module_onto_grid(
                    module, hessian, bits=layer_bits, damp=damp,
                    block_axis=block_axis, act_order=act_order,
                )
            except Exception as exc:  # pragma: no cover - per-layer guard
                log.warning(f"TTBlockFloat: skipping {key}: {exc}")
                continue
            if verbose:
                log.info(f"TTBlockFloat: {key} norm_l1={report[key]['norm_l1']:.4f} on_grid={report[key]['on_grid']}")
        sums.clear()  # release the Hessians before propagating
        # Propagate through the *quantized* block for the next one.
        with torch.no_grad():
            hidden = [_run(block, block_index, index) for index in range(len(hidden))]
    return report


def is_on_blockfloat_grid(
    weight: torch.Tensor, bits: int, *, block_axis: str = "in", block: int = BLOCKFLOAT_BLOCK
) -> bool:
    """Whether ``weight`` [rows, cols] is a fixed point of the grid along ``block_axis``.

    ``"in"`` blocks the last dim, ``"out"`` the first dim (checked on the
    transpose).
    """

    w = weight.detach().to(torch.float32)
    if block_axis == "out":
        w = w.T.contiguous()
    elif block_axis != "in":
        raise ValueError(f"block_axis must be 'in' or 'out', got {block_axis!r}")
    if w.shape[-1] % block:
        return False
    blocked = w.reshape(*w.shape[:-1], w.shape[-1] // block, block)
    exponents, _ = _exact_blockfloat_exponents(blocked, 1 << stored_mantissa_bits(bits))
    return exponents is not None


def _input_embedding_path(model) -> str | None:
    """Find the registered path of the token embedding used by the model."""
    get_embedding = getattr(model, "get_input_embeddings", None)
    if not callable(get_embedding):
        return None
    embedding = get_embedding()
    return next((name for name, module in model.named_modules() if module is embedding), None)


def _quantize_embedding_on_grid(
    model, bits: int, *, verbose: bool = False, block_axis: str = "in"
) -> dict:
    """Round the input embedding onto the grid, in place.

    GPTQ error feedback needs ``X^T X`` over calibration text, and a lookup table
    never multiplies its weight, so there is no Hessian to solve against. Plain
    grid rounding is the correct operation here: it is exact, and it is what
    makes the table storable at the requested width.
    """

    import torch.nn as nn

    from .logger import setup_logger

    log = setup_logger()
    name = _input_embedding_path(model)
    if not name:
        return {}
    module = model.get_submodule(name)
    if not isinstance(module, nn.Embedding):
        return {}
    weight = module.weight.detach()
    if block_axis == "out":
        quantized = quantize_blockfloat(weight.T.contiguous(), bits)[0].T.contiguous()
    else:
        quantized = quantize_blockfloat(weight, bits)[0]
    report = _write_blockfloat_replay_weight(module, quantized, bits, block_axis)
    if verbose:
        log.info(f"TTBlockFloat: {name} norm_l1={report['norm_l1']:.4f} on_grid=True")
    return {name: report}


# --- packed checkpoint format ----------------------------------------------
#
# A grid-quantized weight is fully described by one small integer per element plus
# one exponent per 16-value block, so it can be stored at bf4_b density WITHOUT
# re-quantising at load time:
#
#   codes:      uint8 per element, value in [0, 2*mantissa_bits] -- 0..8 for bf4_b
#   exponents:  int8 per 16-value block
#   dequant:    value = code / levels * 2**exponent
#
# That is exact: it is the same arithmetic the grid quantiser used, so loading
# reproduces the quantised weights bit-for-bit. Because the codes are already on
# the hardware grid, the loader can either expand them to floats or feed them
# straight to a TT kernel, with no host-side re-quantisation.

#: Version 2 lists every decoder layer in the manifest, including the ones stored
#: dense because they are not on the grid, and records each layer's kind, shape,
#: dtype and whether it has a bias. Version 1 listed only the quantized layers,
#: so the dense tensors it wrote to the payload could not be found again.
BLOCKFLOAT_SAVE_FORMAT_VERSION = 2

#: Tensor payload file. safetensors is the format: no pickle, memory-mappable, and
#: it is what the rest of the repo already ships. ``blockfloat.pt`` is still read
#: so checkpoints written before the switch keep loading.
BLOCKFLOAT_PAYLOAD = "blockfloat.safetensors"
BLOCKFLOAT_PAYLOAD_LEGACY = "blockfloat.pt"


def _exact_blockfloat_exponents(
    blocked: torch.Tensor, levels: int
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Recover the exact exponents and return codes when one candidate pass suffices."""
    # Recover each block's exponent. floor(log2(max)) is right only when the block
    # max sits in the lower half of its binade, so search the neighbours and keep
    # the candidate that reproduces the block exactly. The search is per block:
    # :func:`quantize_blockfloat` picks each exponent independently, so one
    # matrix can mix blocks whose exact grid sits one shift below the clamped
    # base with blocks that sit on the base. A tensor-wide predicate rejects
    # every such matrix even though each block is individually packable (#5648).
    # ``-1`` is in the list because the quantizer can pick one step below
    # ``floor(log2(max))``; ``+2`` keeps the historical fallback for a block
    # clamped up to ``float32.tiny``.
    base = _block_base_exponent(blocked).squeeze(-1)
    offset = 2 * levels - 1
    chosen = torch.zeros_like(base)
    matched = torch.zeros_like(base, dtype=torch.bool)
    for shift in (0, 1, -1, 2):
        candidate = (base + shift).to(torch.float32)
        usable = (candidate >= BLOCKFLOAT_EXPONENT_MIN) & (
            candidate <= BLOCKFLOAT_EXPONENT_MAX
        )
        # Broadcast the per-block exponent over its 16 lanes instead of
        # expanding it to a full matrix: the products are unchanged but the
        # candidate scale stays one element per block (#8556).
        scale = torch.pow(2.0, candidate).unsqueeze(-1)
        blocked_codes = torch.round(blocked / scale * levels)
        in_range = blocked_codes.abs().amax(dim=-1) <= offset
        exact = torch.eq(blocked_codes / levels * scale, blocked).all(dim=-1)
        take = usable & in_range & exact & ~matched
        chosen = torch.where(take, candidate, chosen)
        matched = matched | take
        if bool(matched.all()):
            return chosen, blocked_codes if shift == 0 else None
    return None, None


def decompose_blockfloat(
    weight: torch.Tensor, bits: int = 4, block: int = BLOCKFLOAT_BLOCK
) -> "tuple[torch.Tensor, torch.Tensor]":
    """Split a grid-quantized weight into integer codes and per-block exponents.

    Raises if ``weight`` is not exactly on the grid, so a checkpoint can never
    silently claim to be native when it is not.
    """

    w = weight.to(torch.float32)
    rows, cols = w.shape
    if cols % block:
        raise ValueError(f"in_features={cols} must be a multiple of {block}")
    levels = 1 << stored_mantissa_bits(bits)
    # Grid codes span [-(2*levels-1), +(2*levels-1)]: one implicit mantissa bit
    # lets a block hold values up to just under 2x its shared scale. That is
    # 2**(bits-1) levels per sign for 4-bit, so the code fits a nibble exactly.
    offset = 2 * levels - 1
    blocked = w.reshape(rows, cols // block, block)
    chosen, blocked_codes = _exact_blockfloat_exponents(blocked, levels)
    if chosen is None:
        raise ValueError("weight is not exactly on the block-float grid")
    if blocked_codes is None:
        scale = torch.pow(2.0, chosen).unsqueeze(-1)
        blocked_codes = torch.round(blocked / scale * levels)
    packed = (blocked_codes + offset).reshape(w.shape).to(torch.uint8)
    return packed, chosen.to(torch.int8)


def recompose_blockfloat(
    codes: torch.Tensor, exponents: torch.Tensor, bits: int = 4, block: int = BLOCKFLOAT_BLOCK
) -> torch.Tensor:
    """Rebuild exact grid weights from codes plus exponents (inverse of decompose)."""

    levels = 1 << stored_mantissa_bits(bits)
    offset = 2 * levels - 1
    scale = torch.pow(2.0, exponents.to(torch.float32)).unsqueeze(-1)
    blocked = codes.reshape(*exponents.shape, block).to(torch.float32)
    return ((blocked - offset) / levels * scale).reshape_as(codes).contiguous()


def _pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack codes at their natural density: 4/2/1 per byte for 2/4/8-bit."""

    flat = codes.reshape(-1)
    if bits == 2:
        if flat.numel() % 4:
            flat = torch.nn.functional.pad(flat, (0, 4 - flat.numel() % 4))
        b0 = flat[0::4].to(torch.int16)
        b1 = flat[1::4].to(torch.int16)
        b2 = flat[2::4].to(torch.int16)
        b3 = flat[3::4].to(torch.int16)
        return (b0 | (b1 << 2) | (b2 << 4) | (b3 << 6)).to(torch.uint8)
    if bits == 4:
        if flat.numel() % 2:
            flat = torch.nn.functional.pad(flat, (0, 1))
        if flat.dtype == torch.uint8 and flat.device.type == "cpu":
            # Each field already fits in a nibble, even after the high one is shifted.
            return flat[0::2] | (flat[1::2] << 4)
        lo = flat[0::2].to(torch.int16)
        hi = flat[1::2].to(torch.int16)
        return (lo | (hi << 4)).to(torch.uint8)
    return flat.to(torch.uint8)


def _unpack_codes(packed: torch.Tensor, bits: int, shape: "tuple") -> torch.Tensor:
    """Inverse of :func:`_pack_codes`."""

    flat = packed.reshape(-1)
    if bits == 2:
        words = flat.to(torch.int16)
        out = torch.stack(
            [words & 3, (words >> 2) & 3, (words >> 4) & 3, (words >> 6) & 3],
            dim=1,
        ).reshape(-1)
        return out[: shape[0] * shape[1]].to(torch.uint8).reshape(shape)
    if bits == 4:
        flat = flat.to(torch.uint8)
        lo = flat & 0x0F
        hi = flat >> 4
        out = torch.stack((lo, hi), dim=1).reshape(-1)
        return out[: shape[0] * shape[1]].reshape(shape)
    return flat[: shape[0] * shape[1]].to(torch.uint8).reshape(shape)


def _default_bits(bits) -> int:
    """The width recorded as the checkpoint default when ``bits`` is a mapping."""

    if isinstance(bits, dict):
        return int(bits.get("*", 4))
    return int(bits)


def _layer_bits(bits, layer_key: str) -> int:
    """Resolve the storage width for one layer.

    ``bits`` is either a single width or a mapping of pattern to width. An exact
    key wins, then the longest matching substring pattern, then ``"*"``. Longest
    match matters because ``"self_attn"`` and ``"q_proj"`` can both be present
    and the more specific rule should win.
    """

    if not isinstance(bits, dict):
        return int(bits)
    if layer_key in bits:
        return int(bits[layer_key])
    matches = [pat for pat in bits if pat != "*" and pat in layer_key]
    if matches:
        return int(bits[max(matches, key=len)])
    return int(bits.get("*", 4))


def save_blockfloat_checkpoint(
    model,
    output_dir: str,
    *,
    bits=4,
    metadata: "Optional[dict]" = None,
) -> dict:
    """Write decoder linears as a bf4_b/bf8_b-native checkpoint.

    Weights become ``<layer>.blockfloat_codes`` (uint8) plus
    ``<layer>.blockfloat_exponents`` (int8), so the stored payload is 1 byte per
    element for bf4_b -- the same order as int4 packing without a second quantisation
    step at load. Returns a summary of what was written.

    A decoder linear that is not exactly on the block-float grid cannot be stored
    as codes. It is written as a dense ``<layer>.weight`` at its source dtype and
    listed in the manifest with ``kind: "dense"``, so the matching reader and
    loader can find and restore it. Both kinds record their bias when they have
    one: a layer that is saved must be loadable, or the save has to fail.

    ``bits`` may be a single width, or a mapping of layer-name pattern to width
    with an optional ``"*"`` default. Mixed widths are what a real checkpoint
    wants: ``bf8_b`` costs one byte per weight and is close to lossless,
    while ``bf4_b`` is roughly a 2.8-bit format, so spending the extra byte
    on the layers that carry the most output error is far cheaper than spending
    it everywhere.
    """

    import json
    import os

    from .logger import setup_logger

    log = setup_logger()
    blocks = _decoder_blocks(model)
    tensors: dict = {}
    #: Per-layer manifest. Quantized *and* dense layers are listed: the reader
    #: dispatches on ``kind``, so nothing the writer emits is unreachable.
    summary: dict = {}
    default_bits = _default_bits(bits)

    def _dtype_name(tensor) -> str:
        return str(tensor.dtype).replace("torch.", "")

    for index, block in enumerate(blocks):
        for name, module in block.named_modules():
            if not hasattr(module, "weight") or module.weight is None:
                continue
            if module.weight.dim() != 2:
                continue
            key = f"{index}.{name}"
            layer_bits = _layer_bits(bits, key)
            source_weight = module.weight.detach()
            bias = getattr(module, "bias", None)
            bias = bias.detach() if isinstance(bias, torch.Tensor) else None
            # The grid check needs float32 arithmetic, but that cast is only for
            # the encoder. Anything stored as a dense float keeps the module's
            # own dtype: narrowing a bf16/fp32 weight or bias to float16 turns
            # values above 65504 into inf and rounds every other value.
            w = source_weight.to(torch.float32)
            try:
                codes, exponents = decompose_blockfloat(w, bits=layer_bits)
            except ValueError:
                # Not quantized (or not on the grid): keep it as a dense float at
                # the source precision, bias included, and record it in the
                # manifest. A saved tensor the reader cannot find is a checkpoint
                # that loads with that layer still at its initial values.
                dense = source_weight.contiguous()
                tensors[f"{key}.weight"] = dense
                summary[key] = {
                    "kind": "dense",
                    "shape": list(dense.shape),
                    "dtype": _dtype_name(dense),
                    "has_bias": bias is not None,
                }
                if bias is not None:
                    stored_bias = bias.contiguous()
                    tensors[f"{key}.bias"] = stored_bias
                    summary[key]["bias_dtype"] = _dtype_name(stored_bias)
                continue
            tensors[f"{key}.blockfloat_codes"] = _pack_codes(codes, layer_bits)
            tensors[f"{key}.blockfloat_code_shape"] = torch.tensor(codes.shape)
            tensors[f"{key}.blockfloat_exponents"] = exponents
            packed = tensors[f"{key}.blockfloat_codes"]
            summary[key] = {
                "kind": "blockfloat",
                "shape": list(w.shape),
                "bits": layer_bits,
                "codes_bytes": int(packed.numel()),
                "numel": int(codes.numel()),
                "exponent_bytes": int(exponents.numel()),
                "has_bias": bias is not None,
            }
            if bias is not None:
                # The bias is dense state, not part of the grid, and the source
                # dtype is what inference loads. Narrowing it to float16 here made
                # the round trip lossy for an fp32 or bf16 model.
                stored_bias = bias.contiguous()
                tensors[f"{key}.bias"] = stored_bias
                summary[key]["bias_dtype"] = _dtype_name(stored_bias)

    os.makedirs(output_dir, exist_ok=True)
    import tempfile

    from ..models.writer import _publish_staged_checkpoint
    from .safe import safetensors_save_file as save_file

    # Caller metadata goes first: the format fields below describe how the payload
    # is encoded and are what the loader dispatches on, so they must win. A caller
    # that passed ``bits`` or ``layers`` would otherwise silently corrupt the file.
    meta = dict(metadata or {})
    meta.update({
        "format": "tt-blockfloat",
        "version": BLOCKFLOAT_SAVE_FORMAT_VERSION,
        "bits": default_bits,
        "block": BLOCKFLOAT_BLOCK,
        "stored_mantissa_bits": stored_mantissa_bits(default_bits),
        "layers": summary,
    })
    quantized = {
        key: entry for key, entry in summary.items() if entry["kind"] == "blockfloat"
    }
    widths = sorted({entry["bits"] for entry in quantized.values()})
    if len(widths) > 1:
        meta["mixed_bits"] = True
        meta["bits_per_layer"] = {
            key: entry["bits"] for key, entry in quantized.items()
        }
    # Publish the payload and its manifest as one staged generation. Writing the
    # payload first and the manifest second used to leave a failed save with a
    # new payload beside the old manifest, or a new manifest beside the old
    # payload.
    with tempfile.TemporaryDirectory(
        prefix=".gptqmodel-blockfloat-payload-stage-", dir=output_dir
    ) as stage:
        save_file(
            {key: value.contiguous() for key, value in tensors.items()},
            os.path.join(stage, BLOCKFLOAT_PAYLOAD),
            metadata={
                "format": "tt-blockfloat",
                "version": str(BLOCKFLOAT_SAVE_FORMAT_VERSION),
                "bits": str(default_bits),
                "block": str(BLOCKFLOAT_BLOCK),
            },
        )
        with open(os.path.join(stage, "blockfloat.json"), "w") as handle:
            json.dump(meta, handle, indent=1)
        _publish_staged_checkpoint(
            stage, output_dir, BLOCKFLOAT_PAYLOAD, remove_index=False
        )
    # Count what actually reaches disk: packed codes and exponents, the dense
    # fallback weights, and every bias.
    total = sum(t.numel() * t.element_size() for t in tensors.values())
    dense_layers = len(summary) - len(quantized)
    log.info(
        f"TTBlockFloat: wrote {len(summary)} layers to {output_dir} "
        f"({len(quantized)} block-float, {dense_layers} dense; "
        f"{total / 1024 / 1024:.2f} MiB payload, "
        f"{'/'.join(str(w) for w in widths) or 'none'}-bit)"
    )
    return {
        "layers": len(quantized),
        "dense_layers": dense_layers,
        "payload_bytes": total,
        "bits": default_bits,
        "bits_per_layer": widths,
    }


def _load_blockfloat_payload(checkpoint_dir: str) -> dict:
    """Read the safetensors tensor payload. A legacy pickle payload is refused."""

    import os

    safetensors_path = os.path.join(checkpoint_dir, BLOCKFLOAT_PAYLOAD)
    if os.path.isfile(safetensors_path):
        from gptqmodel.utils.safe import safetensors_load_file as load_file

        return load_file(safetensors_path)

    legacy_path = os.path.join(checkpoint_dir, BLOCKFLOAT_PAYLOAD_LEGACY)
    if os.path.isfile(legacy_path):
        from ..weight_loader import UnsafeCheckpointError

        # Pickle payloads are never loaded (unpickling can execute code).
        raise UnsafeCheckpointError(
            f"{legacy_path}: legacy pickle block-float payload. GPT-QModel does not load pickle "
            f"payloads; re-save the checkpoint so it ships {BLOCKFLOAT_PAYLOAD}."
        )

    raise FileNotFoundError(f"no {BLOCKFLOAT_PAYLOAD} in {checkpoint_dir}")


def load_blockfloat_into_model(model, checkpoint_dir: str) -> dict:
    """Restore native grid weights into ``model`` from a saved checkpoint.

    No quantisation happens here -- the codes are already on the hardware grid, so
    this is arithmetic-free reconstruction and lands on the identical values.
    """

    # One implementation: the dense-restore path already resolves per-layer bit
    # widths and validates the checkpoint header, so duplicating the unpack here
    # would only be a second place to forget a mixed-width checkpoint.
    return load_native_checkpoint_into_dense_model(model, checkpoint_dir)


# --- serving a native checkpoint -------------------------------------------
#
# The point of saving codes instead of floats is that loading is arithmetic-free.
# These helpers expose the saved format to a caller that wants to feed the device
# directly, and provide a dense fallback so a native checkpoint is still usable
# with ordinary PyTorch where a TT kernel is not appropriate.

def read_blockfloat_checkpoint(checkpoint_dir: str) -> dict:
    """Read a native checkpoint into ``{layer_name: entry}``.

    Every layer the manifest lists is returned, including the ones stored dense
    because they were not on the grid; ``entry["kind"]`` is ``"blockfloat"`` or
    ``"dense"``. Quantized codes stay packed exactly as stored; use
    :func:`expand_native_layer` to reconstruct either kind as floats.
    """

    import json
    import os

    meta_path = os.path.join(checkpoint_dir, "blockfloat.json")
    with open(meta_path) as handle:
        meta = json.load(handle)
    if meta.get("format") != "tt-blockfloat":
        raise ValueError(f"{meta_path} is not a tt-blockfloat checkpoint")
    bits = int(meta["bits"])
    tensors = _load_blockfloat_payload(checkpoint_dir)
    declared = meta.get("layers", {})

    layers = {}
    for key, record in declared.items():
        record = dict(record or {})
        # Version 1 stored no ``kind``: every entry it listed was block-float, and
        # any dense tensor it wrote was unreachable. Treat a missing kind as
        # quantized so old checkpoints keep loading.
        kind = str(record.get("kind", "blockfloat"))
        bias = tensors.get(f"{key}.bias")
        if kind == "dense":
            weight = tensors.get(f"{key}.weight")
            if weight is None:
                raise ValueError(
                    f"{meta_path}: layer {key!r} is declared dense but "
                    f"{key}.weight is missing from the payload"
                )
            layers[key] = {
                "kind": "dense",
                "weight": weight,
                "bias": bias,
                "shape": tuple(int(v) for v in weight.shape),
                "dtype": str(weight.dtype).replace("torch.", ""),
            }
            continue
        if kind != "blockfloat":
            raise ValueError(f"{meta_path}: layer {key!r} has unknown kind {kind!r}")
        # A mixed-width checkpoint records the width per layer; older ones only
        # have the global value.
        layer_bits = int(record.get("bits", bits))
        codes = tensors.get(f"{key}.blockfloat_codes")
        exponents = tensors.get(f"{key}.blockfloat_exponents")
        if codes is None or exponents is None:
            # A manifest entry whose codes vanished would leave the caller with a
            # silently partially restored model.
            raise ValueError(
                f"{meta_path}: layer {key!r} is declared block-float but its "
                "codes or exponents are missing from the payload"
            )
        shape = tensors.get(f"{key}.blockfloat_code_shape")
        if shape is not None:
            codes = _unpack_codes(codes, layer_bits, tuple(int(v) for v in shape))
        layers[key] = {
            "kind": "blockfloat",
            "codes": codes,
            "exponents": exponents,
            "bias": bias,
            "shape": tuple(record["shape"]),
            "bits": layer_bits,
        }
    return {"bits": bits, "block": int(meta["block"]), "layers": layers, "meta": meta}


def expand_native_layer(entry: dict) -> torch.Tensor:
    """Expand one native layer to its stored float weights (exact, no rounding)."""

    if entry.get("kind") == "dense":
        return entry["weight"].reshape(entry["shape"])
    return recompose_blockfloat(
        entry["codes"], entry["exponents"], bits=entry["bits"]
    ).reshape(entry["shape"])


def load_native_checkpoint_into_dense_model(model, checkpoint_dir: str) -> dict:
    """Populate a dense model from a native checkpoint.

    This is the bridge for paths that cannot consume codes directly: it reconstructs
    the exact grid weights with no quantisation, so the result matches
    :func:`load_blockfloat_into_model` bit-for-bit while allowing callers to build
    the model however they like (for example on `meta` to skip a float allocation).

    Layers the manifest lists but the target model does not have are an error:
    a caller that gets a result back must not be left with un-restored weights.
    """

    payload = read_blockfloat_checkpoint(checkpoint_dir)
    tensors = payload["layers"]
    blocks = _decoder_blocks(model)
    restored = {}
    with torch.no_grad():
        for index, block in enumerate(blocks):
            for name, module in block.named_modules():
                key = f"{index}.{name}"
                entry = tensors.get(key)
                if entry is None or getattr(module, "weight", None) is None:
                    continue
                weights = expand_native_layer(entry)
                module.weight.copy_(weights.to(module.weight.dtype))
                if entry["bias"] is not None:
                    if getattr(module, "bias", None) is None:
                        # The checkpoint holds a bias this module cannot receive,
                        # so keeping the weight alone would drop saved state.
                        raise ValueError(
                            f"{checkpoint_dir}: layer {key!r} stores a bias but the "
                            "target module has none"
                        )
                    module.bias.copy_(entry["bias"].to(module.bias.dtype))
                restored[key] = list(entry["shape"])
    unreachable = sorted(set(tensors) - set(restored))
    if unreachable:
        # The target model does not own everything the checkpoint stores, so the
        # caller would get a success while those weights stayed at their initial
        # values.
        raise ValueError(
            f"{checkpoint_dir}: {len(unreachable)} checkpoint layer(s) have no "
            f"target module in this model, e.g. {unreachable[:3]}"
        )
    return restored


# --- standard Hugging Face checkpoint layout -------------------------------
#
# A published checkpoint is an ordinary HF model directory: ``model.safetensors``
# (or ``model-0000N-of-0000M.safetensors`` shards) plus
# ``model.safetensors.index.json``. There is no per-role payload file and no
# sidecar manifest -- the index is the manifest, exactly as it is for every other
# HF checkpoint, and the loader reads it the same way.
#
# Tensor naming follows the module that owns it, which is what
# ``load_state_dict`` already understands: a quantized linear stores
# ``<prefix>.codes`` / ``.exponents`` / ``.code_shape`` (its buffer names) plus
# ``.bias``, while everything dense stores a normal ``.weight``.

INDEX_FILE = "model.safetensors.index.json"
SINGLE_SHARD_FILE = "model.safetensors"

#: Shard size limit. HF's own default is 5 GiB, but a 1B-model checkpoint is well
#: under 1 GiB, so the smaller default keeps the artifact in more than one shard
#: and exercises the index on every save.
DEFAULT_MAX_SHARD_BYTES = 500 * 1024**2


def _write_shards(
    tensors: dict,
    output_dir: str,
    max_shard_bytes: int,
    safetensors_metadata: "Optional[dict]" = None,
    *,
    model=None,
    layer_prefixes: "Optional[list[str]]" = None,
) -> dict:
    """Write one authoritative safetensors layout and retire superseded weights."""

    import json
    import os
    import tempfile

    from ..models.writer import (
        _publish_staged_checkpoint,
        _read_safetensors_weight_map,
        _remove_weight_files,
        _retire_superseded_weight_shards,
        _stream_state_dict_to_layer_dirs,
        _tensor_source_from_tensor,
    )
    from .model import streaming_state_dict_to_shards

    header_metadata = {str(key): str(value) for key, value in (safetensors_metadata or {}).items()}
    header_metadata["format"] = "pt"
    os.makedirs(output_dir, exist_ok=True)
    previous = _read_safetensors_weight_map(output_dir) or {}
    state_dict = {
        name: _tensor_source_from_tensor(name, tensors[name])
        for name in sorted(tensors)
    }
    # Stage every shard and the index before publishing any of them. A write
    # failure (or a full disk) must leave the previous checkpoint loadable
    # instead of replacing one shard of an older generation.
    with tempfile.TemporaryDirectory(prefix=".gptqmodel-blockfloat-stage-", dir=output_dir) as stage:
        if layer_prefixes is not None:
            files, weight_map, total_bytes = _stream_state_dict_to_layer_dirs(
                state_dict,
                save_dir=output_dir,
                model_base_name="layer",
                metadata=header_metadata,
                max_shard_size=max_shard_bytes,
                layer_prefixes=layer_prefixes,
                model=model,
                retire_old_shards=False,
                staging_dir=stage,
            )
        else:
            files, weight_map, total_bytes = streaming_state_dict_to_shards(
                state_dict,
                save_dir=output_dir,
                model_base_name="model",
                single_file_name=SINGLE_SHARD_FILE,
                metadata=header_metadata,
                max_shard_size=max_shard_bytes,
                staging_dir=stage,
            )

        index_path = os.path.join(stage, INDEX_FILE)
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        with open(index_path, "w", encoding="utf-8") as handle:
            json.dump(
                {"metadata": {"total_size": total_bytes}, "weight_map": weight_map},
                handle,
                indent=2,
            )
        _publish_staged_checkpoint(stage, output_dir, INDEX_FILE, remove_index=False)

    _remove_weight_files(output_dir, "model", keep=[*files, INDEX_FILE])
    _retire_superseded_weight_shards(output_dir, previous.values(), files)
    return {"weight_map": weight_map, "shards": len(files), "total_bytes": total_bytes}


def read_hf_weight_map(checkpoint_dir: str) -> dict:
    """Read ``model.safetensors.index.json``, or synthesise one for a single file."""

    import json
    import os

    index_path = os.path.join(checkpoint_dir, INDEX_FILE)
    if os.path.isfile(index_path):
        with open(index_path) as handle:
            weight_map = json.load(handle).get("weight_map") or {}
        if weight_map:
            return {str(key): str(value) for key, value in weight_map.items()}

    single = os.path.join(checkpoint_dir, SINGLE_SHARD_FILE)
    if os.path.isfile(single):
        from ..weight_loader import safe_open  # targeted mmaps, never a whole shard

        with safe_open(single, framework="pt") as handle:
            return dict.fromkeys(handle.keys(), SINGLE_SHARD_FILE)

    raise FileNotFoundError(
        f"{checkpoint_dir} has no {INDEX_FILE} and no {SINGLE_SHARD_FILE}"
    )


def load_hf_state_dict(checkpoint_dir: str) -> dict:
    """Load every tensor named by the checkpoint's index.

    A checkpoint is a set of files, so a partial download is the ordinary
    failure. Each error names the directory, the shard and the reason instead of
    surfacing a bare ``No such file or directory`` from inside the safetensors
    reader, and a shard that is readable but incomplete is caught here rather
    than later as a vague "does not supply N required tensors".
    """

    import os

    from ..weight_loader import safe_open

    weight_map = read_hf_weight_map(checkpoint_dir)
    by_shard: dict = {}
    for name, shard in weight_map.items():
        by_shard.setdefault(shard, []).append(name)

    state = {}
    for shard, names in by_shard.items():
        path = os.path.join(checkpoint_dir, shard)
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"{checkpoint_dir}: the index references {shard!r}, but that file "
                "is missing, so the checkpoint is incomplete. Re-download it "
                "rather than loading a partial directory."
            )
        try:
            with safe_open(path) as archive:
                available = set(archive.keys())
                absent = [name for name in names if name not in available]
                if not absent:
                    state.update((name, archive.get_tensor(name)) for name in names)
        except ValueError as exc:
            raise ValueError(
                f"{checkpoint_dir}: {shard!r} is not a readable safetensors file "
                f"({exc}). A truncated download is the usual cause."
            ) from exc
        if absent:
            raise ValueError(
                f"{checkpoint_dir}: {shard!r} does not contain {len(absent)} "
                f"tensor(s) the index assigns to it, e.g. {absent[:3]}"
            )
    return state


def _quantized_prefixes(model, embedding_path: str | None) -> list:
    """Module paths this checkpoint stores as block-float codes.

    Decoder linears plus the input embedding. The embedding is included because
    a vocabulary table is the single largest tensor in a small model: as codes at
    ``bf8_b`` it is 266.16 MiB against 501.00 MiB of dense float16 for
    Llama-3.2-1B (250.50 MiB codes + 15.66 MiB exponents).

    A model returned by :func:`build_blockfloat_model` has already been swapped,
    so its quantized modules are ``TTBlockfloat*`` instances rather than
    ``nn.Linear``/``nn.Embedding``. They are recognised by the packed buffers
    they own, which keeps a re-save from silently finding nothing to write.
    """

    import torch.nn as nn

    prefixes = []
    for name, module in model.named_modules():
        if not name:
            continue
        if isinstance(getattr(module, "codes", None), torch.Tensor):
            prefixes.append(name)
        elif name == embedding_path and isinstance(module, nn.Embedding):
            prefixes.append(name)
        elif isinstance(module, nn.Linear) and ".layers." in name:
            prefixes.append(name)
    return prefixes


def _packed_state(module):
    """Return ``(codes, exponents, code_shape, bits)`` for an already-packed module.

    ``None`` means the module is still dense and has to be quantized on the way
    out. Copying the buffers verbatim is what makes a re-save lossless: the
    weights are already on the hardware grid, so decomposing them again would
    only re-round values the checkpoint already fixed.
    """

    codes = getattr(module, "codes", None)
    exponents = getattr(module, "exponents", None)
    code_shape = getattr(module, "code_shape", None)
    if not (
        isinstance(codes, torch.Tensor)
        and isinstance(exponents, torch.Tensor)
        and isinstance(code_shape, torch.Tensor)
    ):
        return None
    width = int(getattr(module, "bits", 0) or 0)
    if width not in (4, 8):
        raise ValueError(
            f"{getattr(module, 'name', type(module).__name__)}: a packed module "
            f"reports {width!r} bits, but a Tenstorrent block float stores 4 or 8."
        )
    return (
        codes.detach().to(torch.uint8).contiguous(),
        exponents.detach().to(torch.int8).contiguous(),
        code_shape.detach().to(torch.int64).contiguous(),
        width,
    )


#: Modeling file shipped with the checkpoint so plain ``transformers`` can load
#: it. It only swaps in the block-float modules; the storage format is the
#: ordinary shards-plus-index layout.
MODELING_FILE = "modeling_tt_blockfloat.py"

_MODELING_SOURCE = """\
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
\"\"\"Modeling entry point for a Tenstorrent block-float checkpoint.

The weights are stored in the standard shards-plus-index layout; the only thing
that differs from a dense checkpoint is that the quantized modules keep packed
mantissa codes instead of a dense ``weight``. This swaps those modules in so a
plain ``AutoModelForCausalLM.from_pretrained`` produces a working model rather
than one with randomly initialised decoder layers.

Requires ``gptqmodel``.
\"\"\"

from {BASE_MODULE} import {BASE_CLASS}

from gptqmodel.nn_modules.qlinear.tt_blockfloat import swap_blockfloat_modules


class TTBlockfloatForCausalLM({BASE_CLASS}):
    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        quant = dict(getattr(config, "quantization_config", None) or {})
        swap_blockfloat_modules(
            self,
            bits_per_layer=dict(quant.get("bits_per_layer") or {}),
            default_bits=int(quant.get("bits", 4)),
            embed_bits=int(quant.get("embed_bits", 8)),
            block=int(quant.get("block", 16)),
            block_axis=str(quant.get("block_axis", "in")),
        )

    def tie_weights(self, *args, **kwargs):
        # The tied head shares the embedding's codes by reference, so there is
        # no parameter to copy and nothing to re-tie after loading.
        return None

    def mark_tied_weights_as_initialized(self, loading_info):
        # ``transformers`` walks the tied-weight map after loading and looks up
        # each key with ``get_parameter``. The head has no dense parameter to
        # find, because it reads the embedding's codes, so there is nothing to
        # mark and the default implementation would raise.
        return None
"""


def _modeling_base(model) -> "tuple[str, str]":
    """Import location of the architecture this checkpoint was exported from.

    The shipped modeling file has to subclass the checkpoint's own causal-LM
    class, not a fixed one: ``from_pretrained`` instantiates it with the saved
    config, and a Llama subclass rejects an OPT config. Prefer the live model's
    class when it comes from ``transformers``; fall back to the declared
    ``model_type`` for wrappers and subclasses, and fail closed when neither
    names an importable architecture.
    """

    from ..models.ports.native.auto import causal_lm_class_name

    # The exported file is read by plain Transformers (an external runtime), so
    # it names the top-level ``transformers.<Class>`` that the vendored 5.23
    # class copies; GPT-QModel itself never imports it.
    cls = type(model)
    if cls.__module__.startswith(("transformers.", "gptqmodel.models.ports.native.")):
        return "transformers", cls.__name__

    model_type = getattr(getattr(model, "config", None), "model_type", None)
    class_name = causal_lm_class_name(model_type)
    if class_name is None:
        raise ValueError(
            f"{cls.__name__} (model_type={model_type!r}) has no known "
            "Transformers causal-LM class, so the exported checkpoint cannot "
            "ship a modeling file that reconstructs its architecture."
        )
    return "transformers", class_name


def save_blockfloat_model(
    model,
    output_dir: str,
    *,
    bits=4,
    embed_bits: int = 8,
    tokenizer=None,
    metadata: "Optional[dict]" = None,
    safetensors_metadata: "Optional[dict]" = None,
    max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
    block_axis: "Optional[str]" = None,
    layer_prefixes: "Optional[list[str]]" = None,
) -> dict:
    """Write a self-contained checkpoint in the standard HF layout.

    The directory is an ordinary HF model: ``model.safetensors`` shards plus
    ``model.safetensors.index.json``. There is no per-role payload file and no
    sidecar manifest. The optional `layer_prefixes` groups the decoder
    payload into layer directories while keeping one authoritative index.

    Quantized tensors are named after the buffers their module owns
    (``<prefix>.codes`` / ``.exponents`` / ``.code_shape``). The embedding is
    stored the same way, at ``embed_bits``. Native reload resolves source
    module prefixes against its canonical runtime model.

    ``block_axis`` is the exponent-block axis of the dense weights being
    written (``"in"`` or ``"out"``, see :func:`gptq_solve_blockfloat`). Already
    packed modules carry their own axis; ``None`` takes it from them, falling
    back to ``"in"``. A checkpoint holds one axis, recorded in
    ``quantization_config.block_axis`` when it is ``"out"``.
    """

    import json
    import os

    os.makedirs(output_dir, exist_ok=True)
    tensors: dict = {}
    bits_per_layer: dict = {}
    default_bits = _default_bits(bits)
    tied = bool(getattr(model.config, "tie_word_embeddings", False))
    from ..nn_modules.qlinear.tt_blockfloat import tied_output_head_weight_names

    tied_head_weights = tied_output_head_weight_names(model)

    embedding_path = _input_embedding_path(model)
    prefixes = _quantized_prefixes(model, embedding_path)
    packed_axes = {
        getattr(model.get_submodule(prefix), "block_axis", "in")
        for prefix in prefixes
        if _packed_state(model.get_submodule(prefix)) is not None
    }
    if len(packed_axes) > 1:
        raise ValueError(
            f"model mixes block axes {sorted(packed_axes)}; a checkpoint stores one"
        )
    if block_axis is None:
        block_axis = next(iter(packed_axes), "in")
    if block_axis not in ("in", "out"):
        raise ValueError(f"block_axis must be 'in' or 'out', got {block_axis!r}")
    if packed_axes and block_axis not in packed_axes:
        raise ValueError(
            f"block_axis={block_axis!r} contradicts the packed modules' axis "
            f"{next(iter(packed_axes))!r}"
        )

    for prefix in prefixes:
        module = model.get_submodule(prefix)
        is_embedding = prefix == embedding_path
        packed = _packed_state(module)
        if packed is not None:
            codes, exponents, code_shape, layer_width = packed
            tensors[f"{prefix}.codes"] = codes
            tensors[f"{prefix}.code_shape"] = code_shape
            tensors[f"{prefix}.exponents"] = exponents
            bits_per_layer[prefix] = layer_width
            bias = getattr(module, "bias", None)
            if not is_embedding and isinstance(bias, torch.Tensor):
                tensors[f"{prefix}.bias"] = bias.detach().contiguous()
            continue
        layer_width = embed_bits if is_embedding else _layer_bits(bits, prefix)
        dense_weight = module.weight.detach()
        weight = dense_weight.to(torch.float32)
        # ``"out"`` stores W^T so the 16-value blocks run along the last dim.
        stored = weight.T.contiguous() if block_axis == "out" else weight
        try:
            codes, exponents = decompose_blockfloat(stored, bits=layer_width)
        except ValueError:
            # Not on the grid (or not quantized): keep it dense like any other
            # float tensor rather than claiming a format it does not have.
            tensors[f"{prefix}.weight"] = dense_weight.contiguous()
            continue
        tensors[f"{prefix}.codes"] = _pack_codes(codes, layer_width).contiguous()
        tensors[f"{prefix}.code_shape"] = torch.tensor(
            list(codes.shape), dtype=torch.int64
        )
        tensors[f"{prefix}.exponents"] = exponents.to(torch.int8).contiguous()
        bits_per_layer[prefix] = layer_width
        if not is_embedding and getattr(module, "bias", None) is not None:
            tensors[f"{prefix}.bias"] = module.bias.detach().contiguous()

    # Preserve checkpoint-owned dense parameters and persistent buffers.
    # Packed owners already supplied their complete storage above.
    quantized = set(bits_per_layer)
    for name, tensor in model.state_dict().items():
        if name in tied_head_weights:
            continue
        if name in tensors:
            continue
        # A quantized module's parameters are already represented by its codes;
        # writing its dense ``.weight`` too would ship both forms and make the
        # loader reject the checkpoint for having nowhere to put the float one.
        if name.rsplit(".", 1)[0] in quantized:
            continue
        # Dense tensors are stored at the model's own precision. Casting them to
        # float16 saved 0.13 MiB on a 1B model and silently rounded a norm by one
        # ulp, which broke the "reload is bit-exact" invariant for a cost nobody
        # would notice either way.
        tensors[name] = tensor.detach().contiguous()

    if not bits_per_layer:
        # Writing here would produce a dense checkpoint that still declares
        # ``tt-blockfloat``: the loader then rejects it as "no block-float
        # tensors", long after the caller was told the save succeeded.
        raise ValueError(
            "save_blockfloat_model found no quantized modules. Pass a model that "
            "was quantized onto the grid (or loaded from a block-float "
            "checkpoint); a dense model has to go through "
            "scripts/tt_quantize_blockfloat.py first."
        )

    # The stored widths are authoritative. A re-save of a loaded checkpoint is
    # asked for with the defaults, so reporting the request rather than the
    # payload would mislabel the file.
    widths = sorted(set(bits_per_layer.values()))
    if default_bits not in widths:
        default_bits = Counter(bits_per_layer.values()).most_common(1)[0][0]
    stored_embed_bits = bits_per_layer.get(embedding_path, embed_bits)

    # Caller metadata must not claim a different encoding. The payload's own
    # format fields are authoritative, as they are in the native payload above.
    header_metadata = {
        str(key): str(value) for key, value in (safetensors_metadata or {}).items()
    }
    header_metadata.update(
        {
            "format": "pt",
            "bits": str(default_bits),
            "block": str(BLOCKFLOAT_BLOCK),
            "version": str(BLOCKFLOAT_SAVE_FORMAT_VERSION),
        }
    )
    written = _write_shards(
        tensors, output_dir, max_shard_bytes, header_metadata,
        model=model, layer_prefixes=layer_prefixes,
    )

    config = model.config.to_dict()
    # Declare the precision the dense remainder is actually stored at, so a
    # plain ``from_pretrained`` does not round it on the way in. Write both
    # spellings: ``dtype`` is authoritative and ``torch_dtype`` is the
    # deprecated mirror, and leaving either at the source model's value would
    # contradict the weights on the next load.
    try:
        dense_dtype = next(model.parameters()).dtype
    except StopIteration:  # pragma: no cover - a fully quantized model
        dense_dtype = torch.float32
    dense_dtype_name = str(dense_dtype).replace("torch.", "")
    config["dtype"] = dense_dtype_name
    config["torch_dtype"] = dense_dtype_name
    # A re-save must not erase where the checkpoint came from. Keep whatever the
    # source recorded and layer explicit updates on top; the format fields below
    # stay authoritative either way.
    inherited_meta = {}
    source_qcfg = getattr(model.config, "quantization_config", None)
    if isinstance(source_qcfg, dict):
        inherited_meta = dict(source_qcfg.get("meta") or {})
    quantization_config = {
        "quant_method": "tt-blockfloat",
        "checkpoint_format": "tt-blockfloat",
        "bits": default_bits,
        "block": BLOCKFLOAT_BLOCK,
        "group_size": BLOCKFLOAT_BLOCK,
        "stored_mantissa_bits": stored_mantissa_bits(default_bits),
        "sym": True,
        "desc_act": False,
        "lm_head": True,
        "lm_head_quant_bits": stored_embed_bits if tied else 0,
        "lm_head_tied_to_embedding": tied,
        "embed_bits": stored_embed_bits,
        "bits_per_layer": bits_per_layer,
        "meta": {**inherited_meta, **dict(metadata or {})},
    }
    if len(widths) > 1:
        quantization_config["mixed_bits"] = True
    if block_axis != "in":
        # Only written when it differs, so existing checkpoints are unchanged.
        quantization_config["block_axis"] = block_axis
    config["quantization_config"] = quantization_config

    # Ship the modeling file so plain ``transformers`` can load this directory.
    # Without it, ``from_pretrained`` reports the codes as unexpected, leaves the
    # decoder layers at their random initial values, and returns a model that
    # generates garbage with no error.
    base_module, base_class = _modeling_base(model)
    modeling_source = (
        _MODELING_SOURCE.replace("{BASE_MODULE}", base_module)
        .replace("{BASE_CLASS}", base_class)
    )
    config["auto_map"] = {"AutoModelForCausalLM": f"{MODELING_FILE[:-3]}.TTBlockfloatForCausalLM"}
    # Tell the HF refusing-quantizer guard that this checkpoint carries the
    # loader named by ``auto_map``, so the documented transformers entry point
    # is not refused along with bare packed checkpoints that have no loader.
    quantization_config["shipped_modeling_file"] = MODELING_FILE
    with open(os.path.join(output_dir, "config.json"), "w") as handle:
        json.dump(config, handle, indent=2)
    with open(os.path.join(output_dir, MODELING_FILE), "w") as handle:
        handle.write(modeling_source)

    if tokenizer is not None:
        tokenizer.save_pretrained(output_dir)

    return {
        "layers": len(bits_per_layer),
        "payload_bytes": written["total_bytes"],
        "shards": written["shards"],
        "bits": default_bits,
        "bits_per_layer": widths,
        "embed_bits": stored_embed_bits,
        "tied": tied,
        "dense_tensors": len(tensors) - 3 * len(bits_per_layer),
    }


def _resolve_layer_widths(state: dict, quantization_config: dict) -> dict:
    """Per-module storage width, preferring the payload over the config.

    A wrong width in ``config.json`` would decode every code at the wrong scale
    and produce plausible-looking garbage, so the packed length is treated as
    authoritative when the two disagree.
    """

    from ..nn_modules.qlinear.tt_blockfloat import packed_code_bytes

    raw_declared = quantization_config.get("bits_per_layer") or {}
    if not isinstance(raw_declared, dict):
        raise ValueError(
            "`quantization_config.bits_per_layer` must be an object mapping a "
            f"module prefix to a bit width, got {type(raw_declared).__name__}"
        )
    try:
        declared = {str(key): int(value) for key, value in raw_declared.items()}
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"`quantization_config.bits_per_layer` has a non-integer width: {exc}"
        ) from exc
    try:
        default_bits = int(quantization_config.get("bits", 4))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "`quantization_config.bits` must be an integer bit width, got "
            f"{quantization_config.get('bits')!r}"
        ) from exc

    widths = {}
    for name in state:
        if not name.endswith(".codes"):
            continue
        prefix = name[: -len(".codes")]
        code_shape = state.get(f"{prefix}.code_shape")
        if code_shape is None:
            raise ValueError(
                f"{prefix}: the checkpoint has a `.codes` tensor but no "
                "`.code_shape`, so the packed length cannot be interpreted. "
                "The checkpoint is corrupt; re-export it."
            )
        shape = tuple(int(v) for v in code_shape)
        if len(shape) != 2:
            raise ValueError(
                f"{prefix}: `.code_shape` is {list(shape)}, but a block-float "
                "code buffer is a 2-D [out_features, in_features] tensor. The "
                "checkpoint is corrupt; re-export it."
            )
        if min(shape) <= 0:
            raise ValueError(
                f"{prefix}: `.code_shape` is {list(shape)}, which is not a "
                "positive [out_features, in_features] pair. The checkpoint is "
                "corrupt; re-export it."
            )
        width = declared.get(prefix, default_bits)
        if width not in (4, 8):
            raise ValueError(
                f"{prefix}: `quantization_config` declares {width!r} bits, but "
                "a Tenstorrent block float stores 4 or 8 bits per value."
            )
        numel = shape[0] * shape[1]
        if state[name].numel() != packed_code_bytes(numel, width):
            width = 8 if state[name].numel() == numel else 4
        expected = packed_code_bytes(numel, width)
        if state[name].numel() != expected:
            raise ValueError(
                f"{prefix}: `.codes` holds {state[name].numel()} values, but "
                f"shape {list(shape)} needs {packed_code_bytes(numel, 4)} at 4 "
                f"bits or {packed_code_bytes(numel, 8)} at 8 bits. Neither "
                "matches, so the stored width cannot be inferred."
            )
        widths[prefix] = width
    return widths


def _validate_restored_geometry(
    restored: dict, state: dict, block: int, block_axis: str = "in"
) -> None:
    """Check every packed buffer against the module it was installed in.

    ``_resolve_layer_widths`` can only see the checkpoint, so a ``code_shape``
    with the right element count but the wrong orientation passes there. The
    module knows its own ``[out_features, in_features]``, so comparing against
    it catches a swapped or resized shape at load time instead of leaving a
    module whose first forward fails with a bare tensor-size error.
    """

    for prefix, geometry in sorted(restored.items()):
        out_features, in_features = (int(geometry[0]), int(geometry[1]))
        # The stored matrix is [out, in] for block_axis="in" and [in, out] for
        # "out"; blocks always run along its last dim.
        rows, cols = (
            (out_features, in_features) if block_axis == "in" else (in_features, out_features)
        )
        axis_name = "in_features" if block_axis == "in" else "out_features"
        if cols % block:
            raise ValueError(
                f"{prefix}: {axis_name}={cols} is not a multiple of the "
                f"block size {block}, so one exponent per block cannot cover it."
            )
        shape = state.get(f"{prefix}.code_shape")
        if shape is not None:
            actual = [int(v) for v in shape.tolist()]
            if actual != [rows, cols]:
                raise ValueError(
                    f"{prefix}: the checkpoint declares code_shape {actual}, but "
                    f"the module stores [{rows}, {cols}] (block_axis="
                    f"{block_axis!r}). A swapped or resized shape decodes the "
                    "codes in the wrong order, so the checkpoint is corrupt."
                )
        exponents = state.get(f"{prefix}.exponents")
        if exponents is not None:
            expected = (rows, cols // block)
            if tuple(int(v) for v in exponents.shape) != expected:
                raise ValueError(
                    f"{prefix}: `.exponents` has shape "
                    f"{list(exponents.shape)}, but one exponent per {block} "
                    f"{axis_name} over [{rows}, {cols}] is "
                    f"{list(expected)}."
                )


def _translate_blockfloat_checkpoint(model, definition, state, widths):
    """Resolve released dense and packed names against the same live shell."""

    from ..models.loader import _checkpoint_key_converter

    convert = _checkpoint_key_converter(definition, model, to_runtime=True)
    prefixes = {
        prefix: convert(f"{prefix}.weight").rsplit(".", 1)[0]
        for prefix in widths
    }
    runtime_state = {}
    sources = {}
    for name, tensor in state.items():
        prefix, _, leaf = name.rpartition(".")
        if prefix in prefixes and leaf in {"codes", "code_shape", "exponents", "bias"}:
            runtime_name = f"{prefixes[prefix]}.{leaf}"
        else:
            runtime_name = convert(name)
        if runtime_name in runtime_state:
            raise ValueError(
                f"Block-float checkpoint keys {sources[runtime_name]!r} and "
                f"{name!r} both resolve to {runtime_name!r}"
            )
        runtime_state[runtime_name] = tensor
        sources[runtime_name] = name
    return runtime_state, {prefixes[name]: width for name, width in widths.items()}


def _build_blockfloat_shell(model_class, config):
    """Avoid dense weight allocation while recovering constructor-owned buffers."""
    from ..models.loader import _is_meta_shell_build_error, model_load_lock
    from .structure import _build_module_init_template

    with model_load_lock():
        try:
            with torch.device("meta"):
                model = model_class._from_config(config)
        except (RuntimeError, NotImplementedError) as exc:
            if not _is_meta_shell_build_error(exc) and "Cannot copy out of meta tensor" not in str(exc):
                raise
            return model_class._from_config(config)

        for module_path, module in model.named_modules():
            buffers = {
                name: buffer
                for name, buffer in module.named_buffers(recurse=False, remove_duplicate=False)
                if buffer.is_meta and name in module._non_persistent_buffers_set
            }
            if not buffers:
                continue
            template = _build_module_init_template(module, owner_path=module_path, target_model=model)
            if template is None:
                return model_class._from_config(config)
            for name in buffers:
                source = template._buffers.get(name)
                if source is None or source.is_meta:
                    return model_class._from_config(config)
                module.register_buffer(name, source, persistent=False)
        return model


def _materialize_dense_blockfloat_slots(model, state):
    from ..weight_loader.loader import _retie
    from ..weight_loader.tensors import find_tied_parameters, set_module_tensor_to_device

    tied = find_tied_parameters(model)
    placed = set()
    for name, target in model.state_dict(keep_vars=True).items():
        if target.is_meta and name in state:
            empty = torch.empty_like(target, device="cpu")
            set_module_tensor_to_device(model, name, empty.device, value=empty)
            placed.add(name)
    if placed:
        _retie(model, tied, placed)


def build_blockfloat_model(
    checkpoint_dir: str, *, dtype=None
) -> "tuple":
    """Build the torch model for a checkpoint directory.

    Returns ``(model, restored_layers, info)``. Shared by the library loader and
    the ``GPTQModel.load`` route so both read the checkpoint identically.

    ``dtype`` defaults to the checkpoint's declared ``torch_dtype``, matching
    ``from_pretrained``; pass ``torch.float32`` to force upcasting.
    """

    from ..models.auto import MODEL_MAP
    from ..models.ports.native.auto import MODEL_FOR_CAUSAL_LM_MAPPING, NativeConfig
    from ..nn_modules.qlinear.tt_blockfloat import (
        swap_blockfloat_modules,
        tied_output_head_weight_names,
    )

    # Read the index first: a directory with no standard HF weight files is not a
    # checkpoint at all, and saying so is more useful than a config parse error.
    state = load_hf_state_dict(checkpoint_dir)
    if not state:
        raise ValueError(f"{checkpoint_dir} has no tensors in its index")

    config = NativeConfig.from_pretrained(checkpoint_dir)
    dtype = resolve_blockfloat_dtype(dtype, config)
    quantization_config = getattr(config, "quantization_config", None) or {}
    if not isinstance(quantization_config, dict):
        quantization_config = dict(quantization_config)

    widths = _resolve_layer_widths(state, quantization_config)
    if not widths:
        raise ValueError(
            f"{checkpoint_dir} has no block-float tensors; it is a dense checkpoint"
        )

    # Build through the vendored concrete class so a checkpoint's own
    # ``auto_map`` cannot make this path import remote code.
    model_class = MODEL_FOR_CAUSAL_LM_MAPPING.get(config.model_type)
    if model_class is None:
        raise ValueError(
            f"{checkpoint_dir} has unsupported model_type `{config.model_type}`"
        )
    # Build through the dtype-aware constructor, then cast per tensor. A blanket
    # ``.to(dtype)`` would also narrow Llama's float32 rotary ``inv_freq``, which
    # ``from_pretrained`` deliberately leaves alone. ``_from_config`` mutates the
    # process-global default dtype, so it must share the model-construction lock
    # (issue #4204).
    model = _build_blockfloat_shell(model_class, config)
    _cast_model_dtype(model, dtype)
    _sync_config_dtype(model.config, dtype)
    state, widths = _translate_blockfloat_checkpoint(model, MODEL_MAP.get(config.model_type), state, widths)

    block_axis = str(quantization_config.get("block_axis", "in"))
    if block_axis not in ("in", "out"):
        raise ValueError(
            f"{checkpoint_dir}: quantization_config.block_axis must be 'in' or "
            f"'out', got {block_axis!r}"
        )
    # A checkpoint may store a quantized module's bias in a wider dtype than its
    # weights -- a float32 bias next to bfloat16 weights is valid, and the save
    # path preserves it. Size each fresh bias buffer from the payload before
    # ``load_state_dict`` copies into it; otherwise the copy narrows the value
    # (e.g. -257 -> -256) and the projection changes (issue #5650). Only the
    # bias is affected: the activation dtype stays the model's own.
    bias_dtypes = {}
    for prefix in widths:
        saved_bias = state.get(f"{prefix}.bias")
        if isinstance(saved_bias, torch.Tensor) and saved_bias.is_floating_point():
            bias_dtypes[prefix] = saved_bias.dtype
    restored = swap_blockfloat_modules(
        model,
        bits_per_layer=widths,
        default_bits=int(quantization_config.get("bits", 4)),
        embed_bits=int(quantization_config.get("embed_bits", 8)),
        block=int(quantization_config.get("block", BLOCKFLOAT_BLOCK)),
        quantized_prefixes=sorted(widths),
        block_axis=block_axis,
        bias_dtypes=bias_dtypes,
        checkpoint_state=state,
    )

    # Packed owners are already CPU modules. Allocate only surviving
    # checkpoint-owned dense slots before the ordinary copy/shape checks.
    _materialize_dense_blockfloat_slots(model, state)
    missing, unexpected = model.load_state_dict(state, strict=False)
    tied_head_weights = tied_output_head_weight_names(model)
    unexpected = [
        name for name in unexpected if name not in tied_head_weights
    ]
    if unexpected:
        raise ValueError(
            f"{checkpoint_dir} contains tensors this config has no home for: "
            f"{sorted(unexpected)[:5]}"
        )
    required = [
        name for name in missing if name not in tied_head_weights
    ]
    if required:
        raise ValueError(
            f"{checkpoint_dir} does not supply {len(required)} required tensors, "
            f"e.g. {sorted(required)[:5]}"
        )

    _validate_restored_geometry(
        restored,
        state,
        block=int(quantization_config.get("block", BLOCKFLOAT_BLOCK)),
        block_axis=block_axis,
    )

    model.eval()
    return model, restored, {
        "bits": int(quantization_config.get("bits", 4)),
        "quantization_config": quantization_config,
    }


def load_blockfloat_model(
    checkpoint_dir: str, *, dtype=None
) -> "tuple":
    """Load a checkpoint written by :func:`save_blockfloat_model`.

    Reads the standard HF index, so nothing here depends on this project's file
    naming: any tensor named ``<prefix>.codes`` swaps that module for the
    block-float kernel, and everything else loads as an ordinary parameter.

    ``dtype`` follows the same rule as :func:`build_blockfloat_model`.
    """

    model, restored, _info = build_blockfloat_model(checkpoint_dir, dtype=dtype)
    return model, restored


__all__ += [
    "INDEX_FILE",
    "MODELING_FILE",
    "SINGLE_SHARD_FILE",
    "build_blockfloat_model",
    "load_blockfloat_model",
    "load_hf_state_dict",
    "read_hf_weight_map",
    "resolve_blockfloat_dtype",
    "save_blockfloat_model",
]
