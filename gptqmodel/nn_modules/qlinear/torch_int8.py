# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
# Credit: int8 kernel sync adapted from Yintong Lu (yintong-lu), vLLM PR #35697.


import contextlib
import threading
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...adapter.adapter import Adapter, Lora
from ...models._const import DEVICE, PLATFORM
from ...nn_modules.qlinear import GPTQQuantLinear, unpack_qzero_lanes
from ...quantization import FORMAT, METHOD
from ...utils.backend import BACKEND
from ...utils.torch import dynamo_is_compiling
from ._adapter_output import finish_adapter
from ._compile_support import COMPILE_LEVEL
from ._dequantize_model import dequantize_quantized_model
from ._fusion_layout import FusionKernelSpec
from ._numerics import autocast_active
from ._runtime_cache import tensor_cache_key


INT8_WEIGHT_BUFFER_NAME = "int8_weight_gnk"
INT8_GROUP_SCALE_BUFFER_NAME = "int8_group_scale"
INT8_GROUP_OFFSET_BUFFER_NAME = "int8_group_offset"
INT8_GROUP_OFFSETS_BUFFER_NAME = "int8_group_offsets"
INT8_INPUT_PERM_BUFFER_NAME = "int8_input_perm"
# Legacy alias kept so external integrations importing the old name resolve to
# the group-scale buffer rather than silently reading different semantics.
INT8_SCALE_BUFFER_NAME = INT8_GROUP_SCALE_BUFFER_NAME
_INT8_REBUILD_LOCK = threading.Lock()
# Output channels decoded at once on the asymmetric path. The decoded tile is
# transient scratch: it is released before the next tile or group is processed.
_INT8_ASYMMETRIC_DECODE_TILE = 256
# Small batches materialize one FP32 activation plane up to this budget so
# decode keeps a single cast; larger batches stream one group at a time.
_INT8_FULL_ACTIVATION_BYTES = 256 * 1024
# Packed-word decode budget for the checkpoint-to-INT8 repack.  Chunks are
# bounded by the INT32 shift plane so transform_cpu never widens a whole layer
# at once.
_INT8_TRANSFORM_CHUNK_BYTES = 8 * 1024 * 1024
# Transient budget for one symmetric group product.  Larger batches accumulate
# bounded output-column tiles into the single FP32 output plane.
_INT8_GROUP_PRODUCT_BYTES = 16 * 1024 * 1024
# Transient budget for one output-column slice of the checkpoint release
# verification. The inverse widens every stored code to INT32; slicing keeps
# that scratch bounded instead of materializing the whole layer at once.
_INT8_REBUILD_TILE_BYTES = 8 * 1024 * 1024

# `aten::_weight_int8pack_mm` reduces the contraction axis in 8-wide chunks and
# is only defined for `K % 8 == 0`: with a narrower or misaligned width it reads
# past the end of every weight row and silently returns wrong values (measured on
# torch 2.11: K=8/16/24/32 correct, K=4/12/15/17/33 wrong). Group codes are zero
# padded up to this alignment; the matching activation columns are already zero,
# so the extra products contribute exactly nothing.
_INT8_KERNEL_CONTRACTION_ALIGN = 8


def _align_int8_group_width(width: int) -> int:
    """Return the kernel-valid contraction width that holds ``width`` channels."""

    width = int(width)
    if width <= 0:
        raise ValueError(f"INT8 group width must be positive, got {width}")
    remainder = width % _INT8_KERNEL_CONTRACTION_ALIGN
    return width if remainder == 0 else width + _INT8_KERNEL_CONTRACTION_ALIGN - remainder


def _require_native_int8(bits: int) -> None:
    if bits != 8:
        raise NotImplementedError(
            "Torch INT8 requires 8-bit source weights; expanding lower-bit weights to persistent INT8 is disabled. "
            "Use BACKEND.AUTO to select a packed kernel, or BACKEND.TORCH for a portable fallback."
        )


def _has_int8_mm_op() -> bool:
    return hasattr(torch.ops.aten, "_weight_int8pack_mm")


def _fp32_decode_context(device_type: str):
    """Keep the FP32 decode and reduction out of an ambient autocast context.

    ``activations @ decoded.t()`` is an autocast-eligible matmul, so an outer
    ``torch.autocast`` narrows its FP32 operands to the autocast dtype. The
    result is then rounded before the bias cancels it, and assigning into an
    FP32 output only widens the already-rounded value. Disabling autocast
    locally preserves the caller's context on exit and leaves the single
    output rounding to the activation dtype to ``forward``.
    """
    if not autocast_active(device_type):
        return contextlib.nullcontext()
    return torch.autocast(device_type=device_type, enabled=False)


def _normalize_g_idx(g_idx: torch.Tensor, num_groups: int) -> torch.Tensor:
    """Resolve the checkpoint's negative group indices to explicit group rows.

    GPTQ packers may mark padded rows with ``-1`` (see
    ``GPTQQuantLinear.pack_block``), which means "the last group" when indexing
    ``scales``/``zeros``. Both the per-group channel counts and the channel
    permutation must use that same normalized value, otherwise a negative entry
    is counted in the last group but sorted before the first group.
    """
    groups = g_idx.long()
    return torch.where(groups < 0, groups + num_groups, groups)


def _group_layout(g_idx: torch.Tensor, num_groups: int) -> tuple[tuple[int, ...], int]:
    """Return per-group channel counts after sorting channels into group order."""
    groups = _normalize_g_idx(g_idx, num_groups)
    counts = torch.bincount(groups, minlength=num_groups)[:num_groups].tolist()
    return tuple(int(count) for count in counts), int(max(counts) if counts else 0)


def _group_panel_widths(group_lengths: tuple[int, ...]) -> tuple[int, ...]:
    """Return each nonempty group's kernel-aligned panel width (0 if empty)."""
    return tuple(_align_int8_group_width(length) if length else 0 for length in group_lengths)


def _group_panels(
    int8_weight: torch.Tensor,
    *,
    group_offsets: Optional[torch.Tensor],
    group_widths: Optional[tuple[int, ...]],
    group_lengths: Optional[tuple[int, ...]],
    out_features: int,
) -> list[tuple[int, int, int, int, torch.Tensor]]:
    """Return ``(group, channel_start, length, width, panel)`` for nonempty groups.

    A balanced layout is one dense ``[groups, out_features, width]`` tensor.
    A ragged or empty-group layout is a flat byte buffer plus per-group
    element offsets and aligned widths; an empty group has width 0 and no
    panel, so it never reaches the kernel (#5824).
    """

    if int8_weight.dim() == 3:
        num_groups, out_features_3d, width = (int(value) for value in int8_weight.shape)
        if out_features_3d != out_features:
            raise ValueError(
                f"Group codes have {out_features_3d} output features, expected {out_features}"
            )
        lengths = tuple(group_lengths or (width,) * num_groups)
        if len(lengths) != num_groups:
            raise ValueError(
                f"Group length metadata has {len(lengths)} entries for {num_groups} groups"
            )
        panels = []
        start = 0
        for group, length in enumerate(lengths):
            panels.append((group, start, int(length), width, int8_weight[group]))
            start += int(length)
        return panels

    if int8_weight.dim() != 1:
        raise ValueError(f"Expected a flat or 3D INT8 layout, got shape={tuple(int8_weight.shape)}")
    if group_offsets is None or group_widths is None or group_lengths is None:
        raise ValueError("A flat INT8 layout requires per-group offsets, widths and lengths")
    offsets = group_offsets.to(torch.int64).tolist()
    if len(offsets) != len(group_widths) + 1 or len(group_lengths) != len(group_widths):
        raise ValueError("Flat INT8 group metadata does not match the group count")
    panels = []
    start = 0
    for group, (width, length) in enumerate(zip(group_widths, group_lengths)):
        width, length = int(width), int(length)
        if width == 0:
            continue
        begin = int(offsets[group])
        panel = int8_weight[begin:begin + out_features * width].view(out_features, width)
        panels.append((group, start, length, width, panel))
        start += length
    return panels


def _dequantize_group_layout(
    *,
    int8_weight: torch.Tensor,
    group_scale: torch.Tensor,
    group_offset: Optional[torch.Tensor],
    input_perm: Optional[torch.Tensor],
    group_lengths: Optional[tuple[int, ...]],
    in_features: Optional[int],
    group_offsets: Optional[torch.Tensor] = None,
    group_widths: Optional[tuple[int, ...]] = None,
    out_features: Optional[int] = None,
) -> torch.Tensor:
    """Reconstruct the checkpoint ``[K, N]`` matrix from group-preserving codes.

    Codes stay in the checkpoint's own ``w - zero`` integer space, so this is a
    storage repack rather than a second quantization: every reconstructed
    weight equals the checkpoint decode exactly. A dense ``[G, N, W]`` layout
    and a flat per-group-width layout both decode through the same panels, so
    a group stores only its own aligned width and empty groups contribute
    nothing (#5824).
    """
    scale = group_scale.to(torch.float32)
    offset = None if group_offset is None else group_offset.to(torch.float32)

    # Uniform panel widths can still hide padding in any group. Stream
    # those panels like a flat layout so padding never enters FP32 storage.
    dense = int8_weight.dim() == 3
    if dense:
        num_groups, out_features, group_width = (int(value) for value in int8_weight.shape)
        lengths = tuple(group_lengths or (group_width,) * num_groups)
        if len(lengths) != num_groups:
            raise ValueError(f"Group length metadata has {len(lengths)} entries for {num_groups} groups")

    if dense and all(length == group_width for length in lengths):
        # Cast directly into checkpoint row order. The new FP32 plane can
        # carry both affine operations without another dense copy.
        weight = int8_weight.permute(0, 2, 1).to(
            dtype=torch.float32, memory_format=torch.contiguous_format, copy=True
        )
        weight.mul_(scale.unsqueeze(1))
        if offset is not None:
            weight.add_(offset.unsqueeze(1))

        keep = num_groups * group_width
        rows = weight.view(keep, out_features)
        del weight
    elif dense or int8_weight.dim() == 1:
        if out_features is None:
            raise ValueError("A flat INT8 layout requires out_features")
        panels = _group_panels(
            int8_weight,
            group_offsets=group_offsets,
            group_widths=group_widths,
            group_lengths=group_lengths,
            out_features=int(out_features),
        )
        # Stream the real rows of each panel into checkpoint order. Keeping
        # decoded panels until concatenation doubles the live FP32 storage.
        keep = sum(length for _, _, length, _, _ in panels)
        rows = scale.new_empty((keep, int(out_features)))
        for group, start, length, _, panel in panels:
            # Cast while transposing into the destination so even a single
            # dominant group needs no panel-sized FP32 scratch.
            decoded = rows[start:start + length]
            decoded.copy_(panel[:, :length].t())
            decoded.mul_(scale[group])
            if offset is not None:
                decoded.add_(offset[group])
    else:
        raise ValueError(f"Expected flat or 3D group codes, got shape={tuple(int8_weight.shape)}")

    if in_features is not None:
        keep = min(keep, int(in_features))
    decoded_rows = rows.shape[0]
    rows = rows[:keep]
    if input_perm is not None:
        if input_perm.numel() != rows.shape[0]:
            raise ValueError(
                f"Activation permutation has {input_perm.numel()} entries for {rows.shape[0]} decoded rows"
            )
        # transform_cpu records a permutation even for checkpoint-order
        # groups. Avoid a second FP32 plane in that case. Check live indices
        # only on eager CPU to avoid graph breaks and accelerator syncs.
        if (
            keep == decoded_rows  # Do not retain cropped padding in the exported storage.
            and input_perm.device.type == "cpu"
            and not dynamo_is_compiling()
            and torch.equal(input_perm, torch.arange(rows.shape[0], device=input_perm.device))
        ):
            return rows
        rows = rows.index_select(0, torch.argsort(input_perm.long(), stable=True))
    return rows


def _cached_int8_dequantize(module: nn.Module) -> Optional[torch.Tensor]:
    """Reconstruct ``[K, N]`` checkpoint weights from the current runtime layout."""
    int8_weight = getattr(module, INT8_WEIGHT_BUFFER_NAME, None)
    group_scale = getattr(module, INT8_GROUP_SCALE_BUFFER_NAME, None)
    if int8_weight is None or group_scale is None:
        return None

    return _dequantize_group_layout(
        int8_weight=int8_weight,
        group_scale=group_scale,
        group_offset=getattr(module, INT8_GROUP_OFFSET_BUFFER_NAME, None),
        input_perm=getattr(module, INT8_INPUT_PERM_BUFFER_NAME, None),
        group_lengths=getattr(module, "_int8_group_lengths", None),
        in_features=getattr(module, "in_features", None),
        group_offsets=getattr(module, INT8_GROUP_OFFSETS_BUFFER_NAME, None),
        group_widths=getattr(module, "_int8_group_widths", None),
        out_features=getattr(module, "out_features", None),
    )


def _write_group_buffers(
    module: nn.Module,
    *,
    int8_weight_gnk: torch.Tensor,
    group_scale: torch.Tensor,
    group_offset: Optional[torch.Tensor],
    input_perm: Optional[torch.Tensor],
    group_lengths: tuple[int, ...],
    dtype: torch.dtype,
    group_offsets: Optional[torch.Tensor] = None,
    group_widths: Optional[tuple[int, ...]] = None,
) -> None:
    _require_native_int8(getattr(module, "bits", None))
    buffers = {
        INT8_WEIGHT_BUFFER_NAME: int8_weight_gnk.to(torch.int8).contiguous(),
        INT8_GROUP_SCALE_BUFFER_NAME: group_scale.to(torch.float32).contiguous(),
        INT8_GROUP_OFFSET_BUFFER_NAME: (
            None if group_offset is None else group_offset.to(torch.float32).contiguous()
        ),
        INT8_GROUP_OFFSETS_BUFFER_NAME: (
            None if group_offsets is None else group_offsets.to(torch.int64).contiguous()
        ),
        INT8_INPUT_PERM_BUFFER_NAME: (
            None if input_perm is None else input_perm.to(torch.int64).contiguous()
        ),
    }
    for name, tensor in buffers.items():
        if name not in module._buffers:
            module.register_buffer(name, tensor, persistent=False)
        else:
            setattr(module, name, tensor)
    module._int8_group_lengths = tuple(int(length) for length in group_lengths)
    module._int8_group_widths = (
        None if group_widths is None else tuple(int(width) for width in group_widths)
    )
    module._int8_transform_dtype = dtype


def _live_group_affine(module: nn.Module) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Return the affine terms implied by the live checkpoint metadata.

    ``transform_cpu`` copies the checkpoint's scales into a derived FP32 buffer
    and folds the zero point into an offset. The eager refresh detects a
    checkpoint edit through a versioned source signature, which a traced graph
    cannot read. A compiled forward therefore recomputes the small
    ``[groups, out_features]`` affine terms from the current checkpoint tensors
    instead of the installed copy, so an in-place scale edit is visible without
    a recompile. The INT8 codes stay in the derived layout.
    """
    scales = module.scales.float().contiguous()
    if getattr(module, INT8_GROUP_OFFSET_BUFFER_NAME, None) is None:
        return scales, None
    shifts = torch.arange(
        0, module.pack_dtype_bits, module.bits, dtype=torch.int32, device=module.qzeros.device
    )
    # Shared decode crops the padding lanes of a non-aligned output width, so
    # the result always matches ``scales`` instead of ``ceil(n / pack) * pack``.
    zeros = unpack_qzero_lanes(
        module.qzeros,
        shifts,
        pack_factor=module.pack_factor,
        maxq=module.maxq,
        dtype=module.dequant_dtype,
        out_features=module.out_features,
    )
    return scales, (128.0 - zeros.float()) * scales


class Int8PackedModule(torch.nn.Module):
    """CPU grouped INT8 matmul around ``aten::_weight_int8pack_mm``.

    Each quantization group keeps its own scales and zero points, so the kernel
    evaluates the checkpoint's ``scale_g * (code - zero_g)`` product instead of
    re-quantizing to one scale per output channel. Codes are stored as the
    signed residual ``code - 128``; the residual zero point is folded into a
    per-(group, output) offset, which is exactly zero for symmetric GPTQ and is
    then not stored at all. Symmetric groups take the native INT8 op; asymmetric
    groups decode a bounded tile first so the zero-point subtraction happens
    before the reduction instead of relying on two large FP32 terms to cancel.

    A common group width uses one dense ``[groups, out_features, width]``
    tensor. Unequal group widths use a flat buffer plus per-group element
    offsets and widths, so every group stores only its own kernel-aligned
    width; an empty group has no panel and never launches the kernel (#5824).
    """

    def __init__(
        self,
        int8_weight_gnk: torch.Tensor,
        group_scale: torch.Tensor,
        group_offset: Optional[torch.Tensor] = None,
        input_perm: Optional[torch.Tensor] = None,
        group_lengths: Optional[tuple[int, ...]] = None,
        group_offsets: Optional[torch.Tensor] = None,
        group_widths: Optional[tuple[int, ...]] = None,
        out_features: Optional[int] = None,
    ):
        super().__init__()
        lengths = (
            tuple(int(length) for length in group_lengths)
            if group_lengths is not None
            else None
        )
        if int8_weight_gnk.dim() == 3:
            if group_offsets is not None or group_widths is not None:
                raise ValueError("A dense INT8 layout does not take per-group offsets or widths")
            # The contraction axis must be kernel-aligned. Production tensors
            # are already padded by `transform_cpu`; a directly constructed
            # module pads its own copy so it cannot silently miscompute.
            self.source_group_width = int(int8_weight_gnk.shape[-1])
            aligned_width = _align_int8_group_width(self.source_group_width)
            if aligned_width != self.source_group_width:
                int8_weight_gnk = F.pad(
                    int8_weight_gnk, (0, aligned_width - self.source_group_width)
                )
            self._out_features = int(int8_weight_gnk.shape[1])
            num_groups = int(int8_weight_gnk.shape[0])
            if lengths is not None and len(lengths) != num_groups:
                raise ValueError(
                    f"Group length metadata has {len(lengths)} entries for {num_groups} groups"
                )
            self._group_plan = None
            self._int8_group_widths = None
            self._total_channels = (
                sum(lengths) if lengths is not None else num_groups * self.source_group_width
            )
            dense_lengths = (
                lengths
                if lengths is not None
                else (self.source_group_width,) * num_groups
            )
            self._dense_full_width = all(
                length == int8_weight_gnk.shape[-1] for length in dense_lengths
            )
        elif int8_weight_gnk.dim() == 1:
            if group_offsets is None or group_widths is None or out_features is None:
                raise ValueError(
                    "A flat INT8 layout requires per-group offsets, widths and out_features"
                )
            if lengths is None:
                raise ValueError("A flat INT8 layout requires per-group lengths")
            widths = tuple(int(width) for width in group_widths)
            if len(widths) != len(lengths):
                raise ValueError(
                    f"Group width metadata has {len(widths)} entries for {len(lengths)} groups"
                )
            offsets = group_offsets.to(torch.int64).tolist()
            if len(offsets) != len(widths) + 1:
                raise ValueError("Flat INT8 group offsets do not match the group count")
            self._out_features = int(out_features)
            plan = []
            start = 0
            for group, (length, width) in enumerate(zip(lengths, widths)):
                if width == 0:
                    if length != 0:
                        raise ValueError("An empty INT8 group cannot have channels")
                    continue
                if length <= 0 or width < length:
                    raise ValueError("INT8 group widths must cover every group channel")
                begin = int(offsets[group])
                if begin + self._out_features * width > int(int8_weight_gnk.numel()):
                    raise ValueError("Flat INT8 group offsets exceed the stored codes")
                plan.append((group, start, length, width, begin))
                start += length
            if int(offsets[-1]) != int(int8_weight_gnk.numel()):
                raise ValueError("Flat INT8 group offsets do not cover the stored codes")
            self._group_plan = tuple(plan)
            self._int8_group_widths = widths
            self.source_group_width = max(widths) if widths else 0
            self._total_channels = sum(lengths)
            self._dense_full_width = False
        else:
            raise ValueError(
                f"Expected a flat or 3D INT8 layout, got shape={tuple(int8_weight_gnk.shape)}"
            )
        perm = input_perm
        self._input_perm_is_identity = perm is None or (
            perm.numel() == self._total_channels
            and torch.equal(
                perm.to(torch.int64),
                torch.arange(self._total_channels, dtype=torch.int64, device=perm.device),
            )
        )
        self.register_buffer(INT8_WEIGHT_BUFFER_NAME, int8_weight_gnk, persistent=False)
        self.register_buffer(INT8_GROUP_SCALE_BUFFER_NAME, group_scale, persistent=False)
        self.register_buffer(INT8_GROUP_OFFSET_BUFFER_NAME, group_offset, persistent=False)
        self.register_buffer(INT8_INPUT_PERM_BUFFER_NAME, input_perm, persistent=False)
        self.register_buffer(INT8_GROUP_OFFSETS_BUFFER_NAME, group_offsets, persistent=False)
        self.group_lengths = lengths

    @property
    def group_width(self) -> int:
        if self._group_plan is None:
            return int(self.int8_weight_gnk.shape[-1])
        return max((entry[3] for entry in self._group_plan), default=0)

    @property
    def out_features(self) -> int:
        return self._out_features

    def _group_activation(
        self,
        x: torch.Tensor,
        scratch: torch.Tensor,
        start: int,
        length: int,
        width: int,
    ) -> torch.Tensor:
        """Return one FP32 ``[rows, width]`` group activation, zero padded.

        The full-width FP32 activation cast and padded group stack used to
        materialize every group at once. This fills a single reusable
        ``[rows, group_width]`` FP32 scratch with one group at a time; the kernel
        still sees the exact same FP32 values and zero padding, and the
        transient is bounded by one group.
        """
        perm = self.int8_input_perm
        if perm is None or self._input_perm_is_identity:
            piece = x[:, start:start + length]
        else:
            piece = x.index_select(1, perm[start:start + length])
        target = scratch[:, :width]
        if length == width:
            target.copy_(piece)
        else:
            target[:, :length].copy_(piece)
            target[:, length:].zero_()
        return target

    def _asymmetric_group_accumulate(
        self,
        activations: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        offset: torch.Tensor,
        output: torch.Tensor,
        *,
        accumulate: bool,
    ) -> None:
        """Reduce one asymmetric group into ``output`` with its zero point first.

        The native INT8 op only accumulates ``scale * (code - 128)``; the
        caller would then add ``scale * (128 - zero)``. For an asymmetric
        checkpoint both terms are large and independently rounded, so their
        cancellation leaves a residue even when every decoded weight is exactly
        zero. Reconstructing the checkpoint's integer ``code - zero`` per
        element before the matmul keeps a zero weight exactly zero. The
        ``[tile, width]`` scratch is bounded by ``_INT8_ASYMMETRIC_DECODE_TILE``
        and overwritten in place, so only one tile is live at a time. The group
        writes into the caller's FP32 accumulator instead of allocating a
        second full ``[rows, out_features]`` plane.
        """
        for start in range(0, weight.shape[0], _INT8_ASYMMETRIC_DECODE_TILE):
            stop = min(start + _INT8_ASYMMETRIC_DECODE_TILE, weight.shape[0])
            decoded = weight[start:stop].to(torch.float32)
            decoded.mul_(scale[start:stop].unsqueeze(1))
            decoded.add_(offset[start:stop].unsqueeze(1))
            target = output[:, start:stop]
            if accumulate:
                target.addmm_(activations, decoded.t())
            else:
                torch.mm(activations, decoded.t(), out=target)
            del decoded

    def _symmetric_group_accumulate(
        self,
        activations: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        output: torch.Tensor | None,
        *,
        accumulate: bool,
    ) -> torch.Tensor:
        """Reduce one symmetric group into the shared FP32 output plane.

        A full ``[rows, out_features]`` group product would sit beside the FP32
        accumulator and double the forward peak.  When that product would
        exceed the transient budget, output columns are processed in bounded
        tiles and copied or added straight into the accumulator.  Each output
        column sees the same reduction, so results stay bitwise identical.
        """
        rows, out_features = activations.shape[0], int(weight.shape[0])
        if rows == 0 or rows * out_features * 4 <= _INT8_GROUP_PRODUCT_BYTES:
            part = torch.ops.aten._weight_int8pack_mm(activations, weight, scale)
            if output is None:
                return part
            output.add_(part)
            del part
            return output
        columns = max(1, _INT8_GROUP_PRODUCT_BYTES // (rows * 4))
        if output is None:
            output = torch.empty(
                rows, out_features, dtype=torch.float32, device=activations.device
            )
        for start in range(0, out_features, columns):
            stop = min(start + columns, out_features)
            part = torch.ops.aten._weight_int8pack_mm(
                activations, weight[start:stop], scale[start:stop]
            )
            target = output[:, start:stop]
            if accumulate:
                target.add_(part)
            else:
                target.copy_(part)
            del part
        return output

    def forward(
        self,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        group_scale: torch.Tensor | None = None,
        group_offset: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # ``group_scale``/``group_offset`` let a traced caller pass the affine
        # terms derived from the live checkpoint instead of the copy installed
        # at bind time (see ``_live_group_affine``).
        # The op requires matching activation/scale dtypes and only accepts 2D
        # activations. FP32 preserves tiny group scales and delays output
        # rounding until after the group reduction and the bias epilogue. An
        # outer autocast context would narrow the asymmetric group matmul to
        # the autocast dtype before that rounding, so the FP32 contract is
        # enforced locally and the caller's context is restored afterwards.
        with _fp32_decode_context(x.device.type):
            scale = self.int8_group_scale.float() if group_scale is None else group_scale.float()
            offset = self.int8_group_offset if group_offset is None else group_offset
            out_shape = x.shape[:-1] + (self.out_features,)
            x2d = x.reshape(-1, x.shape[-1])
            rows = x2d.shape[0]
            full = None
            if rows * self._total_channels * 4 <= _INT8_FULL_ACTIVATION_BYTES:
                if self._input_perm_is_identity:
                    full = x2d.float()
                else:
                    full = x2d.index_select(1, self.int8_input_perm).float()
            output = None
            if self._group_plan is None:
                groups = int(self.int8_weight_gnk.shape[0])
                width = int(self.int8_weight_gnk.shape[-1])
                lengths = self.group_lengths or (self.source_group_width,) * groups
                full_stacked = None
                if full is not None and not self._dense_full_width:
                    pieces = []
                    offset_start = 0
                    for length in lengths:
                        piece = full[:, offset_start:offset_start + length]
                        offset_start += length
                        if length != width:
                            piece = F.pad(piece, (0, width - length))
                        pieces.append(piece)
                    full_stacked = torch.stack(pieces, dim=1)
                dense_direct = (
                    full is None
                    and self._dense_full_width
                    and self._input_perm_is_identity
                    and x.dtype == torch.float32
                )
                scratch = None
                start = 0
                for group in range(groups):
                    length = lengths[group]
                    if length == 0:
                        # An empty group has no channels; it contributes zero
                        # and must not launch the kernel (#5824).
                        continue
                    if full is not None:
                        if full_stacked is not None:
                            activations = full_stacked[:, group, :]
                        else:
                            activations = full[:, group * width:(group + 1) * width]
                    elif dense_direct:
                        activations = x2d[:, group * width:(group + 1) * width]
                    else:
                        if scratch is None:
                            scratch = torch.empty(
                                (rows, self.group_width), dtype=torch.float32, device=x.device
                            )
                        activations = self._group_activation(
                            x2d, scratch, start, length, width
                        )
                    start += length
                    weight = self.int8_weight_gnk[group]
                    if offset is None:
                        output = self._symmetric_group_accumulate(
                            activations,
                            weight,
                            scale[group],
                            output,
                            accumulate=output is not None,
                        )
                    else:
                        first = output is None
                        if output is None:
                            output = torch.empty(
                                rows, self.out_features, dtype=torch.float32, device=x.device
                            )
                        self._asymmetric_group_accumulate(
                            activations,
                            weight,
                            scale[group],
                            offset[group],
                            output,
                            accumulate=not first,
                        )
            else:
                scratch = None
                perm = self.int8_input_perm
                identity_perm = perm is None or self._input_perm_is_identity
                for group, start, length, width, begin in self._group_plan:
                    panel = self.int8_weight_gnk[
                        begin:begin + self.out_features * width
                    ].view(self.out_features, width)
                    if full is not None:
                        piece = full[:, start:start + length]
                        activations = (
                            piece
                            if length == width
                            else F.pad(piece, (0, width - length))
                        )
                    else:
                        if scratch is None:
                            scratch = torch.empty(
                                (rows, self.group_width), dtype=torch.float32, device=x.device
                            )
                        if identity_perm:
                            piece = x2d[:, start:start + length]
                        else:
                            piece = x2d.index_select(1, perm[start:start + length])
                        activations = scratch[:, :width]
                        if length == width:
                            activations.copy_(piece)
                        else:
                            activations[:, :length].copy_(piece)
                            activations[:, length:].zero_()
                    if offset is None:
                        output = self._symmetric_group_accumulate(
                            activations,
                            panel,
                            scale[group],
                            output,
                            accumulate=output is not None,
                        )
                    else:
                        first = output is None
                        if output is None:
                            output = torch.empty(
                                rows, self.out_features, dtype=torch.float32, device=x.device
                            )
                        self._asymmetric_group_accumulate(
                            activations,
                            panel,
                            scale[group],
                            offset[group],
                            output,
                            accumulate=not first,
                        )
            if output is None:
                output = torch.zeros(
                    (rows, self.out_features), dtype=torch.float32, device=x.device
                )
            output = output.reshape(out_shape)
            if bias is not None:
                output.add_(bias.float())
            return output.to(x.dtype)


class TorchInt8Linear(GPTQQuantLinear):
    # Keep auto-selection unchanged; this kernel is enabled via explicit backend selection.



    # CPU, torch 2.16.0.dev20261021+cpu: eager=True, graph_breaks=0,
    # dynamo/aot_eager/inductor all reach it. `_refresh_int8_runtime` used to
    # break dynamo on `tensor.is_inference()` in its source signature and on the
    # module `RLock` in its cold rebuild; a traced forward now reads the
    # `post_init()`-built INT8 module instead. CPU-only, so no CUDA-graph
    # capture applies.
    FUSION_LAYOUT = FusionKernelSpec("int8", shared_input_index=INT8_INPUT_PERM_BUFFER_NAME, zero_name=None, weight_name='int8_weight_gnk', scale_name='int8_group_scale', fields=('_int8_group_lengths',))
    TRAITS = frozenset({
        KERNEL_TRAIT.REQUIRES_FORMAT_V2,
        KERNEL_TRAIT.GROUPED,
        KERNEL_TRAIT.PACKED_GROUPED,
    })
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.AUTO_PADDING,
        KERNEL_FEATURE.BACKEND_SELECTION,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.GPTQ_TORCH_INT8,),
        methods=(METHOD.GPTQ,),
        formats={FORMAT.GPTQ: 0, FORMAT.GPTQ_V2: 0},
        bits=(8,),
        group_sizes=(-1, 16, 32, 64, 128),
        desc_act=(True, False),
        sym=(True, False),
        in_features_divisible_by=(1,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.CPU,),
        platforms=(PLATFORM.LINUX, PLATFORM.WIN32),
        pack_dtypes=(torch.int32,),
        adapters=(Lora,),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
        compile_level=COMPILE_LEVEL.INDUCTOR,
        compile_eager_reason="static-cache generate() auto-compile stays off: no CPU win was measured "
            "for this kernel in this change; the INDUCTOR level is opt-in via "
            "optimize() (#4984 policy unchanged).",
    )

    QUANT_TYPE = "torch_int8"
    GPTQ_BUFFER_NAMES = ("qzeros", "qweight", "g_idx", "scales")
    UNPACK_BUFFER_NAMES = ("wf_unsqueeze_zero", "wf_unsqueeze_neg_one")

    def __init__(
        self,
        bits: int,
        group_size: int,
        desc_act: bool,
        sym: bool,
        in_features: int,
        out_features: int,
        bias: bool = False,
        pack_dtype: torch.dtype = torch.int32,
        adapter: Adapter = None,
        register_buffers: bool = True,
        **kwargs,
    ):
        super().__init__(
            bits=bits,
            group_size=group_size,
            sym=sym,
            desc_act=desc_act,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            pack_dtype=pack_dtype,
            backend=kwargs.pop("backend", BACKEND.GPTQ_TORCH_INT8),
            adapter=adapter,
            register_buffers=register_buffers,
            **kwargs,
        )
        self.dequant_dtype = torch.int16 if self.bits == 8 else torch.int8
        self.int8_module: Optional[Int8PackedModule] = None
        self._int8_source_signature = None
        # ``(shape, dtype)`` of a checkpoint ``qweight`` released after
        # ``transform_cpu`` proved the INT8 group layout rebuilds it exactly.
        # ``None`` means the live buffer is authoritative (or still resident).
        self._int8_dropped_qweight = None

    @classmethod
    def validate_once(cls) -> Tuple[bool, Optional[Exception]]:
        if not _has_int8_mm_op():
            return False, ImportError("aten::_weight_int8pack_mm is unavailable in this PyTorch build.")
        return True, None

    @classmethod
    def _validate(cls, bits=8, **kwargs):
        try:
            _require_native_int8(bits)
        except NotImplementedError as error:
            return False, error
        return super()._validate(bits=bits, **kwargs)

    def post_init(self):
        super().post_init()
        # The GPTQ tensors are the checkpoint. Native INT8 is a derived,
        # non-persistent runtime layout; once it proves it can rebuild the
        # checkpoint words exactly, the full-size ``qweight`` copy is released
        # (#5718). It is rebuilt for ``state_dict()``/save and before a
        # re-transform, so only one copy of the 8-bit codes stays resident.
        self.transform_cpu(dtype=torch.float32)
        self.optimize()

    def _source_signature(self):
        if self._checkpoint_qweight() is not None:
            return tuple(
                tensor_cache_key(getattr(self, name, None)) for name in self.GPTQ_BUFFER_NAMES
            )
        # The INT8 layout is the only resident copy of the codes, so it is the
        # source: an edit to the runtime buffers or to the small affine
        # metadata must invalidate the binding exactly like a qweight edit.
        return (
            "int8",
            tuple(
                tensor_cache_key(getattr(self, name, None))
                for name in (
                    INT8_WEIGHT_BUFFER_NAME,
                    INT8_GROUP_SCALE_BUFFER_NAME,
                    INT8_GROUP_OFFSET_BUFFER_NAME,
                    INT8_GROUP_OFFSETS_BUFFER_NAME,
                    INT8_INPUT_PERM_BUFFER_NAME,
                    "scales",
                    "qzeros",
                    "g_idx",
                )
            ),
        )

    def clear_weight_cache(self):
        """Invalidate the derived INT8 binding after a source edit or load."""
        self._int8_source_signature = None
        self.int8_module = None

    def _refresh_int8_runtime(self):
        if getattr(self, "_int8_fusion_view", False):
            return self.int8_module
        if dynamo_is_compiling():
            # ``_source_signature`` reads `is_inference`/`_version`/`data_ptr`
            # (hard dynamo graph breaks), and the cold rebuild takes a module
            # ``RLock`` and rewrites the derived INT8 buffers, which a graph
            # must not do. ``post_init()`` already built the runtime module, so
            # a traced forward only reads it.
            if self.int8_module is not None:
                return self.int8_module
            raise RuntimeError(
                "TorchInt8Linear was compiled before its INT8 runtime layout was built; "
                "load the checkpoint (post_init) before torch.compile."
            )
        signature = self._source_signature()
        if self.int8_module is not None and signature == self._int8_source_signature:
            return self.int8_module
        # A post-load first forward can run from several free-threaded workers.
        # Serialize only this cold rebuild; steady-state forwards remain lock-free.
        with _INT8_REBUILD_LOCK:
            signature = self._source_signature()
            if self.int8_module is not None and signature == self._int8_source_signature:
                return self.int8_module
            self._publish_int8_runtime()
            return self.int8_module

    def _publish_int8_runtime(self):
        """Repack the current checkpoint into the derived INT8 runtime.

        Must run at an eager boundary: the caller holds ``_INT8_REBUILD_LOCK``
        (or the re-entrant ``_cpu_transform_lock``) because a traced graph
        cannot rewrite module state. Publishing here keeps the binding current
        across load/move transitions so a compiled caller never observes the
        empty ``clear_weight_cache()`` window.
        """
        if self._checkpoint_qweight() is None:
            self._materialize_checkpoint_qweight()
        if not self._has_all_gptq_buffers():
            raise RuntimeError("TorchInt8Linear missing GPTQ checkpoint buffers for native INT8 conversion.")
        self.transform_cpu(dtype=torch.float32)

    def _has_all_gptq_buffers(self, qweight: Optional[torch.Tensor] = None) -> bool:
        weight = self._checkpoint_qweight() if qweight is None else qweight
        if weight is None:
            return False
        return all(
            getattr(self, name, None) is not None
            for name in self.GPTQ_BUFFER_NAMES
            if name != "qweight"
        )

    def _checkpoint_qweight(self) -> Optional[torch.Tensor]:
        """Return the resident checkpoint ``qweight``, if one is materialized."""
        weight = self._buffers.get("qweight")
        return weight if isinstance(weight, torch.Tensor) else None

    def _int8_rebuild_plan(self) -> dict:
        """Validate the runtime INT8 layout and return shared inverse metadata."""
        int8_weight = getattr(self, INT8_WEIGHT_BUFFER_NAME, None)
        group_scale = getattr(self, INT8_GROUP_SCALE_BUFFER_NAME, None)
        if int8_weight is None or group_scale is None:
            raise RuntimeError(
                "TorchInt8Linear cannot rebuild qweight without its INT8 group layout."
            )
        panels = _group_panels(
            int8_weight,
            group_offsets=getattr(self, INT8_GROUP_OFFSETS_BUFFER_NAME, None),
            group_widths=getattr(self, "_int8_group_widths", None),
            group_lengths=getattr(self, "_int8_group_lengths", None),
            out_features=self.out_features,
        )
        keep = sum(length for _, _, length, _, _ in panels)
        if self.in_features is not None:
            keep = min(keep, self.in_features)
        input_perm = getattr(self, INT8_INPUT_PERM_BUFFER_NAME, None)
        inverse_input_perm = None if input_perm is None else torch.argsort(input_perm.long(), stable=True)
        return {
            "panels": panels,
            "keep": keep,
            "inverse_input_perm": inverse_input_perm,
        }

    def _rebuild_qweight_columns(
        self,
        column_start: int,
        column_stop: int,
        *,
        plan: dict,
        descriptor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Rebuild one output-column slice of the checkpoint ``qweight`` words.

        The slice is a pure storage inverse, so every packed byte is compared
        exactly. Widening only this slice's codes bounds the transient memory
        of the release verification (#5835).
        """
        int8_weight = getattr(self, INT8_WEIGHT_BUFFER_NAME, None)
        shape, dtype = descriptor
        word_rows, out_features = int(shape[0]), int(shape[1])
        if self.out_features != out_features:
            raise RuntimeError(
                f"INT8 layout has {self.out_features} output features, qweight expects {out_features}"
            )

        column_count = column_stop - column_start
        # Stored codes are ``code - 128``; add the residual zero back so the
        # words hold the checkpoint's unsigned 8-bit values. Each group's
        # panel is ``[width, output]``; only its real ``length`` rows are
        # logical, and empty groups have no panel at all (#5824).
        pieces = []
        for _, _, length, _, panel in plan["panels"]:
            # ``panel`` is ``[output, width]``; slice the requested output
            # columns, then transpose so contraction rows lead the checkpoint
            # word order, and keep only the group's real rows.
            codes = panel[column_start:column_stop, :].t()
            pieces.append(codes[:length])
        rows = (
            torch.cat(pieces, dim=0)
            if pieces
            else torch.zeros((0, column_count), dtype=torch.int32, device=int8_weight.device)
        )
        rows = rows[: plan["keep"]]
        if plan["inverse_input_perm"] is not None:
            rows = rows.index_select(0, plan["inverse_input_perm"])

        # Export writes directly into its final slice. Release verification
        # still needs an independent tile to compare with the checkpoint.
        if out is None:
            out = torch.empty((word_rows, column_count), dtype=dtype, device=rows.device)
        words = out.zero_()
        pack_factor = int(self.pack_factor)
        full_words = min(rows.shape[0] // pack_factor, word_rows)
        if full_words:
            grouped = rows[: full_words * pack_factor].reshape(
                full_words, pack_factor, column_count
            )
            # Keep group assembly and inverse permutation in signed bytes.
            # Widen only the current lane before restoring the unsigned code.
            for lane in range(pack_factor):
                field = grouped[:, lane, :].to(torch.int32, copy=True)
                words[:full_words].bitwise_or_(field.add_(128).bitwise_left_shift_(self.bits * lane))
                del field
        tail = rows[full_words * pack_factor:]
        if tail.shape[0]:
            if full_words >= word_rows:
                raise RuntimeError(
                    "INT8 layout has more input channels than the checkpoint qweight can hold"
                )
            packed_tail = torch.zeros(column_count, dtype=dtype, device=rows.device)
            for lane in range(tail.shape[0]):
                packed_tail.bitwise_or_((tail[lane].int() + 128) << (self.bits * lane))
            words[full_words] = packed_tail
        return words

    def _rebuild_tile_columns(self, plan: dict, out_features: int) -> int:
        """Output columns to rebuild at once under the transient-memory budget."""
        rows = max(1, int(plan["keep"]))
        columns = _INT8_REBUILD_TILE_BYTES // (rows * 4)
        return max(1, min(int(out_features), columns))

    def _rebuild_checkpoint_qweight(self, descriptor=None) -> torch.Tensor:
        """Rebuild the checkpoint ``qweight`` words from the INT8 runtime layout.

        The group layout is a pure storage repack: each stored byte is the
        checkpoint's own code minus 128, permuted into group order and padded
        to the kernel's contraction alignment. Inverting it therefore
        reproduces the checkpoint words exactly. ``_maybe_drop_checkpoint_qweight``
        verifies that against the live tensor before releasing it, so an
        unexpected layout keeps its resident copy instead of exporting garbage.
        The inverse is assembled one bounded output-column slice at a time.
        """
        descriptor = descriptor or getattr(self, "_int8_dropped_qweight", None)
        if descriptor is None:
            raise RuntimeError(
                "TorchInt8Linear has no released qweight and no INT8 layout to rebuild it from."
            )
        plan = self._int8_rebuild_plan()
        int8_weight = getattr(self, INT8_WEIGHT_BUFFER_NAME, None)
        shape, dtype = descriptor
        word_rows, out_features = int(shape[0]), int(shape[1])
        words = torch.empty((word_rows, out_features), dtype=dtype, device=int8_weight.device)
        tile = self._rebuild_tile_columns(plan, out_features)
        for start in range(0, out_features, tile):
            stop = min(start + tile, out_features)
            self._rebuild_qweight_columns(
                start, stop, plan=plan, descriptor=descriptor, out=words[:, start:stop]
            )
        return words

    def _materialize_checkpoint_qweight(self) -> bool:
        """Publish a released checkpoint ``qweight`` buffer again."""
        descriptor = getattr(self, "_int8_dropped_qweight", None)
        if descriptor is None:
            return self._checkpoint_qweight() is not None
        tensor = self._rebuild_checkpoint_qweight(descriptor=descriptor)
        # Publish the tensor before clearing the descriptor so a reader never
        # observes neither source.
        self._buffers["qweight"] = tensor
        self._int8_dropped_qweight = None
        return True

    def _maybe_drop_checkpoint_qweight(self) -> bool:
        """Release the checkpoint words once the INT8 layout rebuilds them exactly.

        Fails closed: any shape/value mismatch keeps both copies, so a layout
        this build cannot invert is never what a save emits. Verification walks
        bounded output-column slices so a wide layer never needs the whole
        widened inverse resident at once (#5835).
        """
        weight = self._checkpoint_qweight()
        if weight is None:
            return False
        descriptor = (tuple(weight.shape), weight.dtype)
        try:
            plan = self._int8_rebuild_plan()
            tile = self._rebuild_tile_columns(plan, weight.shape[1])
            for start in range(0, weight.shape[1], tile):
                stop = min(start + tile, weight.shape[1])
                rebuilt = self._rebuild_qweight_columns(
                    start, stop, plan=plan, descriptor=descriptor
                )
                if not torch.equal(rebuilt, weight[:, start:stop]):
                    return False
                # Drop the verified words before constructing the next tile.
                del rebuilt
        except Exception:
            return False
        # Publish the descriptor before dropping the buffer so a concurrent
        # reader never sees a missing tensor without a rebuild recipe.
        self._int8_dropped_qweight = descriptor
        self._buffers["qweight"] = None
        return True

    def materialize_checkpoint_layout_for_export(self) -> bool:
        """Publish a released checkpoint ``qweight`` so an export can see it."""
        if getattr(self, "_int8_fusion_view", False):
            # A fused executor concatenates several layers' codes; its copied
            # descriptor only describes the first source, so it is not a
            # checkpoint and has no single qweight to publish.
            return False
        if getattr(self, "_int8_dropped_qweight", None) is None:
            return False
        return self._materialize_checkpoint_qweight()

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        with self._cpu_transform_lock:
            super()._save_to_state_dict(destination, prefix, keep_vars)
            descriptor = getattr(self, "_int8_dropped_qweight", None)
            if descriptor is None or getattr(self, "_int8_fusion_view", False):
                return
            tensor = self._rebuild_checkpoint_qweight(descriptor=descriptor)
            destination[prefix + "qweight"] = tensor if keep_vars else tensor.detach()

    def _load_from_state_dict(self, *args, **kwargs):
        # A strict load needs the checkpoint ``qweight`` slot to exist; rebuild
        # it before the copy so loading still works after ``post_init``
        # released it. The lock is re-entrant and the base hook clears the
        # derived runtime cache after the copy.
        with self._cpu_transform_lock:
            self._materialize_checkpoint_qweight()
            bound = self.int8_module is not None and not getattr(self, "_int8_fusion_view", False)
            result = super()._load_from_state_dict(*args, **kwargs)
            if bound:
                # Republish at this eager boundary. A compiled forward cannot
                # run the signature refresh, so leaving the binding empty would
                # make the next compiled call raise after a strict reload.
                with _INT8_REBUILD_LOCK:
                    self._publish_int8_runtime()
            return result

    def _delete_attr_if_exists(self, attr_name: str):
        if hasattr(self, attr_name):
            delattr(self, attr_name)

    def _ensure_unpack_buffers(self):
        if (
            hasattr(self, "wf_unsqueeze_zero")
            and hasattr(self, "wf_unsqueeze_neg_one")
            and self.wf_unsqueeze_zero is not None
            and self.wf_unsqueeze_neg_one is not None
        ):
            return

        if self.bits not in [2, 4, 8]:
            raise NotImplementedError("TorchInt8Linear unpack only supports bits in [2, 4, 8].")

        wf = torch.tensor(list(range(0, self.pack_dtype_bits, self.bits)), dtype=torch.int32).unsqueeze(0)
        weight = self._checkpoint_qweight()
        device = weight.device if weight is not None else self.scales.device
        wf_zero = wf.unsqueeze(0).to(device=device)
        wf_neg_one = wf.unsqueeze(-1).to(device=device)

        if "wf_unsqueeze_zero" not in self._buffers:
            self.register_buffer("wf_unsqueeze_zero", wf_zero, persistent=False)
        else:
            self.wf_unsqueeze_zero = wf_zero

        if "wf_unsqueeze_neg_one" not in self._buffers:
            self.register_buffer("wf_unsqueeze_neg_one", wf_neg_one, persistent=False)
        else:
            self.wf_unsqueeze_neg_one = wf_neg_one

    def _drop_unpack_buffers(self):
        for name in self.UNPACK_BUFFER_NAMES:
            self._delete_attr_if_exists(name)

    def dequantize_weight(self, num_itr: int = 1):
        if num_itr != 1:
            raise NotImplementedError("TorchInt8Linear dequantize_weight only supports num_itr == 1.")
        # Explicit dequantized export still reflects the native INT8 runtime
        # when it is current; conversion always decodes the GPTQ source below.
        if self.int8_module is not None and self._int8_source_signature == self._source_signature():
            dequantized = _cached_int8_dequantize(self)
            if dequantized is not None:
                return dequantized
        return self._dequantize_gptq_source_weight()

    def _dequantize_gptq_source_weight(self):
        qweight = self._checkpoint_qweight()
        if qweight is None:
            # The checkpoint words are derived data now; rebuild them for this
            # explicit decode instead of keeping a second full-size copy.
            qweight = self._rebuild_checkpoint_qweight()
        if not self._has_all_gptq_buffers(qweight=qweight):
            raise RuntimeError("TorchInt8Linear missing GPTQ buffers for dequantization.")

        self._ensure_unpack_buffers()

        # Shared with `PackableQuantLinear.unpack_zero_points`: the packed zero
        # words hold ceil(out_features / pack_factor) lanes, so a non-aligned
        # output width decodes padding lanes that must be cropped here.
        zeros = unpack_qzero_lanes(
            self.qzeros,
            self.wf_unsqueeze_zero,
            pack_factor=self.pack_factor,
            maxq=self.maxq,
            dtype=self.dequant_dtype,
            out_features=self.out_features,
        )

        # A final packed word can include padding (K=17 stores 20 rows).
        available = qweight.shape[0] * self.pack_factor
        if available < self.in_features:
            raise RuntimeError(
                "TorchInt8Linear GPTQ buffers decode fewer channels than "
                f"in_features: got {available} rows for in_features={self.in_features}."
            )

        groups = _normalize_g_idx(self.g_idx, int(self.scales.shape[0]))
        # Match the runtime layout's FP32 affine arithmetic for FP16 scales.
        scale_dtype = torch.promote_types(self.scales.dtype, torch.float32)
        scales = self.scales.to(scale_dtype)
        # Bound the shift, expanded scales and zero points by decoding complete
        # packed rows at a time. Only the returned dense weight spans all rows.
        columns = qweight.shape[1]
        chunk = max(1, _INT8_TRANSFORM_CHUNK_BYTES // max(1, 4 * self.pack_factor * columns))
        result = scales.new_empty((self.in_features, columns))
        for start in range(0, qweight.shape[0], chunk):
            first = start * self.pack_factor
            if first >= self.in_features:
                break
            stop = min(first + chunk * self.pack_factor, self.in_features)
            weight = torch.bitwise_right_shift(
                qweight[start:start + chunk].unsqueeze(1), self.wf_unsqueeze_neg_one
            ).to(self.dequant_dtype).bitwise_and_(self.maxq)
            weight = weight.flatten(0, 1)[:stop - first]
            index = groups[first:stop]
            # Center the private INT16 tile before expanding scales. Cast
            # directly into the result slice to avoid another FP32 product.
            weight.sub_(zeros[index])
            decoded = result[first:stop]
            decoded.copy_(weight)
            decoded.mul_(scales[index])
            del weight
        return result

    @torch.inference_mode()
    def pack_block(
        self,
        linear: nn.Module,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        g_idx: torch.Tensor,
        block_in: int = 8192,
        workers: int = 1,
    ):
        raise NotImplementedError(
            "TorchInt8Linear is not packable. Load GPTQ 8-bit tensors and let post_init() convert to int8."
        )

    def pack(
        self,
        linear: nn.Module,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        g_idx: torch.Tensor,
        block_in: int = 8192,
        workers: int = 1,
    ):
        raise NotImplementedError(
            "TorchInt8Linear is not packable. Load GPTQ 8-bit tensors and let post_init() convert to int8."
        )

    def transform_cpu(self, dtype: torch.dtype):
        _require_native_int8(self.bits)
        if self._checkpoint_qweight() is None:
            # A cold refresh after the checkpoint copy was released rebuilds it
            # from the current INT8 codes first; it is dropped again below.
            self._materialize_checkpoint_qweight()
        if not self._has_all_gptq_buffers():
            raise RuntimeError("TorchInt8Linear missing GPTQ checkpoint buffers for native INT8 conversion.")
        self._ensure_unpack_buffers()

        num_groups = int(self.scales.shape[0])
        groups = _normalize_g_idx(self.g_idx, num_groups)
        group_lengths, _ = _group_layout(groups, num_groups)
        packed_channels = sum(group_lengths)
        if packed_channels != self.in_features:
            raise NotImplementedError(
                "TorchInt8Linear requires exactly one g_idx entry per input channel; "
                f"got {packed_channels} entries for in_features={self.in_features}."
            )

        # Channels are stored group-contiguously so one kernel launch per
        # quantization group covers every channel of that group. Stable sorting
        # keeps the relative order inside a group and makes the mapping exactly
        # invertible for dequantization and export.
        input_perm = torch.argsort(groups, stable=True)
        group_widths = _group_panel_widths(group_lengths)
        uniform = len(set(group_widths)) == 1
        width = group_widths[0]
        packed_rows = int(self.qweight.shape[0])
        pack_factor = int(self.pack_factor)
        chunk_rows = max(
            1, _INT8_TRANSFORM_CHUNK_BYTES // (pack_factor * self.out_features * 4)
        )
        # Whole, already ordered panels can be filled in their final storage.
        # Oversized panels accept consecutive column slices from each tile.
        panel_rows = width // pack_factor
        ordered = (
            packed_rows == (self.in_features + pack_factor - 1) // pack_factor
            and torch.equal(input_perm, torch.arange(self.in_features))
        )
        direct = (
            ordered and uniform and group_lengths == group_widths
            and panel_rows > 0 and width % pack_factor == 0
        )
        group_offsets = None
        if direct:
            # Prefer half-size tiles to bound the simultaneous shift and byte buffers.
            if panel_rows <= chunk_rows:
                chunk_rows = max(panel_rows, chunk_rows // 2)
                chunk_rows -= chunk_rows % panel_rows
            grouped_codes = torch.empty((num_groups, self.out_features, width), dtype=torch.int8)
        elif ordered:
            # Ordered channels advance monotonically through the flat panels.
            grouped_codes = torch.empty(self.out_features * sum(group_widths), dtype=torch.int8)
            if not uniform:
                group_offsets = torch.tensor((0, *group_widths), dtype=torch.int64).cumsum(0)
                group_offsets.mul_(self.out_features)
            group = column = offset = 0
        else:
            inverse_perm = torch.argsort(input_perm, stable=True)
            ordered_codes = torch.empty((self.in_features, self.out_features), dtype=torch.int8)
        for row_start in range(0, packed_rows, chunk_rows):
            row_stop = min(row_start + chunk_rows, packed_rows)
            channel_start = row_start * pack_factor
            if channel_start >= self.in_features:
                break
            channel_stop = min(row_stop * pack_factor, self.in_features)
            # The shift owns its INT32 storage. Mask and center there so
            # the only other live code tile is the final signed byte cast.
            shifted = torch.bitwise_right_shift(
                torch.unsqueeze(self.qweight[row_start:row_stop], 1).expand(
                    -1, pack_factor, -1
                ),
                self.wf_unsqueeze_neg_one,
            ).reshape(-1, self.out_features)
            shifted = shifted[: channel_stop - channel_start]
            signed = shifted.bitwise_and_(self.maxq).sub_(128).to(torch.int8)
            if direct and panel_rows > chunk_rows:
                # A tile narrower than one panel can cross at most one boundary.
                group, column = divmod(channel_start, width)
                count = min(width - column, channel_stop - channel_start)
                grouped_codes[group, :, column:column + count].copy_(signed[:count].T)
                remaining = channel_stop - channel_start - count
                if remaining:
                    grouped_codes[group + 1, :, :remaining].copy_(signed[count:].T)
            elif direct:
                panels = grouped_codes[row_start // panel_rows:row_stop // panel_rows]
                panels.copy_(signed.view(-1, width, self.out_features).transpose(1, 2))
                del panels
            elif ordered:
                start = 0
                while start < signed.shape[0]:
                    length, width = group_lengths[group], group_widths[group]
                    end = offset + self.out_features * width
                    panel = grouped_codes[offset:end].view(self.out_features, width)
                    count = min(length - column, signed.shape[0] - start)
                    panel[:, column:column + count].copy_(signed[start:start + count].T)
                    start += count
                    column += count
                    # Empty groups also advance here without consuming channels.
                    if column == length:
                        if length < width:
                            panel[:, length:].fill_(-128)
                        group += 1
                        offset = end
                        column = 0
            else:
                ordered_codes.index_copy_(0, inverse_perm[channel_start:channel_stop], signed)
            del shifted, signed
        # Each group only stores its own kernel-aligned width. A common width
        # keeps the single dense ``[G, N, W]`` tensor; unequal widths use one
        # flat buffer with per-group element offsets, so a short or empty group
        # cannot inflate every other group (#5824).
        if ordered and uniform and not direct:
            # The tile writer already filled each panel's padding. Restore
            # the dense runtime shape without allocating another code plane.
            grouped_codes = grouped_codes.view(num_groups, self.out_features, group_widths[0])
        elif not ordered:
            if uniform and group_lengths == group_widths:
                grouped_codes = ordered_codes.reshape(
                    num_groups, group_widths[0], self.out_features
                ).permute(0, 2, 1)
            else:
                # Transpose directly into the final panels. Retaining per-group
                # contiguous copies until cat would cost another full INT8 plane.
                grouped_codes = ordered_codes.new_empty(self.out_features * sum(group_widths))
                element_offsets = [0]
                start = 0
                for length, width in zip(group_lengths, group_widths):
                    end = element_offsets[-1] + self.out_features * width
                    panel = grouped_codes[element_offsets[-1]:end].view(self.out_features, width)
                    panel[:, :length].copy_(ordered_codes[start:start + length].T)
                    if length < width:
                        panel[:, length:].fill_(-128)
                    start += length
                    element_offsets.append(end)
                if uniform:
                    grouped_codes = grouped_codes.view(num_groups, self.out_features, group_widths[0])
                else:
                    group_offsets = torch.tensor(element_offsets, dtype=torch.int64)

            grouped_codes = grouped_codes.contiguous()
            del ordered_codes, inverse_perm
        del groups

        # Defer zero-point decoding until the weight tiles are gone.
        # See `_dequantize_gptq_source_weight`: the shared decode drops the
        # packed lanes that pad the output axis past `out_features`.
        zeros = unpack_qzero_lanes(
            self.qzeros,
            self.wf_unsqueeze_zero,
            pack_factor=self.pack_factor,
            maxq=self.maxq,
            dtype=self.dequant_dtype,
            out_features=self.out_features,
        )
        group_scale = self.scales.float().contiguous()
        # ``scale * (code - zero) == scale * (code - 128) + scale * (128 - zero)``
        offset = (128.0 - zeros.float()) * group_scale
        group_offset = None if bool((offset == 0).all()) else offset.contiguous()

        _write_group_buffers(
            self,
            int8_weight_gnk=grouped_codes,
            group_scale=group_scale,
            group_offset=group_offset,
            input_perm=input_perm,
            group_lengths=group_lengths,
            dtype=dtype,
            group_offsets=group_offsets,
            group_widths=None if group_offsets is None else group_widths,
        )
        self._drop_unpack_buffers()
        # Verification only needs the installed buffers.
        del grouped_codes, zeros, offset
        # Release the full-size checkpoint copy only after its inverse has been
        # proven against the live bytes (#5718). ``_bind_int8_runtime`` records
        # the post-release source signature so steady-state forwards hit.
        self._maybe_drop_checkpoint_qweight()
        self._bind_int8_runtime()

    def _bind_int8_runtime(self):
        """Bind the executor to the current derived group buffers."""
        group_offsets = getattr(self, INT8_GROUP_OFFSETS_BUFFER_NAME, None)
        group_widths = getattr(self, "_int8_group_widths", None)
        self.int8_module = Int8PackedModule(
            self.int8_weight_gnk,
            self.int8_group_scale,
            self.int8_group_offset,
            self.int8_input_perm,
            getattr(self, "_int8_group_lengths", None),
            group_offsets=group_offsets,
            group_widths=None if group_offsets is None else group_widths,
            out_features=self.out_features,
        ).eval()
        self._int8_source_signature = self._source_signature()
        return self.int8_module

    def transform(self, dtype: torch.dtype, device: str):
        if device != "cpu":
            raise NotImplementedError("TorchInt8Linear only supports CPU.")
        self.transform_cpu(dtype)

    def forward(self, x: torch.Tensor):
        _require_native_int8(self.bits)
        if self.training:
            raise NotImplementedError("TorchInt8Linear does not support training mode.")
        # Common decode path is 2D [M, K]. Skip reshape/out-shape overhead on this hot path.
        if x.dim() == 2:
            out = self._fused_op_forward(x, bias=self.bias)
            return finish_adapter(x, out, self.adapter)

        out_shape = x.shape[:-1] + (self.out_features,)
        x = x.reshape(-1, x.shape[-1])

        out = self._fused_op_forward(x, bias=self.bias).reshape(out_shape)
        return finish_adapter(x, out, self.adapter)

    @torch.no_grad
    def _fused_op_forward(
        self, x: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        if x.device.type != "cpu":
            raise NotImplementedError("TorchInt8Linear fused path is CPU-only.")
        int8_module = self._refresh_int8_runtime()
        if int8_module is None:
            raise RuntimeError("TorchInt8Linear int8 module is not initialized.")
        if dynamo_is_compiling() and not getattr(self, "_int8_fusion_view", False):
            # The eager signature check cannot run in a traced graph. Use the
            # live checkpoint affine terms so edited scales/zero points take
            # effect without a rebuild, while the codes stay in the derived
            # layout. A fusion view's copied checkpoint buffers describe only
            # the first source leaf, so it keeps the bound operands.
            group_scale, group_offset = _live_group_affine(self)
            return int8_module(
                x.contiguous(), bias=bias, group_scale=group_scale, group_offset=group_offset
            )
        return int8_module(x.contiguous(), bias=bias)


def dequantize_model(model: nn.Module, dtype: Optional[torch.dtype] = None):
    return dequantize_quantized_model(
        model,
        dtype,
        quantized_type=TorchInt8Linear,
        unsupported_backend_message=(
            "Only models loaded using TorchInt8Linear are supported "
            "for dequantization. Please load model using backend=BACKEND.GPTQ_TORCH_INT8 or "
            "use the dequantizer for the model's packed backend."
        ),
        decode_weight=lambda module, dtype: module.dequantize_weight(),
    )


__all__ = [
    "INT8_GROUP_OFFSET_BUFFER_NAME",
    "INT8_GROUP_SCALE_BUFFER_NAME",
    "INT8_INPUT_PERM_BUFFER_NAME",
    "INT8_SCALE_BUFFER_NAME",
    "INT8_WEIGHT_BUFFER_NAME",
    "Int8PackedModule",
    "TorchInt8Linear",
    "_cached_int8_dequantize",
    "_dequantize_group_layout",
    "_group_layout",
    "_has_int8_mm_op",
    "_normalize_g_idx",
    "_write_group_buffers",
    "dequantize_model",
]
