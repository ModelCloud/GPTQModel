# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Channel statistics, scale candidates, and replay scoring for AWQ.

The caller owns the original weights, quantization of scaled weights, and model replay.
"""

from __future__ import annotations

from typing import Callable, Iterable, Iterator, Sequence

import torch


#: AWQ's activation-aware scale search scores this many ratios in ``[0, 1)``.
AWQ_SCALE_GRID = 20
_AWQ_WEIGHT_STAT_TILE_ELEMENTS = 2 * 1024 * 1024
_AWQ_REPLAY_TILE_ELEMENTS = 1024 * 1024
_AWQ_ACTIVATION_WIDE_TILE_ELEMENTS = 1024 * 1024


class ScaleSearchError(ValueError):
    """Every candidate in the AWQ scale grid produced a non-finite loss."""

    def __init__(self, history: Sequence[torch.Tensor]):
        super().__init__(
            f"AWQ: scale search produced no finite reconstruction loss across "
            f"{len(history)} candidates; every replay output was NaN or infinite."
        )
        self.history = history


def wide_float64(value: torch.Tensor) -> torch.Tensor:
    """Return ``value`` in float64, on the host when the device has no float64.

    MPS has no float64 device support at all. Every operand that needs it here
    is a per-channel vector or a scalar, so the host round trip is a few
    hundred bytes; CUDA and CPU arithmetic is unchanged.
    """

    if value.device.type == "mps":
        # Two steps: the MPS copy path rejects a direct device+dtype change to
        # float64 ("Undefined type Double").
        return value.to(device="cpu").to(dtype=torch.float64)
    return value.to(dtype=torch.float64)


def activation_mean(x: torch.Tensor, chunk_rows: int) -> torch.Tensor:
    """Per-channel mean magnitude, reduced in FP32 one bounded chunk of rows at a time."""

    num_channels = x.shape[-1]
    x_flat = x.reshape(-1, num_channels)
    num_rows = x_flat.size(0)
    chunk_rows = max(min(chunk_rows, num_rows), 1)

    x_sum = torch.zeros(num_channels, dtype=torch.float32, device=x.device)
    # CUDA's L1 vector norm consumes a bounded reduction workspace instead of
    # materializing ``|x|`` for the whole chunk. Its L1 result is bitwise equal
    # to ``x.abs().sum(dim=0, dtype=float32)`` on CUDA; CPU keeps the exact
    # existing reduction because its vector norm uses a different summation.
    use_cuda_norm = x.device.type == "cuda"
    for start in range(0, num_rows, chunk_rows):
        end = min(start + chunk_rows, num_rows)
        chunk = x_flat[start:end]
        if use_cuda_norm:
            x_sum.add_(torch.linalg.vector_norm(chunk, ord=1, dim=0, dtype=torch.float32))
        else:
            x_sum += chunk.abs().sum(dim=0, dtype=torch.float32)

    if x.dtype in (torch.bfloat16, torch.float32) and bool(torch.isinf(x_sum).any()):
        # Finite magnitudes can overflow their FP32 sum while the mean is
        # representable. Retry in wider arithmetic with the same byte budget.
        wide_rows = (
            max(_AWQ_ACTIVATION_WIDE_TILE_ELEMENTS // num_channels, 1)
            if use_cuda_norm
            else max(chunk_rows // 2, 1)
        )
        sum_device = "cpu" if x.device.type == "mps" else x.device
        wide_sum = torch.zeros(num_channels, dtype=torch.float64, device=sum_device)
        for rows in x_flat.split(wide_rows):
            if use_cuda_norm:
                wide_sum.add_(rows.to(torch.float64).abs_().sum(dim=0))
            else:
                wide_sum.add_(wide_float64(rows).abs_().sum(dim=0))
        return wide_sum.div_(num_rows).to(device=x.device, dtype=x.dtype)

    return (x_sum / num_rows).to(x.dtype)


def weight_mean(
    weights: Sequence[torch.Tensor],
    group_sizes: int | Sequence[int],
) -> torch.Tensor:
    """Average normalized per-channel weight magnitude; members may live on different devices."""

    if not weights:
        raise ValueError("Expected at least one linear layer to compute the AWQ weight mean.")

    first_weight = weights[0].detach()
    num_channels = first_weight.shape[1]
    group_sizes = [group_sizes] * len(weights) if isinstance(group_sizes, int) else list(group_sizes)
    if len(group_sizes) != len(weights):
        raise ValueError("Expected one AWQ group size per linear layer.")

    # The complete dim-0 reduction can allocate scratch proportional to the
    # normalized matrix, and FP32 inputs otherwise copy the whole matrix just
    # to take magnitudes. Tile same-device floating-point groups and sum their
    # exact FP32 normalized values in FP64 before the final cast.
    bounded = (
        first_weight.device.type in ("cpu", "cuda")
        and all(
            weight.device == first_weight.device
            and weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
            for weight in weights
        )
        and any(weight.numel() > _AWQ_WEIGHT_STAT_TILE_ELEMENTS for weight in weights)
    )
    sum_dtype = torch.float64 if bounded else torch.float32
    w_sum = torch.zeros(num_channels, dtype=sum_dtype, device=first_weight.device)
    row_count = 0
    for index, (weight, configured_group_size) in enumerate(zip(weights, group_sizes)):
        weight = weight.detach()
        if weight.shape[1] != num_channels:
            raise ValueError(
                f"Expected consistent in_features across layers ({num_channels}), "
                f"got {weight.shape[1]} for weight {index}."
            )
        effective_group_size = configured_group_size if configured_group_size > 0 else num_channels
        if num_channels % effective_group_size != 0:
            raise ValueError(
                f"Expected in_features ({num_channels}) to be divisible by "
                f"group_size ({effective_group_size})."
            )

        rows = weight.shape[0]
        tile_rows = max(1, _AWQ_WEIGHT_STAT_TILE_ELEMENTS // num_channels) if bounded else max(1, rows)
        for tile in weight.split(tile_rows, dim=0):
            weight_abs = tile.to(dtype=torch.float32, copy=True).abs_()
            weight_view = weight_abs.reshape(tile.shape[0], -1, effective_group_size)
            weight_view.div_(weight_view.amax(dim=2, keepdim=True).add_(1e-6))
            # `to()` is a no-op on the accumulator's own device.
            w_sum += weight_abs.sum(dim=0, dtype=sum_dtype).to(w_sum.device)
            del weight_view, weight_abs
        row_count += rows

    if row_count == 0:
        return torch.zeros(num_channels, dtype=first_weight.dtype, device=first_weight.device)
    return (w_sum / row_count).to(first_weight.dtype)


def candidate_scales(
    x_mean: torch.Tensor,
    w_mean: torch.Tensor,
    *,
    n_grid: int = AWQ_SCALE_GRID,
    duo_scaling: bool = True,
) -> Iterator[torch.Tensor]:
    """Yield the AWQ grid: duo-scale ratios, ``1e-4`` guards, geometric mean, non-finite repair."""

    # Build the grid in float64. In the activation dtype, `max * min`
    # overflows for ordinary AWQ grids (FP16 saturates at 65504) and the
    # quotient then collapses every channel to zero. The wide temporary
    # also keeps an extreme BF16 channel from saturating before the
    # normalization, and a per-channel vector is tiny next to the replay.
    # MPS has no float64, so the vector widens on the host there.
    #
    # Only the exponents change per candidate, so widen both statistics and
    # resolve the output dtype once: rebuilding them inside the loop repeated
    # a host round-trip per candidate on MPS and a full vector cast elsewhere
    # (#8561).
    device = x_mean.device
    wide_x = wide_float64(x_mean)
    if duo_scaling:
        dtype = torch.result_type(x_mean, w_mean)
        wide_w = wide_float64(w_mean)
    else:
        dtype = x_mean.dtype

    for ratio in range(n_grid):
        ratio = ratio / n_grid
        if duo_scaling:
            scales = (
                wide_x.pow(ratio) / (wide_w.pow(1 - ratio) + 1e-4)
            ).clamp(min=1e-4)
        else:
            scales = wide_x.pow(ratio).clamp(min=1e-4).view(-1)
        scales = scales / (scales.max() * scales.min()).sqrt()
        scales = scales.to(device=device, dtype=dtype)
        # Underflow or a non-finite value from the cast must still leave a
        # usable positive scale; `nan_to_num_` alone leaves zero alone.
        scales = torch.where(
            torch.isfinite(scales) & (scales > 0),
            scales,
            torch.ones_like(scales),
        )
        yield scales


def search(
    objective: Callable[[torch.Tensor], torch.Tensor],
    candidates: Iterable[torch.Tensor],
) -> tuple[torch.Tensor, float, list[torch.Tensor]]:
    """Select the lowest finite loss; the running minimum stays on the device and
    uses strict ``<``, so the first candidate wins a tie and the scalar is read once."""

    history: list[torch.Tensor] = []
    best_scales = None
    best_error = None
    for scales in candidates:
        loss = objective(scales)
        history.append(loss)
        if best_error is None:
            best_error = torch.full((), float("inf"), dtype=loss.dtype, device=loss.device)
            # Later replacements update only the search-owned winner.
            best_scales = scales.clone()
            improved = loss < best_error
            torch.where(improved, loss, best_error, out=best_error)
        else:
            improved = loss < best_error
            torch.where(improved, loss, best_error, out=best_error)
            torch.where(improved, scales, best_scales, out=best_scales)

    best_error_value = best_error.item()
    if best_error_value == float("inf"):
        raise ScaleSearchError(history)

    return best_scales.detach().cpu(), best_error_value, history


def replay_mse(pairs: Iterable[tuple[torch.Tensor, torch.Tensor]], *, device, denominator_floor: int) -> torch.Tensor:
    """Reduce reference and quantized replay chunks in production scoring order."""
    # Keep the running sum on the device. The scale search reads only its
    # final winning score on the host.
    sq_sum = None
    total_elements = 0
    host_sq_sum = 0.0
    host_reduction = False
    for ref_chunk, int_w_output in pairs:
        # Subtraction in the replay dtype can round away a candidate's
        # advantage or overflow before the cast. The full FP16 range fits
        # FP32 subtraction and squaring. BF16 and FP32 need FP64 intermediates.
        # Reuse the widened reference chunk as scratch for both operations.
        if ref_chunk.device.type == "mps":
            # MPS has no float64, so even the `.double()` below is unavailable.
            # Widen to float32 (exact for FP16, the best available for BF16 and
            # FP32), reduce each chunk on the device, and accumulate the
            # per-chunk scalars in host float64 so the total keeps more range
            # than a float32 running sum.
            diff = ref_chunk.to(dtype=torch.float32, copy=True)
            host_sq_sum += float(diff.sub_(int_w_output).square_().sum().item())
            host_reduction = True
            total_elements += diff.numel()
            continue
        dtype = torch.float32 if ref_chunk.dtype == int_w_output.dtype == torch.float16 else torch.float64
        if ref_chunk.shape != int_w_output.shape or ref_chunk.numel() <= _AWQ_REPLAY_TILE_ELEMENTS:
            tiles = ((ref_chunk, int_w_output),)
        elif ref_chunk.is_contiguous() and int_w_output.is_contiguous():
            ref_flat = ref_chunk.view(-1)
            out_flat = int_w_output.view(-1)
            tiles = (
                (
                    ref_flat[start : start + _AWQ_REPLAY_TILE_ELEMENTS],
                    out_flat[start : start + _AWQ_REPLAY_TILE_ELEMENTS],
                )
                for start in range(0, ref_flat.numel(), _AWQ_REPLAY_TILE_ELEMENTS)
            )
        else:
            leading = ref_chunk.shape[0]
            row_elements = ref_chunk.numel() // max(leading, 1)
            if leading and row_elements <= _AWQ_REPLAY_TILE_ELEMENTS:
                tile_rows = max(1, _AWQ_REPLAY_TILE_ELEMENTS // row_elements)
                tiles = (
                    (
                        ref_chunk[start : start + tile_rows].reshape(-1),
                        int_w_output[start : start + tile_rows].reshape(-1),
                    )
                    for start in range(0, leading, tile_rows)
                )
            else:
                # Broadcast or unusually strided operands keep the original
                # single-expression path; normal replay chunks are contiguous.
                tiles = ((ref_chunk, int_w_output),)
        for ref_tile, out_tile in tiles:
            diff = ref_tile.to(dtype=dtype, copy=True)
            tile_sq = diff.sub_(out_tile).square_().sum().double()
            sq_sum = tile_sq if sq_sum is None else sq_sum + tile_sq
            total_elements += diff.numel()
    if host_reduction:
        total = host_sq_sum + (float(sq_sum.item()) if sq_sum is not None else 0.0)
        return torch.tensor(total, dtype=torch.float64) / torch.tensor(
            max(total_elements, denominator_floor), dtype=torch.float64
        )
    if sq_sum is None:
        sq_sum = torch.zeros((), dtype=torch.float64, device=device)
    # A Python scalar denominator selects a CUDA division path that rounds
    # one ULP away from host IEEE division. A float64 device denominator
    # keeps the legacy loss exact.
    return sq_sum / torch.tensor(
        max(total_elements, denominator_floor),
        dtype=torch.float64,
        device=sq_sum.device,
    )
