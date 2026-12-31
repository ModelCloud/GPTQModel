# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from __future__ import annotations

import threading
import weakref
from collections import OrderedDict
from enum import Enum

import torch


class MaskKind(str, Enum):
    KEEP = "keep"
    ADDITIVE = "additive"


class MaskShapeError(ValueError):
    """Raised when a normalized keep mask does not match the expected ``(B, S)`` shape."""

    def __init__(self, actual_shape: tuple[int, ...], expected_shape: tuple[int, int]):
        self.actual_shape = tuple(int(dim) for dim in actual_shape)
        self.expected_shape = (int(expected_shape[0]), int(expected_shape[1]))
        super().__init__(
            f"attention_mask shape {self.actual_shape} does not match expected shape {self.expected_shape}"
        )


def _coerce_mask_kind(kind: MaskKind | str | None) -> MaskKind | None:
    if kind is None or isinstance(kind, MaskKind):
        return kind
    if isinstance(kind, str):
        try:
            return MaskKind(kind)
        except ValueError as exc:
            raise ValueError(
                f"Unsupported mask kind {kind!r}; expected 'keep', 'additive', or None."
            ) from exc
    raise TypeError(f"Unsupported mask kind type: {type(kind).__name__}")


def _resolve_expected_shape(
    seq_len: int | None,
    expected_shape: tuple[int, int] | None,
) -> tuple[int | None, tuple[int, int] | None]:
    if expected_shape is None:
        return seq_len, None
    if len(expected_shape) != 2:
        raise ValueError(f"expected_shape must have length 2, got {expected_shape!r}")
    normalized = (int(expected_shape[0]), int(expected_shape[1]))
    if seq_len is None:
        return normalized[1], normalized
    if int(seq_len) != normalized[1]:
        raise ValueError(f"seq_len {seq_len} does not match expected_shape {normalized}")
    return int(seq_len), normalized


def position_ids_from_mask(mask: torch.Tensor) -> torch.Tensor:
    """Number valid tokens along the sequence, using the generation convention for padding."""
    positions = mask.long().cumsum(-1) - 1
    return positions.masked_fill_(mask == 0, 1)


def is_compression_count_mask(mask: object, seq_len: int | None) -> bool:
    """Indexed decoder layers receive one integer prefix count per token boundary."""
    return (
        torch.is_tensor(mask) and seq_len is not None and mask.ndim == 2
        and mask.dtype == torch.long and mask.size(-1) == seq_len + 1
    )


# Calibration replay normalizes the *same* captured mask once per layer and
# once per batch. A quadratic additive mask such as ``[B, 1, S, S]`` costs a
# full-size wide reduction every time (1.2 ms and 192 MiB of scratch at
# ``[4, 1, 4096, 4096]``) even though its token-validity vector never changes.
# Memoize the small ``[B, S]`` result keyed by tensor identity, mutation
# version, sequence length and CUDA stream. Entries hold the mask weakly, so releasing the
# capture releases the cached vector too (#8379).
_KEEP_MASK_CACHE_MAX = 64
_KEEP_MASK_CACHE: "OrderedDict[tuple, tuple[weakref.ReferenceType, torch.Tensor]]" = OrderedDict()
_KEEP_MASK_CACHE_LOCK = threading.Lock()


def _keep_mask_cache_key(
    mask: torch.Tensor,
    seq_len: int | None,
    *,
    kind: MaskKind | None = None,
    expected_shape: tuple[int, int] | None = None,
    compression: bool = False,
) -> tuple:
    # The private cached clone is produced asynchronously. A distinct stream
    # cannot read it until that stream has produced its own entry.
    stream = torch.cuda.current_stream(mask.device).cuda_stream if mask.is_cuda else None
    return (
        id(mask),
        int(mask._version),
        mask.data_ptr(),
        tuple(mask.shape),
        mask.dtype,
        mask.device,
        seq_len,
        stream,
        kind,
        expected_shape,
        compression,
    )


def _cached_normalize_seq_mask(
    mask: torch.Tensor | dict[str, torch.Tensor | None],
    leaf: torch.Tensor,
    seq_len: int | None,
    *,
    kind: MaskKind | None = None,
    expected_shape: tuple[int, int] | None = None,
    allow_compression_counts: bool = False,
    compression: bool = False,
) -> torch.Tensor:
    key = _keep_mask_cache_key(
        leaf,
        seq_len,
        kind=kind,
        expected_shape=expected_shape,
        compression=compression,
    )
    with _KEEP_MASK_CACHE_LOCK:
        entry = _KEEP_MASK_CACHE.get(key)
        if entry is not None and entry[0]() is leaf:
            _KEEP_MASK_CACHE.move_to_end(key)
            return entry[1].clone()
        if entry is not None:
            # A stale identity (interpreter reuse) or version; drop it.
            del _KEEP_MASK_CACHE[key]

    if kind is None and expected_shape is None and not allow_compression_counts:
        keep = _normalize_seq_mask(mask, seq_len=seq_len)
    else:
        keep = _normalize_seq_mask(
            mask,
            seq_len=seq_len,
            kind=kind,
            expected_shape=expected_shape,
            allow_compression_counts=allow_compression_counts,
        )
    assert keep is not None  # only tensor leaves reach this path

    def _evict(ref: weakref.ReferenceType, key: tuple = key) -> None:
        with _KEEP_MASK_CACHE_LOCK:
            current = _KEEP_MASK_CACHE.get(key)
            if current is not None and current[0] is ref:
                del _KEEP_MASK_CACHE[key]

    try:
        ref = weakref.ref(leaf, _evict)
    except TypeError:  # pragma: no cover - tensors always support weakrefs
        return keep

    with _KEEP_MASK_CACHE_LOCK:
        if len(_KEEP_MASK_CACHE) >= _KEEP_MASK_CACHE_MAX:
            _KEEP_MASK_CACHE.popitem(last=False)
        # Store a private copy so a caller mutating the returned vector cannot
        # poison later replays.
        _KEEP_MASK_CACHE[key] = (ref, keep.clone())
    return keep


def normalize_seq_mask(
    mask: torch.Tensor | dict[str, torch.Tensor | None] | None,
    seq_len: int | None = None,
    *,
    kind: MaskKind | str | None = None,
    expected_shape: tuple[int, int] | None = None,
    allow_compression_counts: bool = False,
) -> torch.Tensor | None:
    """
    Normalize a variety of HF attention mask formats to a boolean keep-mask [B, S].
    True = keep (attended), False = drop (padding/fully-masked).

    Accepts typical HF forms:
      - [B, S] with 1/0
      - [B, 1, 1, S] 'extended' masks with {0 or positive} keep and {negative large} masked
      - [B, 1, S] (rare)
      - [B, T, T] causal masks and [B, H, Q, S] attention grids; a token is
        kept when at least one query in any head may attend to it.
    """
    resolved_kind = _coerce_mask_kind(kind)
    seq_len, expected_shape = _resolve_expected_shape(seq_len, expected_shape)
    is_dict_compression = isinstance(mask, dict) and mask.get("compression") is not None
    effective_compression = allow_compression_counts and is_compression_count_mask(mask, seq_len)
    compression = is_dict_compression or effective_compression

    leaf: torch.Tensor | None = mask if torch.is_tensor(mask) else None
    if isinstance(mask, dict):
        # Transformers 5.26 compressed attention supplies cumulative valid-token counts.
        leaf = mask.get("compression")
        if leaf is None:
            leaf = mask.get("sliding_attention")
    # Inference tensors have no mutation version. A shared cache entry
    # cannot distinguish a later in-place update to the same tensor.
    if leaf is not None and not leaf.is_inference():
        return _cached_normalize_seq_mask(
            mask,
            leaf,
            seq_len,
            kind=resolved_kind,
            expected_shape=expected_shape,
            allow_compression_counts=effective_compression,
            compression=compression,
        )

    if resolved_kind is None and expected_shape is None and not effective_compression:
        return _normalize_seq_mask(mask, seq_len=seq_len)
    return _normalize_seq_mask(
        mask,
        seq_len=seq_len,
        kind=resolved_kind,
        expected_shape=expected_shape,
        allow_compression_counts=effective_compression,
    )


def _normalize_seq_mask(
    mask: torch.Tensor | dict[str, torch.Tensor | None] | None,
    seq_len: int | None = None,
    *,
    kind: MaskKind | str | None = None,
    expected_shape: tuple[int, int] | None = None,
    allow_compression_counts: bool = False,
) -> torch.Tensor | None:
    resolved_kind = _coerce_mask_kind(kind)
    seq_len, expected_shape = _resolve_expected_shape(seq_len, expected_shape)

    def _finalize(result: torch.Tensor) -> torch.Tensor:
        result = result.to(dtype=torch.bool)
        if expected_shape is not None and tuple(result.shape) != expected_shape:
            raise MaskShapeError(tuple(result.shape), expected_shape)
        return result

    if isinstance(mask, dict):
        # Transformers 5.26 compressed attention supplies cumulative valid-token counts.
        counts = mask.get("compression")
        if counts is not None:
            if seq_len is not None:
                counts = counts[..., -(seq_len + 1):]
            return _finalize(counts.diff(dim=-1) > 0)
        mask = mask["sliding_attention"]
    if mask is None:
        return None

    if allow_compression_counts and is_compression_count_mask(mask, seq_len):
        return _finalize(mask.diff(dim=-1) > 0)

    m = mask
    # Convert numeric to bool 'keep' (HF tends to use >0 for keep; extended masks use big negatives for masked)
    if m.dtype != torch.bool:
        if resolved_kind is MaskKind.KEEP:
            m = m > 0
        elif resolved_kind is MaskKind.ADDITIVE:
            m = m >= 0
        else:
            # A floating-point mask (or any rank >= 3 mask) that is entirely zero
            # is the unpadded extended/additive form: additive masks encode
            # "attend" as 0 and "masked" as a large negative bias, so an all-zero
            # mask means "no padding at all". Without this rule the mask has no
            # negative sentinel, falls through to the 0/1 inference below, and
            # drops every token -- PanGu-alpha's `(1.0 - mask) * -10000.0` layer
            # input mask hits exactly this case (#5134). A 2-D integer 0/1 mask
            # keeps the opposite meaning: an all-zero row is all padding.
            zero_is_keep = m.is_floating_point() or m.dim() >= 3
            if m.device.type in {"cuda", "mps"}:
                has_negative = (m < 0).any()
                all_zero = ~m.any()
                additive = has_negative | (all_zero & bool(zero_is_keep))
                m = torch.where(additive, m >= 0, m > 0)
            elif torch.any(m < 0) or (zero_is_keep and not bool(m.any())):
                m = m >= 0
            else:
                m = m > 0

    # Squeeze broadcast dims to reach [B, S]
    if m.dim() == 4:
        if m.size(1) == 1:
            m = m[:, 0]
            m = m[:, 0, :] if m.size(1) == 1 else m.any(dim=1)
        else:
            m = m.any(dim=(1, 2))
    elif m.dim() == 3:
        if m.size(1) == 1:
            m = m[:, 0, :]  # [B, S]
        elif m.size(1) == m.size(2):
            # [B, T, T] causal mask without a singleton query dim. Collapse the
            # query axis the same way the [B, 1, T, T] branch does; flattening
            # would otherwise keep only the first query row.
            m = m.any(dim=1)
        else:
            raise ValueError(f"Unsupported attention_mask shape: {tuple(mask.shape)}")
    elif m.dim() == 2:
        pass  # already [B, S]
    else:
        # Fallback: try to flatten to [B, S] if seq_len is known
        if seq_len is not None and m.dim() > 2 and m.size(-1) == seq_len:
            m = m.reshape(m.size(0), -1)[..., :seq_len]
        else:
            raise ValueError(f"Unsupported attention_mask shape: {tuple(mask.shape)}")

    return _finalize(m)


def align_single_head_capture(
    x: torch.Tensor | None, keep_mask: torch.Tensor | None
) -> torch.Tensor | None:
    """Return an MLA latent capture as ``[B, S, ...]`` so a keep mask can match it.

    transformers' MLA attention expands the compressed KV latent as a
    single-head ``[B, 1, S, kv_lora_rank]`` tensor before calling ``kv_b_proj``
    (``modeling_deepseek_v2/v3``, ``glm4_moe_lite``, ``kimi_linear`` and
    siblings). Every capture hook matches a mask by its leading dims, so
    ``shape[:2]`` is ``(B, 1)`` and the padded positions of the whole layer went
    into that one projection's sample (#5389). Dropping the unit head axis
    makes the existing ``[B, S, ...]`` handling apply unchanged.

    Returns ``x`` untouched unless it is exactly a single-head 4-D capture whose
    batch and sequence dims describe ``keep_mask``; no copy is made.
    """

    if not torch.is_tensor(x) or not torch.is_tensor(keep_mask):
        return x
    if x.dim() != 4 or x.shape[1] != 1 or keep_mask.ndim != 2:
        return x
    if (int(x.shape[0]), int(x.shape[2])) != (int(keep_mask.shape[0]), int(keep_mask.shape[1])):
        return x
    return x.squeeze(1)


def apply_keep_mask_bt(
    x: torch.Tensor,
    keep_mask_bs: torch.Tensor | None,
    *,
    all_kept: bool | None = None,
) -> torch.Tensor:
    """
    Apply [B, S] keep-mask to a tensor x of shape [B, S, ...].
    Returns a flattened tensor of shape [N_kept, ...] (collapses batch/time on the kept rows).
    If keep_mask is None or x doesn't have [B, S, ...] leading dims, returns x unchanged.
    When every mask entry is kept (``all_kept``), flattening is a view instead of a
    full boolean-gather copy; callers must pass the flag from the once-per-batch
    mask metadata rather than synchronizing here.
    """
    if keep_mask_bs is None or x.dim() < 2:
        return x

    x = align_single_head_capture(x, keep_mask_bs)
    B, S = x.size(0), x.size(1)
    if keep_mask_bs.shape != (B, S):
        raise AssertionError(f"Mask shape {keep_mask_bs.shape} does not match leading dims {(B, S)} of x={tuple(x.shape)}")

    if all_kept:
        # ``keep_mask_bs`` is known to be all-True, so the boolean gather would
        # only reproduce a contiguous flattened copy of every row.  A reshape
        # view keeps the same values and flattened shape without that scratch.
        return x.reshape(-1, *x.shape[2:])

    return x[keep_mask_bs]


def calibration_row_keep(input_ids, attention_mask=None) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return ``(ids, keep)`` as ``[B, S]`` tensors for one prepared calibration row.

    ``keep`` marks attended positions (``True`` when no mask is given). ``None``
    means the row carries no usable ``input_ids`` (for example embeddings-only
    rows).
    """

    if input_ids is None:
        return None
    try:
        ids = torch.as_tensor(input_ids)
    except (TypeError, ValueError, RuntimeError):
        return None
    if ids.dim() == 1:
        ids = ids.unsqueeze(0)
    if ids.dim() != 2 or ids.shape[-1] == 0:
        return None
    if ids.dtype == torch.bool or ids.is_floating_point() or ids.is_complex():
        return None

    keep = None
    if attention_mask is not None:
        try:
            mask = torch.as_tensor(attention_mask)
        except (TypeError, ValueError, RuntimeError):
            mask = None
        if mask is not None:
            if mask.dim() == 1:
                mask = mask.unsqueeze(0)
            if mask.dim() > 2:
                mask = normalize_seq_mask(mask, seq_len=ids.shape[-1])
            elif mask.dtype != torch.bool:
                mask = mask > 0
            if mask is not None and tuple(mask.shape) == tuple(ids.shape):
                keep = mask.to(device=ids.device, dtype=torch.bool)
    if keep is None:
        keep = torch.ones(ids.shape, dtype=torch.bool, device=ids.device)
    return ids, keep


def tokenizer_bos_token_id(tokenizer) -> int | None:
    """Return the tokenizer's BOS id, or ``None`` when it defines none."""

    for candidate in (tokenizer, getattr(tokenizer, "tokenizer", None)):
        if candidate is None:
            continue
        bos_token_id = getattr(candidate, "bos_token_id", None)
        if isinstance(bos_token_id, int) and not isinstance(bos_token_id, bool):
            return bos_token_id
    return None


def resolve_sink_token_id(tokenizer, token_id: int | None) -> int | None:
    """Resolve a policy's ``token_id`` (``None`` = tokenizer BOS) to a token id."""

    if token_id is not None:
        return token_id
    return tokenizer_bos_token_id(tokenizer)


def sink_token_positions(
    input_ids,
    attention_mask=None,
    token_ids=None,
) -> torch.Tensor | None:
    """Return the ``[B, S]`` attended positions whose token is in ``token_ids``.

    A selected token is treated as an attention sink wherever it appears: at
    the start of a row and at every document boundary of a concatenated
    calibration window. ``None`` means there is none to act on (no token ids
    selected, or no attended position holds one).
    """

    if token_ids is None:
        return None
    if isinstance(token_ids, int):
        token_ids = (token_ids,)
    selected = tuple(int(token_id) for token_id in token_ids)
    if not selected:
        return None
    row = calibration_row_keep(input_ids, attention_mask)
    if row is None:
        return None
    ids, keep = row
    if len(selected) == 1:
        positions = (ids == selected[0]) & keep
    else:
        matches = torch.zeros(ids.shape, dtype=torch.bool, device=ids.device)
        for token_id in selected:
            matches |= ids == token_id
        positions = matches & keep
    if not bool(positions.any()):
        return None
    return positions.cpu()


def bos_token_positions(
    input_ids,
    attention_mask=None,
    bos_token_id: int | None = None,
) -> torch.Tensor | None:
    """Return the ``[B, S]`` attended positions that hold the BOS token.

    A BOS token is a massive-activation attention sink wherever it appears: at
    the start of a row and at every document boundary of a concatenated
    calibration window. ``None`` means there is none to exclude (the tokenizer
    has no BOS token, or no attended position holds it).
    """

    if bos_token_id is None:
        return None
    return sink_token_positions(input_ids, attention_mask, (bos_token_id,))


def exclude_attn_sinks(
    keep_mask: torch.Tensor | None,
    bos_positions: torch.Tensor | None = None,
    *,
    batch: int | None = None,
    seq_len: int | None = None,
    device=None,
) -> torch.Tensor | None:
    """Remove the attended BOS positions from a ``[B, S]`` calibration keep-mask.

    A BOS token is a massive-activation attention sink wherever it appears: at
    the start of a row and at every document boundary of a concatenated
    calibration window (issue #4393). Nothing else is removed: a tokenizer
    without a BOS token (Qwen2/2.5/3) has no sink to drop, and dropping its
    first text token instead hurts quality (issue #4459).

    ``bos_positions`` has the same ``[B, S]`` shape as the calibration batch.
    ``keep_mask`` is the padding keep-mask derived from ``attention_mask``;
    ``None`` means every position is attended, and ``batch``/``seq_len`` then
    give the replayed grid. ``keep_mask`` is returned unchanged (same object)
    when there is no BOS position to remove, or when ``bos_positions`` does not
    match the replayed grid (for example a VLM whose forward expands image
    placeholders), so such batches keep their exact statistics. Otherwise the
    result is a new tensor; the input is never mutated.
    """

    if not torch.is_tensor(bos_positions) or bos_positions.ndim != 2:
        return keep_mask
    if not bool(bos_positions.any()):
        return keep_mask
    if keep_mask is not None:
        if not torch.is_tensor(keep_mask) or keep_mask.ndim != 2:
            return keep_mask
        if tuple(bos_positions.shape) != tuple(keep_mask.shape):
            return keep_mask
        result = keep_mask.to(dtype=torch.bool)
    else:
        if batch is None or seq_len is None:
            return keep_mask
        if (int(batch), int(seq_len)) != tuple(bos_positions.shape):
            return keep_mask
        result = torch.ones((int(batch), int(seq_len)), dtype=torch.bool, device=device)
    return result & ~bos_positions.to(device=result.device, dtype=torch.bool)
