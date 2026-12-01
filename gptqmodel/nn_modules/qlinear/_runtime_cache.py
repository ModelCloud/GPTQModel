# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Small cache-key helpers shared by CPU quantized-linear runtimes."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Optional

import torch


def tensor_cache_key(tensor: Optional[torch.Tensor]):
    """Return a cheap identity/version key for a tensor or ``None``.

    ``id`` catches replacement while ``_version`` catches in-place writes. The
    shape/device/dtype fields keep a cache from surviving a ``.to()`` or
    ``resize_()`` operation that reuses the same Python object.

    Inference tensors do not expose a version counter. PyTorch also rejects
    in-place updates to them outside ``InferenceMode``, which is where model
    weights are normally packed and served. Use their stable storage identity
    here so the real packed-weight caches can hit. The base quantized-linear
    class clears these caches on state-dict load, device/dtype moves and
    training transitions; code that mutates an inference tensor from inside
    ``InferenceMode`` must call ``clear_weight_cache()`` explicitly.
    """

    if not isinstance(tensor, torch.Tensor):
        return None
    try:
        version = None if tensor.is_inference() else tensor._version
    except RuntimeError:
        version = None
    return (
        id(tensor),
        version,
        tensor.data_ptr(),
        tensor.device,
        tensor.dtype,
        tuple(tensor.shape),
        tensor.is_inference(),
    )


@contextmanager
def carry_decode_ranges(module, snapshot):
    """Let a value-preserving transition reuse the module's scale range answers.

    The range-safe decode answers depend only on the scale values, dtype and
    ``bits``. ``_apply`` (device moves, same-dtype ``to()``, pinning) copies
    the values exactly and a training transition does not touch the scales, so
    neither needs a new reduction over the scales. ``snapshot`` is
    ``((dtype, shape), answers)`` taken from the live scales before the
    transition (``None`` when the answers do not describe them). The refresh
    that runs inside reuses it while the resulting scales keep that dtype and
    shape; a meta placeholder, a dtype cast or a replaced tensor of another
    shape still recomputes. An outer transition owns the snapshot. An explicit
    ``clear_weight_cache()`` outside these transitions always recomputes.
    """

    if "_decode_range_carry" in module.__dict__:
        yield
        return
    module.__dict__["_decode_range_carry"] = snapshot
    try:
        yield
    finally:
        module.__dict__.pop("_decode_range_carry", None)


def build_group_ret_idx(g_idx: torch.Tensor) -> torch.Tensor:
    """Return the group-sorted row permutation for a GPTQ ``g_idx``.

    ``g_idx`` assigns every input row to a quantization group. ``ret_idx``
    maps each position in group order back to the source row, so it is the
    stable ascending sort of ``g_idx``: rows of the same group keep their
    original relative order.

    The previous implementation rebuilt that permutation with one
    host-synchronized ``mask``/``count`` pass per group. Sorting once is
    equivalent for every checkpoint-valid ``g_idx`` (each full group has
    exactly ``group_size`` entries and the trailing partial group has
    ``in_features % group_size``) and avoids ``O(groups)`` device syncs.
    """

    return torch.argsort(g_idx.to(torch.int32), stable=True).to(torch.int32)


__all__ = ["tensor_cache_key", "build_group_ret_idx", "carry_decode_ranges"]
