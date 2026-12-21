# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Range- and precision-aware decode dtype selection for AWQ dense fallbacks."""

import torch

from gptqmodel_torch.decode_dtype import (
    minimum_decode_dtype,
    range_safe_decode_dtype,
    scales_exact_in_dtype,
)

from ...utils.torch import dynamo_is_compiling
from ._decode_dtype import extremes_fit_dtype, scale_magnitude_extremes
from ._runtime_cache import tensor_cache_key


# The dtypes `_decode_dtype_for_activation` can ask about: the two half
# activation dtypes, plus the FP32 fallback. Their range answers are computed
# eagerly so a compiled graph can read them as plain Python constants (#4794).
_DECODE_RANGE_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_DECODE_EXACT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


class AwqDecodeRangeMixin:
    """Choose a decode dtype that keeps every decoded AWQ weight representable.

    The checkpoint stores one scale per group and integer codes in
    ``[0, 2**bits - 1]``, so a decoded weight is ``(code - zero) * scale``
    with magnitude at most ``(2**bits - 1) * |scale|``. Decoding into a half
    activation dtype is range-safe only when that bound is finite in the dtype
    and the smallest nonzero scale still produces a nonzero weight. Above the
    largest finite value the weight becomes ``inf``; below the smallest
    subnormal it becomes ``0``. Either corruption happens inside the decoder,
    before any FP32 accumulation can help.

    A half activation also decodes in its own dtype only when every stored
    scale value round-trips through it exactly; otherwise the decode promotes
    to FP32 so the checkpoint precision is preserved.

    The range bound is conservative: it does not decode the packed codes, so
    it may pick a wide decode for a layer whose actual codes stay in range. A
    false positive spends a wider decode instead of returning wrong output.
    """

    # Defaults make the mixin usable before the first explicit refresh. A
    # caller that wants a compiled forward to match eager must call
    # ``_refresh_decode_range_fits`` after the scales are final.
    _decode_range_key = None
    _decode_range_fits = True
    _decode_range_fits_by_dtype = None
    # ``tensor_cache_key`` of the scales ``_decode_range_fits_by_dtype``
    # describes, so an eager forward can reuse those answers too.
    _decode_range_fits_by_dtype_key = None
    _decode_exact_key = None
    _decode_exact_fits = True
    _decode_exact_fits_by_dtype = None
    _decode_exact_fits_by_dtype_key = None

    def _stored_decode_range_fits(self, dtype: torch.dtype) -> bool:
        """Whether every representable decoded weight stays in ``dtype``'s range."""

        scales = getattr(self, "scales", None)
        if scales is None or scales.numel() == 0 or scales.device.type == "meta":
            return True

        # A host-side value would become a data-dependent branch in a compiled
        # graph and cannot be read during CUDA graph capture. Read the answer
        # computed outside the compiled region instead of returning `False` for
        # every dtype: `False` here escalates the decode to FP64, and FP64
        # promotes the whole GEMM to FP64 (#4794). The check must still precede
        # the cache key: `tensor_cache_key` reads `.is_inference()`/`data_ptr()`
        # on the host, which dynamo rejects and a CUDA-graph capture cannot
        # cross.
        if dynamo_is_compiling() or (
            scales.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
        ):
            precomputed = getattr(self, "_decode_range_fits_by_dtype", None)
            if precomputed is None:
                return False
            return precomputed.get(dtype, False)

        scales_key = tensor_cache_key(scales)
        precomputed = getattr(self, "_decode_range_fits_by_dtype", None)
        if (
            precomputed is not None
            and dtype in precomputed
            and scales_key == self._decode_range_fits_by_dtype_key
        ):
            return precomputed[dtype]

        key = (scales_key, dtype, self.bits)
        if key == self._decode_range_key:
            return self._decode_range_fits

        fits = self._compute_decode_range_fits(dtype)
        self._decode_range_key = key
        self._decode_range_fits = fits
        # Keep the compiled-region answer in step with an eager recompute (a
        # caller that mutates the scales in place and calls an eager forward
        # before compiling).
        if precomputed is not None:
            precomputed[dtype] = fits
        return fits

    def _compute_decode_range_fits(self, dtype: torch.dtype) -> bool:
        """Whether the stored scales keep every decoded weight in ``dtype``.

        Check the actual cast the decoder will perform, in the decoder's dtype:
        a scale that overflows, or a nonzero scale that rounds to zero, is not
        representable there, and neither is a scale whose largest code
        (`2**bits - 1`) makes the product overflow. The reduction runs on the
        scale's device, so this must never be called from a compiled region or
        a CUDA-graph capture.
        """

        return extremes_fit_dtype(scale_magnitude_extremes(self.scales), self.bits, dtype)

    def _stored_scales_exact(self, dtype: torch.dtype) -> bool:
        """Whether every stored scale value round-trips through ``dtype`` exactly."""

        scales = getattr(self, "scales", None)
        if (
            not isinstance(scales, torch.Tensor)
            or scales.numel() == 0
            or scales.device.type == "meta"
        ):
            return True
        if scales.dtype == dtype:
            return True
        if dtype == torch.float32 and scales.dtype in (torch.float16, torch.bfloat16, torch.float32):
            return True
        if dynamo_is_compiling() or (
            scales.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
        ):
            precomputed = getattr(self, "_decode_exact_fits_by_dtype", None)
            if precomputed is None:
                return False
            return precomputed.get(dtype, False)

        scales_key = tensor_cache_key(scales)
        precomputed = getattr(self, "_decode_exact_fits_by_dtype", None)
        if (
            precomputed is not None
            and dtype in precomputed
            and scales_key == self._decode_exact_fits_by_dtype_key
        ):
            return precomputed[dtype]

        key = (scales_key, dtype)
        if key == self._decode_exact_key:
            return self._decode_exact_fits

        exact = scales_exact_in_dtype(scales, dtype)
        self._decode_exact_key = key
        self._decode_exact_fits = exact
        if precomputed is not None:
            precomputed[dtype] = exact
        return exact

    def _refresh_decode_range_fits(self) -> None:
        """Recompute the per-dtype answers read inside a compiled graph.

        A compiled graph cannot read the scale tensor on the host, so the answer
        it needs is decided here, eagerly, and read back as a plain Python
        constant (dynamo guards on it, so a change recompiles). This runs
        wherever the scales can change: ``post_init()``, a device/dtype move and
        a state-dict load (both via ``_apply``/``_load_from_state_dict`` ->
        ``clear_weight_cache()``), and a training transition. An in-place
        mutation of the scales must call ``clear_weight_cache()`` explicitly,
        the same contract ``tensor_cache_key`` documents.
        """

        scales = getattr(self, "scales", None)
        if scales is None or scales.numel() == 0 or scales.device.type == "meta":
            self._decode_range_fits_by_dtype = dict.fromkeys(_DECODE_RANGE_DTYPES, True)
            self._decode_range_fits_by_dtype_key = None
            self._decode_exact_fits_by_dtype = dict.fromkeys(_DECODE_EXACT_DTYPES, True)
            self._decode_exact_fits_by_dtype_key = None
            return
        carried = self.__dict__.get("_decode_range_carry")
        if carried is not None and carried[0] == (scales.dtype, tuple(scales.shape)):
            range_answers, exact_answers = carried[1]
            self._decode_range_fits_by_dtype = dict(range_answers)
            self._decode_exact_fits_by_dtype = dict(exact_answers)
        else:
            extremes = scale_magnitude_extremes(scales)
            self._decode_range_fits_by_dtype = {
                dtype: extremes_fit_dtype(extremes, self.bits, dtype)
                for dtype in _DECODE_RANGE_DTYPES
            }
            self._decode_exact_fits_by_dtype = {
                dtype: (
                    True
                    if dtype == scales.dtype
                    or (dtype == torch.float32 and scales.dtype != torch.float64)
                    else scales_exact_in_dtype(scales, dtype)
                )
                for dtype in _DECODE_EXACT_DTYPES
            }
        self._decode_range_fits_by_dtype_key = tensor_cache_key(scales)
        self._decode_exact_fits_by_dtype_key = self._decode_range_fits_by_dtype_key

    def _decode_range_snapshot(self):
        """The per-dtype answers, if they describe the live scales; else ``None``."""

        scales = getattr(self, "scales", None)
        answers = getattr(self, "_decode_range_fits_by_dtype", None)
        exact_answers = getattr(self, "_decode_exact_fits_by_dtype", None)
        if (
            not answers
            or not exact_answers
            or not isinstance(scales, torch.Tensor)
            or scales.device.type == "meta"
            or self._decode_range_fits_by_dtype_key != tensor_cache_key(scales)
            or self._decode_exact_fits_by_dtype_key != self._decode_range_fits_by_dtype_key
        ):
            return None
        return (scales.dtype, tuple(scales.shape)), (dict(answers), dict(exact_answers))

    def _checkpoint_scale_dtype(self) -> torch.dtype | None:
        """The stored scale dtype, ignoring a runtime in-place widening.

        ``TorchCpuAvx512AwqLinear`` widens its scales to FP32 in place when it
        installs the fused layout, so the live buffer no longer describes the
        checkpoint precision. That class records it separately and overrides
        this hook.
        """

        scales = getattr(self, "scales", None)
        return None if not isinstance(scales, torch.Tensor) else scales.dtype

    def _decode_dtype_for_activation(self, activation_dtype: torch.dtype) -> torch.dtype:
        """Return the dtype that decodes the checkpoint without precision loss.

        A wide activation decodes in its own dtype. An FP16/BF16 activation
        decodes in its own dtype only when every stored scale value round-trips
        through it exactly and the decoded weight grid stays finite and
        nonzero-representable; otherwise the decode promotes to FP32 (or FP64
        for a pathological scale). The decision is keyed by the live scale
        tensor, so a checkpoint load, a device/dtype move, or a
        ``clear_weight_cache()`` selects the next decode instead of reusing a
        stale answer.
        """

        candidate = minimum_decode_dtype(
            self._checkpoint_scale_dtype(),
            activation_dtype,
            self._stored_scales_exact,
        )
        return range_safe_decode_dtype(candidate, self.bits, self._stored_decode_range_fits)


__all__ = ["AwqDecodeRangeMixin"]
