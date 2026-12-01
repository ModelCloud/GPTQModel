# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 AlpinDale and the nf12 contributors
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from the nf12 reference implementation
# (https://github.com/dphnAI/nf12) by AlpinDale and the nf12 contributors.
"""NF12 quantization: lossless 12-bit BF16 weight encoding.

NF12 (NyoomFloat12) is Together AI's lossless 12-bit BF16 format. This
quantizer implements the tiled layout used by
https://github.com/dphnAI/nf12 and vendored under ``gptqmodel_ext/nf12``.

The only lossy step is casting non-BF16 module weights to BF16 with
round-to-nearest-even. ``encode`` is otherwise bit-exact, so a BF16 model
decodes back to the identical matrix.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import transformers
from torch.nn.modules.conv import _ConvNd

from ..utils import nf12_codec
from ..utils.logger import setup_logger


log = setup_logger()

# GB10 can stall in an unchunked pageable CUDA device-to-host copy. Stage the
# Torch-codec host copy through the same bounded pinned buffer the W4A layer
# offload uses (``models/base.py::post_quantize``), keeping each copy small.
_HOST_COPY_CHUNK_BYTES = 1024 * 1024


def _to_cpu_matrix(weight: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Return ``weight`` as a contiguous CPU matrix in ``dtype``.

    Device-resident weights take the bounded pinned staging path; host weights
    (and tensors below the pin threshold) take the ordinary copy.
    """

    if weight.device.type == "cuda":
        from ..utils.model import to_cpu_pinned_staged

        return to_cpu_pinned_staged(
            weight,
            dtype=dtype,
            chunk_bytes=_HOST_COPY_CHUNK_BYTES,
        ).contiguous()
    return weight.to(device="cpu", dtype=dtype).contiguous()


def _encode_weight(
    weight: torch.Tensor,
    *,
    dtype: torch.dtype = torch.bfloat16,
    exp_base: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Cast to BF16 and encode, preferring the native kernel when available.

    On AMD RDNA4 the HIP encoder runs the whole analyze/count/scan/write
    pipeline on the GPU and produces output that is byte-identical to
    :func:`nf12_codec.encode_weight`; the validator asserts that equivalence.
    Every other device (and any HIP failure) falls back to the Torch codec, so
    results never depend on which route ran.
    """

    from ..utils import nf12 as cuda_rt
    from ..utils import nf12_hip as hip_rt

    # A forced base must stay on the codec: the kernels choose `exp_base`
    # themselves (minimum escapes, smallest base) and expose no override.
    if exp_base is None and weight.shape[0] % 16 == 0 and weight.shape[1] % 64 == 0:
        runtime, device = _native_encode_runtime(weight, hip_rt, cuda_rt)
        if runtime is not None:
            try:
                gpu = weight.detach().to(device=device, dtype=dtype).contiguous()
                packed, escapes, base = runtime.encode(gpu)
                if weight.device.type != "cuda":
                    # Preserve the existing CPU-return contract for host inputs
                    # that were staged to an accelerator for native encoding.
                    return packed.cpu(), escapes.cpu(), int(base)
                return packed, escapes, int(base)
            except Exception:  # noqa: BLE001 - optional accelerator
                pass

    matrix = _to_cpu_matrix(weight.detach(), dtype)
    return nf12_codec.encode_weight(matrix, dtype=dtype, exp_base=exp_base)


def _native_encode_runtime(weight: torch.Tensor, hip_rt, cuda_rt):
    """Pick a native encoder and device, or ``(None, None)`` for the codec.

    The kernel is a large win even when the weight still lives on the host:
    a 4096x4096 encode is ~665 ms of Torch codec work versus ~1 ms of kernel
    time plus ~1 ms of transfer. So a CPU weight is staged to the first
    supported GPU rather than skipped. Byte-exactness makes the two routes
    interchangeable, and every failure falls back to the codec.
    """

    device = weight.device
    if device.type == "cuda":
        if hip_rt.nf12_hip_supported(device):
            return hip_rt, device
        if cuda_rt.available():
            return cuda_rt, device
        return None, None
    if not torch.cuda.is_available():
        return None, None
    device = torch.device("cuda", torch.cuda.current_device())
    if hip_rt.nf12_hip_supported(device):
        return hip_rt, device
    if cuda_rt.available():
        return cuda_rt, device
    return None, None


@dataclass(frozen=True)
class NF12QuantResult:
    """Packed NF12 tensors for one weight.

    Only the quantized representation is retained; no dense or dequantized
    weight is stored.
    """

    packed: torch.Tensor  # uint8 [N, K * 3 / 2]
    escapes: torch.Tensor  # int16 [E, 8]
    exp_base: int
    n: int
    k: int

    @property
    def num_escapes(self) -> int:
        return self.escapes.shape[0]

    @property
    def storage_bytes(self) -> int:
        return self.packed.numel() + self.escapes.numel() * 2 + 1


def _views_are_allowed(tensor: torch.Tensor) -> bool:
    """Whether taking a view (slice, transpose, flatten) of ``tensor`` is legal.

    Lazy checkpoint materialization runs under ``torch.inference_mode()``. A
    tensor that passes through that path can keep a disabled autograd version
    counter while reporting ``is_inference() == False``; every view of it then
    raises "Inference tensors do not track version counter". Direct-pack
    encoders slice rows out of this matrix, so the guard detects the state
    before any view is taken.
    """

    try:
        tensor._version
    except RuntimeError:
        return False
    return True


def weight_to_matrix(module: nn.Module) -> torch.Tensor:
    """Return a module weight as the NF12 ``[out_features, in_features]`` matrix."""

    weight = module.weight.detach()
    if not _views_are_allowed(weight):
        # Copy outside the inference context: a no-counter tensor cannot be
        # sliced or transposed, and this copy gets an ordinary version counter.
        with torch.inference_mode(False):
            weight = weight.clone()
    if isinstance(module, _ConvNd):
        weight = weight.flatten(1)
    elif isinstance(module, transformers.pytorch_utils.Conv1D):
        weight = weight.T
    return weight


def quantize_nf12_weight(
    weight: torch.Tensor,
    *,
    dtype: torch.dtype = torch.bfloat16,
    exp_base: int | None = None,
) -> NF12QuantResult:
    """Quantize one 2-D weight to NF12.

    Args:
        weight: ``[out_features, in_features]`` tensor in any floating dtype.
        dtype: storage dtype for the lossless encode. NF12 encodes BF16, so
            any other value is rejected by the codec.
        exp_base: optional forced exponent base (0..120). ``None`` performs
            the format's minimum-escape-base search.
    """

    if dtype != torch.bfloat16:
        raise ValueError("NF12 encodes bfloat16 weights; `dtype` must be torch.bfloat16")
    if weight.dim() != 2:
        raise ValueError(f"NF12 expects a 2-D weight, got shape {tuple(weight.shape)}")
    n, k = weight.shape
    nf12_codec.check_shape(n, k)

    packed, escapes, base = _encode_weight(
        weight,
        dtype=dtype,
        exp_base=exp_base,
    )
    return NF12QuantResult(
        packed=packed.contiguous(),
        escapes=escapes.contiguous(),
        exp_base=int(base),
        n=n,
        k=k,
    )


class NF12Quantizer:
    """Quantize one ``nn.Linear``/``Conv1D``/``ConvNd`` module to NF12."""

    def __init__(self, module: nn.Module, name: str | None = None):
        if not isinstance(
            module,
            (nn.Linear, _ConvNd, transformers.pytorch_utils.Conv1D),
        ):
            raise NotImplementedError(
                "NF12 supports nn.Linear, transformers.Conv1D, and ConvNd modules, "
                f"got {type(module).__name__}"
            )
        self.module = module
        self.name = name
        self.result: NF12QuantResult | None = None

    def quantize(self, *, exp_base: int | None = None) -> NF12QuantResult:
        matrix = weight_to_matrix(self.module)
        self.result = quantize_nf12_weight(matrix, exp_base=exp_base)
        return self.result


__all__ = [
    "NF12QuantResult",
    "NF12Quantizer",
    "quantize_nf12_weight",
    "weight_to_matrix",
]
