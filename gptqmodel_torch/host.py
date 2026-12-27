# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Host transfers for dense quantization tensors."""

import torch


_DEFAULT_CHUNK_BYTES = 64 * 1024 * 1024

def requires_pinned_d2h(device: torch.device) -> bool:
    return (
        device.type == "cuda"
        and torch.version.hip is None
        and "GB10" in torch.cuda.get_device_name(device).upper().split()
    )


def to_cpu(
    tensor: torch.Tensor,
    *,
    dtype: torch.dtype | None = None,
    non_blocking: bool = False,
    copy: bool = False,
    staging: dict[torch.dtype, torch.Tensor] | None = None,
    chunk_bytes: int = _DEFAULT_CHUNK_BYTES,
) -> torch.Tensor:
    """Return a CPU tensor, staging dense GB10 transfers through pinned memory."""
    # Wrapper subclasses can own placement of multiple underlying tensors.
    if (
        type(tensor) in (torch.Tensor, torch.nn.Parameter)
        and tensor.layout == torch.strided
        and requires_pinned_d2h(tensor.device)
    ):
        return to_cpu_pinned_staged(tensor, dtype=dtype, staging=staging, chunk_bytes=chunk_bytes)
    return tensor.to(device="cpu", dtype=dtype, non_blocking=non_blocking, copy=copy)


def module_to_cpu(
    module: torch.nn.Module,
    *,
    dtype: torch.dtype | None = None,
    chunk_bytes: int = _DEFAULT_CHUNK_BYTES,
    keep_meta: bool = False,
) -> torch.nn.Module:
    """Move a module using one worker-local staging dictionary for its leaves."""
    staging = {}

    def convert(tensor: torch.Tensor) -> torch.Tensor:
        if keep_meta and tensor.is_meta:
            return tensor
        cast_dtype = dtype if tensor.is_floating_point() or tensor.is_complex() else None
        return to_cpu(tensor, dtype=cast_dtype, staging=staging, chunk_bytes=chunk_bytes)

    return module._apply(convert)


# Device types whose device-to-host copies are staged through a pinned host
# buffer. CUDA is the only backend this offload path stages today; CPU, MPS and
# the other accelerators already copy to pageable host storage directly, and a
# second host copy would only slow their offload down.
_PINNED_STAGING_DEVICE_TYPES = frozenset({"cuda"})


def to_cpu_pinned_staged(
    tensor: torch.Tensor,
    *,
    dtype: torch.dtype | None = None,
    pin_min_bytes: int = 0,
    chunk_bytes: int = _DEFAULT_CHUNK_BYTES,
    staging: dict[torch.dtype, torch.Tensor] | None = None,
    streams: dict[torch.device, torch.cuda.Stream] | None = None,
) -> torch.Tensor:
    """Copy one tensor to pageable CPU storage through a bounded pinned buffer.

    Reuse up to chunk_bytes of pinned scratch per dtype. The returned CPU
    storage remains pageable. GB10 requires pinned staging for every size,
    even if the caller supplies a size threshold. Other sources honor the
    threshold and can fall back to a direct transfer on allocation failure.

    A staging dictionary belongs to one sequential caller. streams records
    the current stream used by each device for existing module-offload callers.
    """

    if pin_min_bytes < 0:
        raise ValueError("pin_min_bytes must be non-negative")
    if chunk_bytes <= 0:
        raise ValueError("chunk_bytes must be positive")

    target_dtype = tensor.dtype if dtype is None else dtype
    if tensor.device.type == "meta":
        # Meta tensors carry no storage; copying them raises.
        return tensor
    if tensor.device.type not in _PINNED_STAGING_DEVICE_TYPES:
        # XPU, MPS, NPU, XLA and CPU all take the ordinary path. Returning
        # the accelerator tensor unchanged would defeat layer offload.
        return tensor.to(device="cpu", dtype=dtype)
    required = requires_pinned_d2h(tensor.device)
    if not required and tensor.numel() * tensor.element_size() < pin_min_bytes:
        return tensor.to(device="cpu", dtype=dtype)

    # Match Tensor.to(preserve_format), including transposes and channels-last.
    result = torch.empty_like(tensor, device="cpu", dtype=target_dtype)
    if tensor.numel() == 0:
        return result
    if result.is_contiguous():
        source_flat = tensor.reshape(-1)
        result_flat = result.view(-1)
    else:
        dims = sorted(range(result.ndim), key=lambda dim: result.stride(dim), reverse=True)
        source_flat = tensor.permute(dims).reshape(-1)
        result_flat = result.permute(dims).view(-1)

    if staging is None or (torch.is_grad_enabled() and tensor.requires_grad):
        staging = {}

    # Bound the pinned buffer in bytes even when the destination dtype is
    # wider than the source (``_encode_weight`` casts to BF16, for example).
    transfer_element_size = max(
        tensor.element_size(), torch.empty(0, dtype=target_dtype).element_size()
    )
    chunk_elements = max(1, chunk_bytes // transfer_element_size)
    staging_elements = min(chunk_elements, tensor.numel())
    buffer = staging.get(target_dtype)
    if required and buffer is not None and (not buffer.is_pinned() or buffer.numel() == 0):
        buffer = None
    while buffer is None or buffer.numel() < staging_elements:
        try:
            buffer = torch.empty(staging_elements, dtype=target_dtype, device="cpu", pin_memory=True)
            staging[target_dtype] = buffer
        except RuntimeError as exc:
            if not required:
                return tensor.to(device="cpu", dtype=dtype)
            if buffer is not None:
                staging_elements = buffer.numel()
                break
            if staging_elements == 1:
                raise RuntimeError(f"Cannot allocate pinned host staging for {tensor.device} (GB10)") from exc
            staging_elements = max(1, staging_elements // 2)
    chunk_elements = staging_elements

    # copy_ enqueues on the calling thread's current stream. Always wait on
    # that same stream, including when the caller reuses its staging buffers.
    stream = torch.cuda.current_stream(tensor.device) if tensor.is_cuda else None
    if streams is not None and stream is not None:
        streams[tensor.device] = stream
    for start in range(0, tensor.numel(), chunk_elements):
        end = min(start + chunk_elements, tensor.numel())
        count = end - start
        buffer[:count].copy_(
            source_flat[start:end],
            non_blocking=True,
        )
        if stream is not None:
            stream.synchronize()
        result_flat[start:end].copy_(buffer[:count])
    return result
