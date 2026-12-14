# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import ctypes
import math

import torch
from torch.nn.modules.conv import _ConvNd

from gptqmodel_torch.layout import is_transformers_conv1d

from .host import to_cpu


def _weight_to_matrix(linear) -> torch.Tensor:
    """Return a linear's weight as an ``[out_features, in_features]`` matrix."""
    weight = linear.weight.detach()
    if isinstance(linear, _ConvNd):
        weight = weight.flatten(1)
    if is_transformers_conv1d(linear):
        weight = weight.T
    return weight


def tensor_buffer(tensor: torch.Tensor):
    """Return ``(owner, memoryview)`` over a contiguous CPU tensor payload.

    The view aliases the tensor's storage (no copy), so ``owner`` must stay
    alive while the view is used. ``ctypes`` provides the buffer protocol
    without importing NumPy.
    """
    view = tensor.detach()
    if not _tracks_version_counter(view):
        # RTN packs weights under ``torch.inference_mode()``. Those buffers,
        # and views whose storage came from them, have no version counter, so
        # ``reshape``/``contiguous`` fail even though ``is_inference()`` can
        # report ``False``. Materialize a normal copy outside inference mode.
        with torch.inference_mode(False):
            view = view.clone()
    if view.is_conj() or view.is_neg():
        view = view.resolve_conj().resolve_neg()
    view = to_cpu(view).contiguous().reshape(-1)
    nbytes = view.nbytes
    if nbytes == 0:
        return view, memoryview(b"")
    return view, memoryview((ctypes.c_char * nbytes).from_address(view.data_ptr()))


def _tracks_version_counter(tensor: torch.Tensor) -> bool:
    try:
        tensor._version
    except RuntimeError:
        return False
    return True


def tensor_bytes(tensor: torch.Tensor) -> bytes:
    """Return a tensor's logical payload as raw bytes, without NumPy.

    Callers that only hash or stream the payload should use
    :func:`tensor_buffer` to avoid materializing a second copy.
    """
    _owner, buffer = tensor_buffer(tensor)
    return bytes(buffer)


# helper method to get accurate parameter count for a gptq model
def tensor_parameters(
        tensor_name: str,  # name of tensor weight in model
        tensor_shape: torch.Size,  # shape of tensor
        bits: int,  # gptq bits
) -> int:
    # only .qweight is relevant for `parameters` in gptq model
    if tensor_name.endswith(".qweight"):
        real_infeatures = math.ceil(tensor_shape[0] / bits * 32)
        real_tensor_shape = (real_infeatures,) + tensor_shape[1:]
        return math.prod(real_tensor_shape)
    # .scales and .qzeros are not model parameters but aux data for .qweight
    elif tensor_name.endswith((".scales", ".qzeros", ".g_idx")):
        return 0
    else:
        return math.prod(tensor_shape)
