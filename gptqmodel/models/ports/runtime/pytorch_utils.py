# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned PyTorch utilities used by GPT-QModel.

``Conv1D`` is the GPT-2 projection class and ``id_tensor_storage`` identifies
a tensor's underlying storage for checkpoint layout code.
"""

from __future__ import annotations

import torch

from gptqmodel_torch.conv1d import Conv1D, is_conv1d


def id_tensor_storage(tensor: torch.Tensor) -> tuple[torch.device, int, int]:
    """Return a stable ``(device, storage pointer, storage bytes)`` identity."""

    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        DTensor = None
    if DTensor is not None and isinstance(tensor, DTensor):
        local_tensor = tensor.to_local()
        storage = local_tensor.untyped_storage()
        return tensor.device, storage.data_ptr(), tensor.nbytes

    storage = tensor.untyped_storage()
    if tensor.device.type == "xla":
        try:
            import torch_xla
        except ImportError:
            pass
        else:
            return tensor.device, torch_xla._XLAC._xla_get_tensor_id(tensor), storage.nbytes()
    return tensor.device, storage.data_ptr(), storage.nbytes()


__all__ = ["Conv1D", "id_tensor_storage", "is_conv1d"]
