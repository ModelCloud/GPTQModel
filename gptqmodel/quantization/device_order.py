# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterable
from typing import Tuple, TypeVar, Union

import torch


_DeviceKey = TypeVar("_DeviceKey", bound=Union[torch.device, str])


def device_reduction_key(device: torch.device) -> Tuple[str, int]:
    """Order reductions by device identity, never worker arrival order."""
    dev = torch.device(device)
    return dev.type, -1 if dev.index is None else dev.index


def ordered_partial_devices(partials: Iterable[_DeviceKey]) -> Tuple[_DeviceKey, ...]:
    """Snapshot partial map keys in deterministic device-identity order."""
    return tuple(sorted(partials, key=device_reduction_key))
