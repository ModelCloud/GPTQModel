# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from typing import Tuple

import torch


def device_reduction_key(device: torch.device) -> Tuple[str, int]:
    """Order reductions by device identity, never worker arrival order."""
    dev = torch.device(device)
    return dev.type, -1 if dev.index is None else dev.index
