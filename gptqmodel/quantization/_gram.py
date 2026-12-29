# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Unnormalized FP32 calibration sums. The caller holds the task lock."""

import torch

from ..utils.p2p import safe_move_to
from .device_order import ordered_partial_devices


class GramCapture:
    def __init__(self):
        self._incomplete = False

    def check(self) -> None:
        if self._incomplete:
            raise RuntimeError("Gram capture is incomplete after a failed merge. Restart calibration.")

    def merge(
        self,
        prior: torch.Tensor | None,
        partials: dict[torch.device, torch.Tensor],
        width: int,
        target: torch.device,
    ) -> torch.Tensor:
        self.check()
        if prior is None:
            result = torch.zeros((width, width), dtype=torch.float32, device=target)
        else:
            # Detach before writing. Earlier readers may still own the snapshot.
            result = safe_move_to(prior, target, dtype=torch.float32, copy=bool(partials))

        for device in ordered_partial_devices(partials):
            result.add_(safe_move_to(partials[device], target, dtype=torch.float32))
            # Once a buffer is released, only a completed merge can be used.
            self._incomplete = True
            del partials[device]
        self._incomplete = False
        return result
