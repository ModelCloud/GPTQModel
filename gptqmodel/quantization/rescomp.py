# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""ResComp (compensation-aware error) GPTQ-family calibration solver.

This is a clean-room implementation of the objective in "Rethinking Residual
Errors in Compensation-based LLM Quantization" (ResComp, ICLR 2026), written
against the paper's Algorithm 1 and Eq. (18)-(21).  It keeps GPTQ's Hessian
and quantization grid, and adds the compensation-aware residual ``(W0 - W) X~``
alongside GPTAQ's input-delta residual ``W (X~ - X)``.
"""

from __future__ import annotations

from typing import Optional

import torch

from .gptaq import GPTAQ


class ResComp(GPTAQ):
    """GPTAQ-family solver with the compensation-aware error term."""

    def _native_delta_requested(self, qcfg=None) -> bool:
        qcfg = self.qcfg if qcfg is None else qcfg
        config = getattr(qcfg, "rescomp", None)
        if config is None:
            return False
        return float(config.alpha) > 0.0 or float(config.beta) > 0.0

    def _correction_coefficients(self) -> tuple[float, float]:
        config = getattr(self.qcfg, "rescomp", None)
        if config is None:
            raise ValueError("ResComp requires `rescomp` configuration.")
        return float(config.alpha), float(config.beta)

    def _capture_original_weight(self, weight: torch.Tensor) -> Optional[torch.Tensor]:
        if not self._use_native_delta:
            return None
        _alpha, beta = self._correction_coefficients()
        if beta <= 0.0:
            return None
        return weight.detach().clone()


__all__ = ["ResComp"]
