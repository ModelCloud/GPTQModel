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

from typing import TYPE_CHECKING, Optional

import torch

from .gptaq import GPTAQ


if TYPE_CHECKING:
    from ..looper.named_module import NamedModule
    from .config import QuantizeConfig


class ResComp(GPTAQ):
    """GPTAQ-family solver with the compensation-aware error term."""

    def __init__(self, module: NamedModule, qcfg: Optional[QuantizeConfig] = None, region_timer=None):
        if qcfg is not None and qcfg.mock_quantization:
            raise ValueError("ResComp is incompatible with mock quantization.")
        super().__init__(module, qcfg, region_timer=region_timer)

    def _native_delta_requested(self, qcfg) -> bool:
        config = getattr(qcfg, "rescomp", None)
        return config is not None and config.active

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
        # ``weight`` is the FP32 working clone of the module weight. Store the
        # pre-quantization snapshot in the module dtype: every value is exactly
        # representable there (dead columns were zeroed), and promotion at the
        # per-column use site reproduces the FP32 arithmetic bit for bit while
        # halving the resident snapshot plane.
        module_dtype = self.module.weight.dtype
        if weight.dtype == module_dtype:
            return weight.detach().clone()
        return weight.detach().to(dtype=module_dtype)


__all__ = ["ResComp"]
