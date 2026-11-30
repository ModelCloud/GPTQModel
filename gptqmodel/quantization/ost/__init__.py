# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""OSTQuant weight-only transformation stage (clean-room implementation).

The stage learns equivalent orthogonal and diagonal scaling transformations,
fuses them into the source weights, and then hands the model to the ordinary
GPTQ calibration loop. The exported checkpoint is a standard GPTQ checkpoint.
"""

from .apply import apply_ostquant, ostquant_ready
from .fake_quant import fake_quantize_weight
from .optim import OstOptimizer, cosine_learning_rate, project_stiefel, retract_qr
from .state import OstLayer, OstState, build_ost_state
from .train import kl_top_loss, train_ost_transforms


__all__ = [
    "OstLayer",
    "OstOptimizer",
    "OstState",
    "apply_ostquant",
    "build_ost_state",
    "cosine_learning_rate",
    "fake_quantize_weight",
    "kl_top_loss",
    "ostquant_ready",
    "project_stiefel",
    "retract_qr",
    "train_ost_transforms",
]
