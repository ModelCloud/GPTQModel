# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""DataShoal range readers used by GPT-QModel's placement and loading plans."""

from datashoal.hf_compat import safe_open as _data_shoal_safe_open
from datashoal.torch_ranges import (
    DEFAULT_WINDOW_BYTES,
    TensorRef,
    mapped_bytes,
)

from gptqmodel_torch.datashoal_limits import (
    MODEL_WEIGHT_MATERIALIZATION_BYTES,
    CheckpointIndex,
)
from gptqmodel_torch.datashoal_limits import (
    model_weight_limits as _model_weight_limits,
)


__all__ = [
    "DEFAULT_WINDOW_BYTES",
    "MODEL_WEIGHT_MATERIALIZATION_BYTES",
    "CheckpointIndex",
    "TensorRef",
    "mapped_bytes",
    "safe_open",
]


def safe_open(filename, framework="pt", device="cpu"):
    """``safetensors.safe_open`` over the model-weight materialization budget."""

    return _data_shoal_safe_open(
        filename,
        framework=framework,
        device=device,
        limits=_model_weight_limits(),
    )
