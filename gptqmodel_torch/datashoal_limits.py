# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""DataShoal materialization budgets shared by the integrated and standalone loaders."""

from dataclasses import replace

from datashoal.safetensors import TensorLimits
from datashoal.torch_ranges import CheckpointIndex as _DataShoalCheckpointIndex


# DataShoal budgets one materialized tensor at 1 GiB by default. A model can
# store a larger single weight: Apertus 1.5 keeps a 266752 x 4096 bf16 embedding
# (2.04 GiB), and a lazy checkpoint shell cannot run the embedding forward
# without reading it. Model-weight reads use a fixed 2.5 GiB budget, which
# covers bf16/fp16 checkpoints of that size with headroom while keeping an
# absolute bound. The same tensor in fp32 needs 4.37 GiB and is not covered.
MODEL_WEIGHT_MATERIALIZATION_BYTES = int(2.5 * (1 << 30))


def model_weight_limits() -> TensorLimits:
    """Archive limits with the model-weight materialization budget."""

    return replace(TensorLimits(), max_materialized_bytes=MODEL_WEIGHT_MATERIALIZATION_BYTES)


class CheckpointIndex(_DataShoalCheckpointIndex):
    """Checkpoint index that reads model weights under the fixed budget.

    An explicit ``limits`` is honored unchanged.
    """

    def __init__(self, files, *, limits=None):
        super().__init__(
            files,
            limits=model_weight_limits() if limits is None else limits,
        )
