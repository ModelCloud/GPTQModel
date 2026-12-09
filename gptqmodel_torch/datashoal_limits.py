# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""DataShoal materialization budgets shared by the integrated and standalone loaders."""

from collections import Counter
from dataclasses import replace
from itertools import islice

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

    def load(self, names=None, *, limits=None, **options):
        selected = self.refs.keys() if names is None else tuple(names)
        if limits is None:
            overrides = tuple(name for name in selected if self.refs[name].limits is not self.limits)
            if overrides:
                # Keep each model-specific allowance out of the shared shard read.
                for name in overrides:
                    yield from super().load((name,), limits=self.refs[name].limits, **options)
                names = selected = tuple(name for name in selected if name not in overrides)
        budget = (self.limits if limits is None else limits).max_tensors
        if not budget or len(selected) <= budget:
            yield from super().load(None if names is None else selected, limits=limits, **options)
            return

        # A sharded model can exceed the reader's reference budget even when
        # every archive fits it. Keep each call bounded without raising it.
        counts = Counter(self.refs[name].path for name in selected)
        if max(counts.values()) > budget:
            raise ValueError("Too many tensor references in one shard")
        remaining = iter(selected)
        while batch := tuple(islice(remaining, budget)):
            yield from super().load(batch, limits=limits, **options)
