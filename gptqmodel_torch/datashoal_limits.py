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
# (2.04 GiB), and Gemma 3n keeps a 262144 x 7680 bf16 per-layer embedding
# (3.75 GiB). A lazy checkpoint shell cannot run the embedding forward without
# reading it. Model-weight reads use a fixed 4 GiB budget, which covers those
# bf16/fp16 checkpoints while keeping an absolute bound.
MODEL_WEIGHT_MATERIALIZATION_BYTES = int(4 * (1 << 30))


def model_weight_limits() -> TensorLimits:
    """Archive limits with the model-weight materialization budget."""

    return replace(TensorLimits(), max_materialized_bytes=MODEL_WEIGHT_MATERIALIZATION_BYTES)


class CheckpointIndex(_DataShoalCheckpointIndex):
    """Checkpoint index that reads model weights under the fixed budget.

    An explicit ``limits`` is honored unchanged. With the model-weight default,
    a single tensor that is larger than the budget (a 256000 x 3584 fp32
    embedding is 3.4 GiB) gets a per-tensor allowance for exactly its own
    byte size; every other tensor keeps the fixed bound and the shared shard
    read.
    """

    def __init__(self, files, *, limits=None):
        auto_allowance = limits is None
        super().__init__(
            files,
            limits=model_weight_limits() if auto_allowance else limits,
        )
        if auto_allowance:
            self._allow_oversized_tensors()

    def _allow_oversized_tensors(self):
        for name, ref in tuple(self.refs.items()):
            if ref.wire.nbytes > ref.limits.max_materialized_bytes:
                self.refs[name] = replace(
                    ref,
                    limits=replace(ref.limits, max_materialized_bytes=ref.wire.nbytes),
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
