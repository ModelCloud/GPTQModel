# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Read-only projection inventory. Never retain modules or materialize weights."""

from dataclasses import asdict, dataclass

from torch import nn

from ..nn_modules.qlinear import BaseQuantLinear


@dataclass(frozen=True)
class ProjectionExecution:
    path: str
    kernel: str
    in_features: int
    out_features: int
    bits: str | None
    format: str | None
    bias: bool
    bias_policy: str | None
    bias_dtype: str | None
    activation_dtype: str | None
    adapter: str | None
    rank: int | None
    fusion: str | None
    fusion_reason: str | None
    fusion_blocker: str | None
    fused_calls: int | None
    adapter_terms: tuple[tuple[int, float], ...]
    reduced_base_dtype: str | None
    output_dtype: str | None


def _label(value):
    return None if value is None else str(getattr(value, "value", value))


class ExecutionPlan:
    """Snapshot of the installed model in the current adapter context."""

    def __init__(self, model, fusion=None, *, routes=None):
        self.routes = routes
        from ..adapter.manager import _WeightedLora
        from ..nn_modules.qlinear._adapter_output import reduced_base_dtype
        from ..nn_modules.qlinear.torch import TorchLinear

        decisions = {}
        runtime = {}
        if fusion is not None:
            for group in getattr(fusion, "groups", ()):
                runtime[id(group.decision)] = (group.snapshot_reason(), group.calls)
            for decision in fusion.decisions:
                for path in decision.paths:
                    key = f"{decision.parent}.{path.rsplit('.', 1)[-1]}"
                    if decision.enabled or key not in decisions:
                        decisions[key] = decision

        self._entries = {}
        for path, module in model.named_modules(remove_duplicate=False):
            if not isinstance(module, (BaseQuantLinear, nn.Linear)):
                continue
            bias = getattr(module, "bias", None)
            adapter = getattr(module, "adapter", None)
            dtype = getattr(module, "_forward_dtype_lock", None)
            torch_linear = type(module) is TorchLinear
            terms = ()
            if isinstance(adapter, _WeightedLora):
                terms = tuple((term.rank, factor) for term, factor in adapter.terms)
            decision = decisions.get(path)
            blocker, calls = runtime.get(id(decision), (None, None))
            self._entries[path] = ProjectionExecution(
                path=path,
                kernel=type(module).__name__,
                in_features=module.in_features,
                out_features=module.out_features,
                bits=_label(getattr(module, "bits", None)),
                format=_label(getattr(module, "format", None)),
                bias=bias is not None,
                bias_policy=_label(getattr(module, "projection_bias", None)),
                bias_dtype=_label(getattr(bias, "dtype", None)),
                activation_dtype=_label(dtype),
                adapter_terms=terms,
                reduced_base_dtype=_label(reduced_base_dtype(dtype, bias, adapter)) if torch_linear else None,
                output_dtype=_label(dtype) if torch_linear else None,
                adapter=type(adapter).__name__ if adapter is not None else None,
                rank=getattr(adapter, "rank", None),
                fusion=decision.family if decision is not None and decision.enabled else None,
                fusion_reason=decision.reason if decision and decision.reason else None,
                fusion_blocker=blocker,
                fused_calls=calls,
            )

    def explain(self, path: str) -> ProjectionExecution:
        """Look up an exact path relative to the underlying model."""
        return self._entries[path]

    def to_dict(self):
        """Return a JSON-compatible inventory keyed by model path."""
        return {name: asdict(entry) for name, entry in self._entries.items()}
