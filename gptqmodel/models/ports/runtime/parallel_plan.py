# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native parallel execution rules keyed by model-relative module paths."""

from dataclasses import dataclass, field


@dataclass(slots=True)
class ParallelPlan:
    tp: dict[str, str] = field(default_factory=dict)
    ep: dict[str, str] = field(default_factory=dict)
    pp: dict[str, tuple[list[str], list[str]]] = field(default_factory=dict)
    fsdp: dict[str, str] = field(default_factory=dict)

    @classmethod
    def lm_head(cls, *, pipeline=True, fsdp=True, tensor_style="colwise_gather_output") -> "ParallelPlan":
        return cls(
            tp={"lm_head": tensor_style},
            pp={"lm_head": (["hidden_states"], ["logits"])} if pipeline else {},
            fsdp={"lm_head": "keep_full_weight"} if fsdp else {},
        )

    def copy(self) -> "ParallelPlan":
        return ParallelPlan(
            tp=self.tp.copy(),
            ep=self.ep.copy(),
            pp={key: (inputs.copy(), outputs.copy()) for key, (inputs, outputs) in self.pp.items()},
            fsdp=self.fsdp.copy(),
        )

    def include(self, name: str, child: "ParallelPlan") -> None:
        """Prefix child rules with their registered path in the parent."""
        for dest, source in ((self.tp, child.tp), (self.ep, child.ep), (self.pp, child.pp), (self.fsdp, child.fsdp)):
            dest.update({f"{name}.{key}": value for key, value in source.items()})
