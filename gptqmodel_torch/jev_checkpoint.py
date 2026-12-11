# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Safetensors input handling for the published JEV decision checkpoints."""

from dataclasses import dataclass
from math import isfinite

import pcre

from .checkpoint import _FLOAT_TYPES
from .checkpoint_metadata import checkpoint_config, source_file
from .datashoal_limits import CheckpointIndex


# This published PEFT target expression covers the dense Gemma 4 projections.
_GEV_TARGETS = pcre.compile(r"model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)")


def _adapter_match(targets):
    if isinstance(targets, list) and targets and all(isinstance(key, str) and key for key in targets):
        modules = frozenset(targets)
        return lambda owner: owner.rsplit(".", 1)[-1] in modules
    if targets == _GEV_TARGETS.pattern:
        return lambda owner: _GEV_TARGETS.fullmatch(owner) is not None
    raise ValueError("Unsupported JEV LoRA target modules")


@dataclass(frozen=True)
class _LoraWeight:
    base: object
    a: object
    b: object
    scale: float

    @property
    def name(self):
        return self.base.name

    @property
    def shape(self):
        return self.base.shape

    @property
    def dtype(self):
        return self.base.dtype

    @property
    def row_bytes(self):
        # Packing also holds the FP32 base and delta before rounding to the base dtype.
        return 12 * self.shape[1]

    def load(self, *, rows=None):
        base = self.base.load(rows=rows)
        delta = self.b.load(rows=rows).float() @ self.a.load().float()
        return delta.mul_(self.scale).add_(base.float()).to(base.dtype)


def _merge_adapter(source, refs, subfolder):
    config = checkpoint_config(source, subfolder + "/adapter_config.json")
    if (
        config.get("peft_type") != "LORA" or config.get("bias", "none") != "none"
        or any(config.get(key) for key in (
            "alpha_pattern", "rank_pattern", "use_dora", "use_rslora", "use_qalora", "fan_in_fan_out",
            "layer_replication", "modules_to_save", "lora_bias", "alora_invocation_tokens",
            "exclude_modules", "layers_to_transform", "target_parameters",
        ))
    ):
        raise ValueError("Native JEV conversion supports plain, uniform-rank linear LoRA")
    rank, alpha, targets = (config.get(key) for key in ("r", "lora_alpha", "target_modules"))
    if (
        type(rank) is not int or rank <= 0 or type(alpha) not in (int, float) or not isfinite(alpha) or alpha <= 0
    ):
        raise ValueError("Invalid JEV LoRA rank or scaling")
    targeted = _adapter_match(targets)
    weights = CheckpointIndex([source_file(source, subfolder + "/adapter_model.safetensors")]).refs
    pairs = {}
    for name, base in refs.items():
        owner, _, leaf = name.rpartition(".")
        if leaf != "weight" or not targeted(owner):
            continue
        key = "base_model.model." + owner
        aname, bname = (f"{key}.lora_{factor}.weight" for factor in ("A", "B"))
        a, b = weights.get(aname), weights.get(bname)
        if (
            len(base.shape) != 2 or a is None or b is None
            or a.shape != (rank, base.shape[1]) or b.shape != (base.shape[0], rank)
            or any(ref.dtype not in _FLOAT_TYPES for ref in (base, a, b))
        ):
            raise ValueError(f"Invalid or missing JEV LoRA factors for {name}")
        pairs[name] = _LoraWeight(base, a, b, alpha / rank)
    if not pairs or {ref.name for pair in pairs.values() for ref in (pair.a, pair.b)} != weights.keys():
        raise ValueError("JEV LoRA tensors do not exactly match the declared target projections")
    return {**refs, **pairs}


def prepare_decision_source(source, refs, layout):
    head_file = layout.get("head")
    if head_file not in ("head.safetensors", "readout.safetensors"):
        raise ValueError("Unsupported JEV decision head file")
    head = CheckpointIndex([source_file(source, head_file)]).refs
    if head_file == "head.safetensors":
        if head.keys() != {"proj.weight", "proj.bias"}:
            raise ValueError("Expected JEV slot weight and bias")
    else:
        if head.keys() != {"weight"}:
            raise ValueError("Expected a single JEV code readout weight")
        head = {"proj.weight": head["weight"]}

    backbone = {name: ref for name, ref in refs.items() if name != "lm_head.weight"}
    if layout.get("adapter") is not None:
        backbone = _merge_adapter(source, backbone, layout["adapter"])
    # D3 publishes Qwen3_5Model's bare backbone hierarchy.
    backbone = {
        name if name.startswith("model.") else "model." + name: ref for name, ref in backbone.items()
    }
    if len(backbone) != len(refs) - int("lm_head.weight" in refs):
        raise ValueError("Conflicting JEV backbone tensor names")
    return backbone, head
