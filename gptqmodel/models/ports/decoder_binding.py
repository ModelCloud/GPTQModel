# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Resolve nested decoder metadata once at the checkpoint boundary."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DecoderBinding:
    config: type
    factory: type
    placement: tuple[str, ...] = ()
    output: str = "lm_head"


def resolve_decoder(raw, bindings, owner, *, default=None):
    names = raw.get("architectures")
    family = raw.get("model_type")
    if not names and default:
        if family is None:
            names = [default]
        else:
            names = [name for name, binding in bindings.items() if binding.config.model_type == family]
            if not names:
                raise ValueError(f"Unsupported {owner} decoder: {family!r}")
    if not isinstance(names, list) or len(names) != 1 or not isinstance(names[0], str):
        raise ValueError(f"{owner} llm_config must declare exactly one architecture")
    binding = bindings.get(names[0])
    if binding is None:
        raise ValueError(f"Unsupported {owner} decoder: {names[0]!r}")
    if family is not None and family != binding.config.model_type:
        raise ValueError(f"{owner} decoder architecture/model_type mismatch")
    raw["architectures"] = names
    return binding


class BoundDecoderConfig:
    """Factories are process-local and never part of a serialized config."""

    def to_dict(self):
        data = super().to_dict()
        data.pop("decoder_binding", None)
        return data
