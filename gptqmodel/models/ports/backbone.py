# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

from .runtime import ModelOutput


@dataclass
class BackboneOutput(ModelOutput):
    feature_maps: tuple | None = None
    hidden_states: tuple | None = None
    attentions: tuple | None = None


def backbone_indices(names, out_features, out_indices):
    """Resolve a nonempty ordered subset of backbone stages."""
    if out_indices is None:
        if out_features is None:
            return (len(names) - 1,)
        out_indices = [names.index(name) for name in out_features]
    if any(type(i) is not int or not -len(names) <= i < len(names) for i in out_indices):
        raise ValueError("Invalid backbone stage index")
    indices = tuple(i % len(names) for i in out_indices)
    if not indices or any(a >= b for a, b in zip(indices, indices[1:])):
        raise ValueError("Backbone stages must be unique and in order")
    if out_features is not None and list(out_features) != [names[i] for i in indices]:
        raise ValueError("Backbone out_features and out_indices disagree")
    return indices
