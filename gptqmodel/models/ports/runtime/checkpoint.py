# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Seam for the framework checkpoint conversion primitives.

Ports describe released-checkpoint key renames and tensor reshapes with these
classes. They are re-exported here so modeling code has one import surface;
owning the conversion engine is a later step.
"""

from transformers.conversion_mapping import (
    USER_REGISTERED_MAPPINGS,
    get_checkpoint_conversion_mapping,
    register_checkpoint_conversion_mapping,
)
from transformers.core_model_loading import (
    Chunk,
    Concatenate,
    ConversionOps,
    Interleave,
    MergeModulelist,
    PrefixChange,
    Split,
    Transpose,
    WeightConverter,
    WeightRenaming,
    apply_converters,
    apply_renamings,
    build_glob_alternation,
    convert_and_load_state_dict_in_model,
    dot_natural_key,
)


__all__ = [
    "USER_REGISTERED_MAPPINGS",
    "Chunk",
    "Concatenate",
    "ConversionOps",
    "Interleave",
    "MergeModulelist",
    "PrefixChange",
    "Split",
    "Transpose",
    "WeightConverter",
    "WeightRenaming",
    "apply_converters",
    "apply_renamings",
    "build_glob_alternation",
    "convert_and_load_state_dict_in_model",
    "dot_natural_key",
    "get_checkpoint_conversion_mapping",
    "register_checkpoint_conversion_mapping",
]
