# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Seam for the checkpoint conversion primitives.

Ports describe released-checkpoint key renames and tensor reshapes with these
classes. The tensor operations are package-owned; the framework still provides
the transform wrappers and the state-dict loading engine until that engine is
package-owned as well.
"""

from transformers.conversion_mapping import (
    USER_REGISTERED_MAPPINGS,
    get_checkpoint_conversion_mapping,
    register_checkpoint_conversion_mapping,
)
from transformers.core_model_loading import (
    PrefixChange,
    WeightConverter,
    WeightRenaming,
    convert_and_load_state_dict_in_model,
)

from .conversion_ops import (
    Chunk,
    Concatenate,
    ConversionOps,
    Interleave,
    MergeModulelist,
    Split,
    Transpose,
)
from .conversion_utils import apply_converters, apply_renamings, build_glob_alternation, dot_natural_key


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
