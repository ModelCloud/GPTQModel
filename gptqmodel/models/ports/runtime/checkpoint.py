# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned checkpoint conversion primitives.

Ports describe released-checkpoint key renames and tensor reshapes with these
classes. The tensor operations, transform wrappers, state-dict loading engine
and conversion mapping tables are package-owned in the sibling modules.
"""

from .checkpoint_engine import (
    GroupWeightRename,
    Inkling2IndexOffsetWeightRename,
    LayerPairCollapse,
    PrefixChange,
    WeightConverter,
    WeightRenaming,
    convert_and_load_state_dict_in_model,
    is_prefix_change,
    is_weight_converter,
    is_weight_renaming,
)
from .conversion_mapping import (
    USER_REGISTERED_MAPPINGS,
    get_checkpoint_conversion_mapping,
    register_checkpoint_conversion_mapping,
)
from .conversion_ops import (
    Chunk,
    Concatenate,
    ConversionOps,
    ErnieFuseAndSplitTextVisionExperts,
    ErnieSplitAndDecoupleTextVisionExperts,
    Inkling2LoopDequantizeExperts,
    Inkling2LoopMergeMessageQueries,
    Inkling2UnpadVocab,
    Interleave,
    MergeModulelist,
    PermuteForRope,
    Split,
    Transpose,
)
from .conversion_utils import apply_converters, apply_renamings, build_glob_alternation, dot_natural_key


__all__ = [
    "USER_REGISTERED_MAPPINGS",
    "Chunk",
    "Concatenate",
    "ConversionOps",
    "ErnieFuseAndSplitTextVisionExperts",
    "ErnieSplitAndDecoupleTextVisionExperts",
    "GroupWeightRename",
    "Inkling2IndexOffsetWeightRename",
    "Inkling2LoopDequantizeExperts",
    "Inkling2LoopMergeMessageQueries",
    "Inkling2UnpadVocab",
    "Interleave",
    "LayerPairCollapse",
    "MergeModulelist",
    "PermuteForRope",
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
    "is_prefix_change",
    "is_weight_converter",
    "is_weight_renaming",
    "register_checkpoint_conversion_mapping",
]
