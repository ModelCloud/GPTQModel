# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Equivalent EXAONE 3 owners in Transformers-native and release safetensors."""

from types import SimpleNamespace

from gptqmodel_torch.exaone_keys import checkpoint_key_mapping


NATIVE_CHECKPOINT_ALIASES = tuple(
    SimpleNamespace(source_patterns=[source], target_patterns=[target], operations=[])
    for source, target in checkpoint_key_mapping(native_to_release=False).items()
)
