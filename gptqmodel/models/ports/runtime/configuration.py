# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Seam for the framework configuration base classes used by the ported configs.

The configs subclass and rely on the framework's dataclass machinery and
registry coupling (``CONFIG_MAPPING``), so this module re-exports the exact
framework classes. Owning configuration is a later step; every port imports
from here instead of ``transformers.configuration_utils``.
"""

from transformers.configuration_utils import (
    PreTrainedConfig,
    PretrainedConfig,
    SubConfigSpec,
    classproperty,
    remap_legacy_layer_types,
)


__all__ = [
    "PreTrainedConfig",
    "PretrainedConfig",
    "SubConfigSpec",
    "classproperty",
    "remap_legacy_layer_types",
]
