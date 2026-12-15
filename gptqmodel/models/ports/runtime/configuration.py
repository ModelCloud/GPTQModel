# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Configuration primitives shared by the ported configs.

The configs subclass the framework's dataclass machinery and registry coupling
(``CONFIG_MAPPING``), so the base classes are re-exported. The layer-type
remap and ``classproperty`` are small and pure, so the package owns them.
"""

from transformers.configuration_utils import (
    PreTrainedConfig,
    PretrainedConfig,
    SubConfigSpec,
)


# Legacy layer-type names from released configs, mapped to the Transformers
# 5.26 ABI spelling.
_LEGACY_LAYER_TYPE_REMAP = {
    "mamba": "linear_attention",
    "attention": "full_attention",
    "deepseek_sparse_attention": "indexed_attention",
    "qwen_sparse_attention": "indexed_attention",
    "minimax_m3_sparse": "indexed_attention",
}


class classproperty(property):
    """A property evaluated on the owning class rather than the instance."""

    def __get__(self, owner_self, owner_cls):
        return self.fget(owner_cls)


def remap_legacy_layer_types(layer_types=None, config=None):
    """Translate legacy layer-type names to the canonical 5.26 spelling.

    Pass either ``layer_types`` and get a remapped list back, or ``config``
    and remap its ``layer_types`` / ``mtp_layer_types`` attributes in place.
    """
    if (layer_types is None) ^ (config is not None):
        raise ValueError("This function must take exactly one of `layer_types` or `config`")

    if layer_types is not None:
        return [_LEGACY_LAYER_TYPE_REMAP.get(layer_type, layer_type) for layer_type in layer_types]

    for name in ("layer_types", "mtp_layer_types"):
        value = getattr(config, name, None)
        if value is None:
            continue
        remapped = remap_legacy_layer_types(value)
        if remapped != value:
            setattr(config, name, remapped)
    return None


__all__ = [
    "PreTrainedConfig",
    "PretrainedConfig",
    "SubConfigSpec",
    "classproperty",
    "remap_legacy_layer_types",
]
