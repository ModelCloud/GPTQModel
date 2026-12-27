# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
# Adapted from Defuser 0.0.35 for GPT-QModel.


"""GPT-QModel's package-owned module and checkpoint defusion operations."""

from .utils.common import env_flag


DEBUG_ON = env_flag("DEBUG")


def convert_model(*args, **kwargs) -> bool:
    """Convert an instantiated model using the supported defusion rules."""
    from .defuser import convert_model as _convert_model

    return _convert_model(*args, **kwargs)


def get_checkpoint_conversion_mapping(model_type):
    """Build checkpoint conversion rules for use by an integrated loader."""
    from .model_registry import get_checkpoint_conversion_mapping as _get_mapping

    return _get_mapping(model_type)


__all__ = ["DEBUG_ON", "convert_model", "get_checkpoint_conversion_mapping"]
