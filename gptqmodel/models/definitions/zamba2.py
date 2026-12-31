# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from .zamba import ZambaQModel, _zamba_module_tree


class Zamba2QModel(ZambaQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    module_tree = _zamba_module_tree("shared_transformer")
