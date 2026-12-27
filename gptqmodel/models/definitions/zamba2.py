# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from .zamba import ZambaQModel, _zamba_module_tree


class Zamba2QModel(ZambaQModel):
    module_tree = _zamba_module_tree("shared_transformer")
