# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Step-3.7-Flash native port."""

from gptqmodel_torch.runtime.conversion_mapping import (
    get_checkpoint_conversion_mapping,
    register_checkpoint_conversion_mapping,
)


_mapping = get_checkpoint_conversion_mapping("Step3p7ForConditionalGeneration")
if _mapping is not None:
    for _name in ("step3p7", "Step3p7ForConditionalGeneration"):
        register_checkpoint_conversion_mapping(_name, _mapping, overwrite=True)
