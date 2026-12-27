# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
# Adapted from Defuser 0.0.35 for GPT-QModel.

# Adapted from intel/auto-round
# at https://github.com/intel/auto-round/blob/main/auto_round/special_model_handler.py

from gptqmodel_torch.defusing.modeling.replace_modules import apply_replacements, release_original_module_


def update_module(
    model,
    cleanup_original: bool = True,
    max_layers: int | None = None,
    filter_rules=None,
):
    """Run Defuser's replacement pipeline and optionally drop original modules."""
    model = apply_replacements(model, max_layers=max_layers, filter_rules=filter_rules)

    if cleanup_original:
        release_original_module_(model)

    return model
