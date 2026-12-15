# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..local import LocalModelLoader
from .granitemoe import granite_moe_key_for_load
from .granitemoe_swa import GraniteMoeSWAQModel


class GraniteMoeSharedQModel(GraniteMoeSWAQModel):
    """The shared dense branch and routed experts read the same normalized state."""

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.granitemoeshared.GraniteMoeSharedConfig",
        model_class="gptqmodel.models.ports.granitemoeshared.GraniteMoeSharedForCausalLM",
        checkpoint_key_for_load=granite_moe_key_for_load,
    )
