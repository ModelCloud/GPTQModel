# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from .qwen3_moe import Qwen3MoeQModel


class MellumQModel(Qwen3MoeQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.mellum.MellumConfig",
        model_class="gptqmodel.models.ports.mellum.MellumForCausalLM",
    )
    fusable = None
    defuser_generic_experts = True
    layer_modules_strict = False
    dynamic_expert_index = "num_local_experts"
    # Dense/Sparse schedules and window schedules are independent.
    module_tree = [
        "model", "layers", "#", {
            **Qwen3MoeQModel.module_tree[-1],
            "mlp:moe:?": {
                **Qwen3MoeQModel.module_tree[-1]["mlp:moe:?"],
                "": ("gate:0:in=x", "up:0:in=x", "down:1"),
            },
        },
    ]
