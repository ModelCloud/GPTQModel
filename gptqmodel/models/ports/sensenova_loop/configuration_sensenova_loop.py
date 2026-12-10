# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SenseNova-Loop configuration: native Qwen3.5 plus a fixed Loop plan and optional mHC.

Adapted from `modeling_sensenova_loop.py` of sensenova/SenseNova-Loop-9B at
fa381f7c466739475e172a7d3234e77351e4f613 (Apache-2.0). The validation rules
are the upstream `execution_plan()` rules; this module only moves them to
config construction so an invalid checkpoint fails before any allocation.
"""

from huggingface_hub.dataclasses import strict

from gptqmodel_torch.sensenova_loop_ops import fixed_visit_plan

from ..native.qwen3_5.configuration_qwen3_5 import Qwen3_5Config


def execution_plan(config):
    text = config.text_config
    return fixed_visit_plan(config.loop_settings, config.mhc, text.num_hidden_layers, text.layer_types)


@strict
class SenseNovaLoopConfig(Qwen3_5Config):
    """Qwen3.5 VL config with the released `loop_settings` and `mhc` blocks.

    Construction without `loop_settings` is allowed (Transformers builds a
    default instance to compute config diffs); the model rejects it.
    """

    model_type = "sensenova_loop"

    loop_settings: dict | None = None
    mhc: dict | None = None

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.loop_settings is not None:
            execution_plan(self)


__all__ = ["SenseNovaLoopConfig", "execution_plan"]
