# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader
from ..ports.runtime.mixer_traits import restore_mixer_buffers


class FalconH1QModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    fusable = FusableConfig("falcon_h1").merge(LlamaFusableConfig())

    pre_lm_head_norm_module = "model.final_layernorm"
    layers_node = "model.layers"

    module_tree= [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            # Attention and the Mamba mixer are parallel branches of one norm.
            "self_attn": ("q:0:in=x", "k:0:in=x", "v:0:in=x", "out:1"),
            # The SSM between in_proj and out_proj is not homogeneous.
            "mamba": ("in_proj:0:in=x:nosrc", "out_proj:1", "conv1d:!"),
            "pre_ff_layernorm": ("pre_ff_layernorm:!",),
            "mlp": ("gate:0", "up:0", "down:1"),
        }
    ]

    def _restore_falcon_h1_mup_buffers(self, model) -> None:
        root = getattr(model, "model", model)
        for layer in getattr(root, "layers", ()):
            restore_mixer_buffers(getattr(layer, "mamba", None))

    def after_model_load(self, model, load_quantized_model=False):
        model = super().after_model_load(model, load_quantized_model=load_quantized_model)
        self._restore_falcon_h1_mup_buffers(model)
        return model

    def pre_quantize_generate_hook_start(self):
        self._restore_falcon_h1_mup_buffers(self.model)
