# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.runtime.mixer_traits import restore_mixer_buffers


class FalconMambaQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.SSM, caps.TRAIT.CAUSAL})
    SUPPORTS = frozenset()

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    pre_lm_head_norm_module = "backbone.final_layernorm"

    module_tree = [
        "backbone",
        "layers",
        "#",
        {
            "norm": ("norm:!",),
            # Convolution, activation and SSM transforms separate the linears.
            "mixer:!": ("in_proj:0:nosrc", "x_proj:1:nosrc", "out_proj:2:nosrc", "conv1d:3:!:nosrc", "dt_proj:3:!:nosrc"),
        },
    ]

    def _restore_falcon_mamba_rms_buffers(self, model) -> None:
        root = getattr(model, "backbone", None)
        for layer in getattr(root, "layers", ()):
            restore_mixer_buffers(getattr(layer, "mixer", None))

    def after_model_load(self, model, load_quantized_model=False):
        model = super().after_model_load(model, load_quantized_model=load_quantized_model)
        self._restore_falcon_mamba_rms_buffers(model)
        return model

    def pre_quantize_generate_hook_start(self):
        self._restore_falcon_mamba_rms_buffers(self.model)
