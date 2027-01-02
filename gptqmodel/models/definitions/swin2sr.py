# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Pack the six MLP expansions in every full-resolution residual stage."""

from dataclasses import replace

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.swin2sr.checkpoint import checkpoint_key


class Swin2SRQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.swin2sr.configuration.Swin2SRConfig",
        model_class="gptqmodel.models.ports.swin2sr.modeling.Swin2SRForImageSuperResolution",
        processor_class="gptqmodel.models.ports.swin2sr.processing.Swin2SRProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    require_load_processor = True
    require_load_tokenizer = False
    modality = [MODALITY.IMAGE_SUPER_RESOLUTION]
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("first_convolution", "patch_embedding")
    lm_head = "decoder.0"
    # Only the 120-wide expansions are aligned to the 4-bit AWQ output packing.
    module_tree = ["stages", "#", {
        **{
            f"layers.{i}": (
                "self_attn:!", "self_attn.q:!", "self_attn.k:!", "self_attn.v:!", "self_attn.out:!",
                "self_attn.position_bias.up:!", "self_attn.position_bias.down:!",
                "post_self_attn_layernorm:!", f"mlp.up:{i}", "mlp.down:!", "post_feedforward_layernorm:!",
            ) for i in range(6)
        },
        "conv:!": (),
        "proj:!": (),
    }]

    def awq_fold_declarations(self, layer):
        return []


class Swin2SRFeaturesQModel(Swin2SRQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = replace(Swin2SRQModel.loader, model_class="gptqmodel.models.ports.swin2sr.modeling.Swin2SRModel")
    modality = []
    lm_head = "conv_after_body"
