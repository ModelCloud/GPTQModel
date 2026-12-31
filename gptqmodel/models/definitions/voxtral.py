# Contact: qubitium@modelcloud.ai, x.com/qubitium


from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader


class VoxtralGPTQ(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForPreTraining",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
    )

    require_load_processor = True

    pre_lm_head_norm_module = ["model.language_model.norm", "model.norm"]

    module_tree = [
        "model",
        "language_model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0", "k:0", "v:0", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp": ("gate:0", "up:0", "down:1"),
        }
    ]
