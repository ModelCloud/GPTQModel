# Contact: qubitium@modelcloud.ai, x.com/qubitium

from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader


class Glm4vGPTQ(BaseQModel):
    fusable = FusableConfig("glm4v").merge(LlamaFusableConfig(), profiles=("qkv",))

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForImageTextToText",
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
            "post_attention_layernorm": ("post_attention_layernorm:!",),
            "mlp": ("gate:0", "up:0", "down:1"),
        }
    ]
