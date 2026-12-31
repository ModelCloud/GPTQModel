# Contact: qubitium@modelcloud.ai, x.com/qubitium


from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..fusable import FusableConfig
from ..local import LocalModelLoader
from .llama import LlamaQModel


class Mistral3GPTQ(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    lazy_checkpoint_aliases = (
        (r"\.transformer\.layers\.(\d+)\.self_attn\.", r".transformer.layers.\1.attention."),
    )

    fusable = FusableConfig("mistral3").merge(LlamaQModel.fusable, source_model_type="mistral")

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForPreTraining",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
    )

    require_load_processor = True

    # The decoder is the verified Mistral/Llama layout, so q/k/v share the post-norm
    # hidden state and gate/up share the MLP input. The tags stay inert until the
    # `mistral3` model type itself is listed here: that needs a real (tiny) forward
    # of the vision wrapper, which `AutoModelForCausalLM.from_config` cannot build.
    pre_lm_head_norm_module = ["model.language_model.norm", "model.norm"]

    module_tree = [
        "model",
        "language_model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0:in=x", "k:0:in=x", "v:0:in=x", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp": ("gate:0:in=x", "up:0:in=x", "down:1"),
        }
    ]
