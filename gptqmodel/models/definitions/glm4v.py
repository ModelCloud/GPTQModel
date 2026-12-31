# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader


_GLM4V_VISION_SAVE_REPLACEMENTS = (
    ("model.visual.final_layernorm.", "model.visual.post_layernorm."),
    (".self_attn.fused_qkv.", ".attn.qkv."),
    (".self_attn.", ".attn."),
    (".input_layernorm.", ".norm1."),
    (".post_attn_layernorm.", ".norm2."),
)
_GLM4V_VISION_LOAD_REPLACEMENTS = (
    ("model.visual.post_layernorm.", "model.visual.final_layernorm."),
    (".attn.qkv.", ".self_attn.fused_qkv."),
    (".attn.", ".self_attn."),
    (".norm1.", ".input_layernorm."),
    (".norm2.", ".post_attn_layernorm."),
)


class Glm4vGPTQ(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    fusable = FusableConfig("glm4v").merge(LlamaFusableConfig(), profiles=("qkv",))

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForImageTextToText",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
    )

    require_load_processor = True

    pre_lm_head_norm_module = ["model.language_model.norm", "model.norm"]

    @classmethod
    def checkpoint_key_for_save(cls, name: str) -> str:
        """Map canonical GLM-4V vision keys back to published HF spellings."""
        if name.startswith("model.visual."):
            for runtime, published in _GLM4V_VISION_SAVE_REPLACEMENTS:
                if runtime in name:
                    name = name.replace(runtime, published)
        return name

    @classmethod
    def checkpoint_key_for_load(cls, name: str) -> str:
        """Map published GLM-4V vision keys back to canonical runtime spellings."""
        if name.startswith("model.visual."):
            for published, runtime in _GLM4V_VISION_LOAD_REPLACEMENTS:
                if published in name:
                    name = name.replace(published, runtime)
        return name

    @classmethod
    def dense_export_key(cls, name: str) -> str:
        """Publish GLM-4V weights under stock HF spellings, keeping vision ``attn.qkv``."""
        from gptqmodel_torch.attention_keys import default_checkpoint_attn_key
        from gptqmodel_torch.checkpoint_keys import default_checkpoint_leaf

        if name.startswith("model.visual."):
            return default_checkpoint_leaf(cls.checkpoint_key_for_save(name))
        return default_checkpoint_leaf(default_checkpoint_attn_key(name))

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
