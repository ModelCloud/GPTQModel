"""GLM-4V mixture-of-experts vision-language model."""

from ..glm4_moe import modeling_glm4_moe as core

from transformers.modeling_outputs import (
    MoeModelOutputWithPast,
    MultimodalMoeBaseModelOutputWithPast,
    MultimodalMoeCausalLMOutputWithPast,
)

from .._qwen2_multimodal import ConditionalGeneration, MultimodalRotaryEmbedding, MultimodalTextModel
from ..glm4_moe.modeling_glm4_moe import Glm4MoeDecoderLayer, Glm4MoePreTrainedModel
from ..glm4v.modeling_glm4v import Glm4vModel, Glm4vVisionModel
from ..phi.modeling_phi import PhiRotaryEmbedding
from .configuration_glm4v_moe import Glm4vMoeConfig, Glm4vMoeVisionConfig, Glm4vMoeTextConfig


class Glm4vMoePreTrainedModel(Glm4MoePreTrainedModel):
    _can_set_experts_implementation_cached_value = True
    config_class = Glm4vMoeConfig


class Glm4vMoeVisionModel(Glm4vVisionModel):
    @classmethod
    def _can_set_experts_implementation(cls):
        return True

    config_class = Glm4vMoeVisionConfig


class Glm4vMoeTextMLP(core.Glm4MoeMLP):
    pass


class Glm4vMoeTextExperts(core.Glm4MoeExperts):
    pass


class Glm4vMoeTextTopkRouter(core.Glm4MoeTopkRouter):
    pass


class Glm4vMoeTextMoE(core.Glm4MoeMoE):
    mlp_class = Glm4vMoeTextMLP
    router_class = Glm4vMoeTextTopkRouter
    experts_class = Glm4vMoeTextExperts


class Glm4vMoeTextRMSNorm(core.Glm4MoeRMSNorm):
    pass


class Glm4vMoeTextAttention(core.Glm4MoeAttention):
    pass


class Glm4vMoeTextDecoderLayer(Glm4MoeDecoderLayer):
    mlp_class = Glm4vMoeTextMLP
    moe_class = Glm4vMoeTextMoE
    attention_class = Glm4vMoeTextAttention
    norm_class = Glm4vMoeTextRMSNorm

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.self_attn.layer_type = "full_attention"


class Glm4vMoeTextRotaryEmbedding(MultimodalRotaryEmbedding):
    compute_default_rope_parameters = staticmethod(PhiRotaryEmbedding.compute_default_rope_parameters)


class Glm4vMoeTextModel(MultimodalTextModel, Glm4vMoePreTrainedModel):
    _can_set_experts_implementation_cached_value = True
    config_class = Glm4vMoeTextConfig
    layer_class = Glm4vMoeTextDecoderLayer
    rotary_class = Glm4vMoeTextRotaryEmbedding
    output_class = MoeModelOutputWithPast
    _can_record_outputs = Glm4MoePreTrainedModel._can_record_outputs


class Glm4vMoeModel(Glm4vModel, Glm4vMoePreTrainedModel):
    _can_set_experts_implementation_cached_value = True
    config_class = Glm4vMoeConfig
    vision_class = Glm4vMoeVisionModel
    text_class = Glm4vMoeTextModel
    output_class = MultimodalMoeBaseModelOutputWithPast


class Glm4vMoeForConditionalGeneration(ConditionalGeneration, Glm4vMoePreTrainedModel):
    expert_count_key = "n_routed_experts"
    _can_set_experts_implementation_cached_value = True
    config_class = Glm4vMoeConfig
    composite_class = Glm4vMoeModel
    output_class = MultimodalMoeCausalLMOutputWithPast


__all__ = [
    "Glm4vMoeForConditionalGeneration",
    "Glm4vMoeModel",
    "Glm4vMoePreTrainedModel",
    "Glm4vMoeTextModel",
    "Glm4vMoeVisionModel",
]
