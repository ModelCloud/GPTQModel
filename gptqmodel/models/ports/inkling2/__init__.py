# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 Small uses a single traversal of the block-attention-residual decoder."""

from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.inkling2_loop_config import SinglePassConfig
from gptqmodel_torch.inkling_sliding import Inkling2SlidingAttnConfig
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..inkling2_loop.configuration import Inkling2LoopConfig, Inkling2LoopTextConfig, Inkling2LoopVisionConfig
from ..inkling2_loop.modeling import (
    Inkling2LoopForCausalLM,
    Inkling2LoopForConditionalGeneration,
    Inkling2LoopModel,
    Inkling2LoopTextModel,
)
from ..inkling2_loop.vision import Inkling2LoopVisionModel


class Inkling2VisionConfig(Inkling2LoopVisionConfig):
    model_type = "inkling2_vision"
    text_hidden_size: int = 4608


class Inkling2TextConfig(Inkling2LoopTextConfig):
    SlidingAttnConfig = Inkling2SlidingAttnConfig
    LoopConfig = SinglePassConfig
    config_groups = {**Inkling2LoopTextConfig.config_groups, "sliding_attention": SlidingAttnConfig, "loop": LoopConfig}
    model_type = "inkling2_text"
    hidden_size: int = 4608
    num_hidden_layers: int = 48
    num_attention_heads: int = 48
    head_dim: int = 128
    swa_head_dim: int = 128
    swa_num_attention_heads: int = 48
    swa_num_key_value_heads: int = 8
    log_scaling_n_floor: int = 128000
    moe_intermediate_size: int = 2304
    n_routed_experts: int = 384

    def __post_init__(self, **kwargs):
        self.loop_num_passes = 1
        self.loop_layer_index_start = self.loop_layer_index_end = 0
        super().__post_init__(**kwargs)


class Inkling2Config(Inkling2LoopConfig):
    model_type = "inkling2"
    sub_configs_defaults = {"text_config": Inkling2TextConfig, "vision_config": Inkling2VisionConfig}


class Inkling2TextModel(Inkling2LoopTextModel):
    config_class = Inkling2TextConfig


class Inkling2VisionModel(Inkling2LoopVisionModel):
    config_class = Inkling2VisionConfig


class Inkling2Model(Inkling2LoopModel):
    config_class = Inkling2Config


class Inkling2ForConditionalGeneration(Inkling2LoopForConditionalGeneration):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = Inkling2Config


class Inkling2ForCausalLM(Inkling2LoopForCausalLM):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = Inkling2TextConfig
