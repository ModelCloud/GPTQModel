# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace

from torch import nn

from gptqmodel.capabilities import FEATURE
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..hy_v4_vl.checkpoint import checkpoint_mapping
from ..hy_v4_vl.configuration import HYV4VLTextConfig
from ..hy_v4_vl.modeling import HYV4VLTextModel, language_head_output
from ..native.auto.checkpoint import canonical_checkpoint_load_config
from ..native.deepseek_v32.modeling_deepseek_v32 import (
    DeepseekV32ForCausalLM,
    DeepseekV32ModelBase,
    DeepseekV32RotaryEmbedding,
)
from ..runtime import can_return_tuple, load_checkpoint_weights


class HYV4Config(HYV4VLTextConfig):
    model_type = "hy_v4"
    hidden_size: int = 2816
    num_hidden_layers: int = 34
    num_attention_heads: int = 32
    num_key_value_heads: int = 32
    intermediate_size: int = 6912
    moe_intermediate_size: int = 768
    q_lora_rank: int = 1536
    index_n_heads: int = 16
    projection_norm_eps: float = 1e-6

    def __post_init__(self, **kwargs):
        self.num_key_value_heads = self.num_attention_heads
        if self.rope_parameters is None:
            self.rope_parameters = {"rope_type": "default", "rope_theta": 10000.0}
        super().__post_init__(**kwargs)


class HYV4Model(HYV4VLTextModel):
    # The expert dispatcher is defined in the module that provides the reused expert bank.
    _can_set_experts_implementation = HYV4VLTextModel._can_set_experts_implementation
    config_class = HYV4Config
    rotary_embedding_class = DeepseekV32RotaryEmbedding


class HYV4ForCausalLM(DeepseekV32ForCausalLM):
    text_traits = PAGED_TEXT
    _can_set_experts_implementation = HYV4VLTextModel._can_set_experts_implementation
    config_class = HYV4Config
    strict_fp32_patterns = [*HYV4Model.strict_fp32_patterns, "lm_head"]
    attn_features = DeepseekV32ForCausalLM.attn_features - {FEATURE.ATTN_SDPA}
    no_split_modules = HYV4Model.no_split_modules
    _can_record_outputs = {}
    _keys_to_ignore_on_load_unexpected = []

    def __init__(self, config):
        DeepseekV32ModelBase.__init__(self, config)
        self.model = HYV4Model(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()

    def _load_checkpoint_weights(self, state_dict, checkpoint_files, load_config):
        rules = checkpoint_mapping(multimodal=False) + list(load_config.weight_mapping or ())
        load_config = canonical_checkpoint_load_config(
            self, state_dict, checkpoint_files, replace(load_config, weight_mapping=rules)
        )
        return load_checkpoint_weights(
            self, state_dict, checkpoint_files, load_config
        )

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None,
                inputs_embeds=None, labels=None, use_cache=None, logits_to_keep=0, **kwargs):
        output = self.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                            cache=cache, inputs_embeds=inputs_embeds, use_cache=use_cache, **kwargs)
        return language_head_output(self, output, labels, logits_to_keep, kwargs)
