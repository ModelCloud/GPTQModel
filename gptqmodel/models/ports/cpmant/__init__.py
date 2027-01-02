# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CPM-Ant's prompt-conditioned decoder and segment-relative attention bias."""
from torch import nn

from gptqmodel_torch.cpmant_layers import CpmAntAttn, CpmAntLayer, build_backbone, decode
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.text_traits import TextTraits

from ..configuration import ModelingConfig
from ..inkling2_loop.conversion import CheckpointRename
from ..native.auto import NativeModelBase
from ..native.llama.modeling_llama import LlamaForCausalLM
from ..runtime import (
    BaseModelOutputWithPast,
    DynamicCache,
    GenerationMixin,
    GradientCheckpointingLayer,
    capture_outputs,
    get_checkpoint_conversion_mapping,
    merge_with_config_defaults,
    register_checkpoint_conversion_mapping,
)


_CHECKPOINT_CONVERSION_MAPPING = [
    CheckpointRename(source_patterns=r"\.position_bias\.relative_attention_bias", target_patterns=".position_bias.relative_attn_bias"),
    CheckpointRename(source_patterns=r"\.self_att\.self_attention\.", target_patterns=r".self_attn.attn."),
    CheckpointRename(source_patterns=r"\.self_att\.layernorm_before_attention\.", target_patterns=r".self_attn.layernorm_before_attn."),
    CheckpointRename(source_patterns=r"\.self_attn\.attn\.project_q\.", target_patterns=r".self_attn.attn.q."),
    CheckpointRename(source_patterns=r"\.self_attn\.attn\.project_k\.", target_patterns=r".self_attn.attn.k."),
    CheckpointRename(source_patterns=r"\.self_attn\.attn\.project_v\.", target_patterns=r".self_attn.attn.v."),
    CheckpointRename(source_patterns=r"\.self_attn\.attn\.attention_out\.", target_patterns=r".self_attn.attn.out."),
    CheckpointRename(source_patterns=r"\.ffn\.ffn\.", target_patterns=r".mlp.ffn."),
    CheckpointRename(source_patterns=r"\.ffn\.layernorm_before_ffn\.", target_patterns=r".mlp.layernorm_before_ffn."),
]
if get_checkpoint_conversion_mapping("cpmant") is None:
    register_checkpoint_conversion_mapping("cpmant", _CHECKPOINT_CONVERSION_MAPPING)


class CpmAntConfig(ModelingConfig):
    model_type = "cpmant"
    vocab_size: int = 30720
    hidden_size: int = 4096
    num_attention_heads: int = 32
    dim_head: int = 128
    dim_ff: int = 10240
    num_hidden_layers: int = 48
    dropout_p: float = 0.0
    position_bias_num_buckets: int = 512
    position_bias_max_distance: int = 2048
    eps: float = 1e-6
    init_std: float = 1.0
    prompt_types: int = 32
    prompt_length: int = 32
    segment_types: int = 32
    use_cache: bool = True
    tie_word_embeddings: bool = True


class CpmAntDecoderLayer(CpmAntLayer, GradientCheckpointingLayer):
    pass


class CpmAntModel(NativeModelBase):
    config_class = CpmAntConfig
    base_model_prefix = "cpmant"
    no_split_modules = ["CpmAntDecoderLayer"]
    _can_record_outputs = {"hidden_states": CpmAntDecoderLayer, "attentions": CpmAntAttn}

    def __init__(self, config):
        super().__init__(config)
        build_backbone(self, config, CpmAntDecoderLayer)
        self.post_init()

    def get_input_embeddings(self):
        return self.input_embedding

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, cache=None, use_cache=None, **kwargs):
        if input_ids is None:
            raise ValueError("CPM-Ant requires token IDs to select prompt and segment embeddings.")
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        hidden = decode(self, input_ids, self.config, cache)
        return BaseModelOutputWithPast(last_hidden_state=hidden, cache=cache)


class CpmAntForCausalLM(NativeModelBase, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, position_ids=True, logits_to_keep=True)
    @property
    def text_traits(self):
        return TextTraits(
            full_prefill=True, prompt_length=self.config.prompt_length
        )

    config_class = CpmAntConfig
    base_model_prefix = "cpmant"
    no_split_modules = CpmAntModel.no_split_modules
    _can_record_outputs = CpmAntModel._can_record_outputs
    forward = LlamaForCausalLM.forward

    def __init__(self, config):
        super().__init__(config)
        self.cpmant = CpmAntModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()

    @property
    def model(self):
        return self.cpmant

    def prepare_inputs_for_generation(self, input_ids, cache=None, **kwargs):
        return {"input_ids": input_ids, "cache": cache, "use_cache": kwargs.get("use_cache", True)}
