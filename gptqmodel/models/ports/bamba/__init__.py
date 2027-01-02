# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import torch
from torch import nn

from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.ssd_config import BambaMixerConfig
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...dispatch import is_dispatch_cache
from ..configuration_group import GroupedConfigMixin
from ..native.granitemoehybrid.modeling_granitemoehybrid import (
    GraniteMoeHybridMambaLayer,
    GraniteMoeHybridModel,
    GraniteMoeHybridModelBase,
)
from ..native.llama.configuration_llama import LlamaConfig
from ..native.llama.modeling_llama import LlamaForCausalLM, LlamaMLP, LlamaModelBase, LlamaRMSNorm
from ..native.stablelm.modeling_stablelm import StableLmAttn, StableLmRotaryEmbedding
from ..runtime import BaseModelOutputWithPast, GenerationMixin, GradientCheckpointingLayer
from ..runtime.parallel_plan import ParallelPlan


class BambaConfig(GroupedConfigMixin, LlamaConfig):
    MixerConfig = BambaMixerConfig
    config_groups = {"mixer": MixerConfig}
    model_type = "bamba"
    vocab_size: int = 128000
    intermediate_size: int = 14336
    num_key_value_heads: int = 8
    rms_norm_eps: float = 1e-5
    max_position_embeddings: int = 262144
    pad_token_id: int | None = 0
    attn_layer_indices: list | None = None
    mamba_n_heads: int = 128
    mamba_d_head: int = 64
    mamba_n_groups: int = 1
    mamba_d_state: int = 256
    mamba_d_conv: int = 4
    mamba_expand: int = 2
    mamba_chunk_size: int = 256
    mamba_conv_bias: bool = True
    mamba_proj_bias: bool = False
    time_step_limit: tuple = (0.0, float("inf"))
    z_loss_coefficient: float = 0.0
    qk_layernorm = False

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        self.rope_parameters.setdefault("partial_rotary_factor", 0.5)

    @property
    def use_qkv_bias(self):
        return self.attention_bias

    @property
    def layer_types(self):
        attention_layers = set(self.attn_layer_indices or ())
        return ["full_attention" if index in attention_layers else "linear_attention" for index in range(self.num_hidden_layers)]

    layers_block_type = layer_types


class BambaBlock(GradientCheckpointingLayer):
    def __init__(self, config, index):
        super().__init__()
        self.mlp = LlamaMLP(config)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.pre_ff_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.full_attention = config.layer_types[index] == "full_attention"
        if self.full_attention:
            self.self_attn = StableLmAttn(config, index)
            if config.attention_bias:
                self.self_attn.out = nn.Linear(config.hidden_size, config.hidden_size)
        else:
            self.mamba = GraniteMoeHybridMambaLayer(config, index)

    def forward(self, hidden_states, attention_mask=None, cache=None, position_embeddings=None, **kwargs):
        x = self.input_layernorm(hidden_states)
        if self.full_attention:
            delta, _ = self.self_attn(x, attention_mask=attention_mask, cache=cache,
                                      position_embeddings=position_embeddings, **kwargs)
        else:
            delta = self.mamba(x, attention_mask=attention_mask, cache=cache)
        x = hidden_states + delta
        return x + self.mlp(self.pre_ff_layernorm(x))


class BambaModel(GraniteMoeHybridModelBase):
    output_class = BaseModelOutputWithPast
    config_class = BambaConfig
    no_split_modules = ["BambaBlock"]
    # Transformers' Bamba modeling module has no experts interface; do not
    # inherit the cached MoE capability from GraniteMoeHybridModelBase.
    supports_experts = False
    # Every Bamba layer is full attention or a mamba recurrent layer; both
    # track cached tokens. `GraniteMoeHybridModel.forward`, reused below, reads
    # this flag from `self`.
    has_cache_layers = True
    embedding_multiplier = 1.0

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(BambaBlock(config, i) for i in range(config.layers_hidden))
        self.final_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = StableLmRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                use_cache=None, **kwargs):
        if position_ids is None:
            inputs = input_ids if inputs_embeds is None else inputs_embeds
            position_ids = torch.arange(inputs.shape[1], device=inputs.device)[None, :]
            if is_dispatch_cache(cache):
                position_ids = position_ids + cache.get_seq_length()
        return GraniteMoeHybridModel.forward(self, input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                               cache=cache, inputs_embeds=inputs_embeds, use_cache=use_cache, **kwargs)

    @property
    def norm(self):
        return self.final_layernorm


class BambaForCausalLM(LlamaModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    forward = LlamaForCausalLM.forward
    _tied_weights_keys = LlamaForCausalLM._tied_weights_keys
    parallel_defaults = ParallelPlan.lm_head(fsdp=False)
    config_class = BambaConfig
    no_split_modules = ["BambaBlock"]
    stateful = True

    def __init__(self, config):
        super().__init__(config)
        self.model = BambaModel(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()
