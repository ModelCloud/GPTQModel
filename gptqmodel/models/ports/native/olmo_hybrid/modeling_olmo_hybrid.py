# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""OLMo decoder alternating gated delta recurrence and post-normalized attention."""
import torch
from torch import nn
from transformers.generation import GenerationMixin
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast

from .._qwen_delta import GatedDeltaNet, GatedRMSNorm
from ..granitemoehybrid.modeling_granitemoehybrid import GraniteMoeHybridModel
from ..olmo2 import modeling_olmo2 as olmo
from .configuration_olmo_hybrid import OlmoHybridConfig

class OlmoHybridRotaryEmbedding(olmo.Olmo2RotaryEmbedding):
    pass


class OlmoHybridMLP(olmo.Olmo2MLP):
    pass


class OlmoHybridRMSNorm(olmo.Olmo2RMSNorm):
    pass


class OlmoHybridRMSNormGated(GatedRMSNorm):
    pass


class OlmoHybridAttention(olmo.Olmo2Attention):
    norm_class = OlmoHybridRMSNorm


class OlmoHybridAttentionDecoderLayer(olmo.Olmo2DecoderLayer):
    attention_class = OlmoHybridAttention
    norm_class = OlmoHybridRMSNorm
    mlp_class = OlmoHybridMLP


class OlmoHybridGatedDeltaNet(GatedDeltaNet):
    def __init__(self, config, layer_idx):
        nn.Module.__init__(self)
        self.layer_idx = layer_idx
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.allow_neg_eigval = config.linear_allow_neg_eigval
        self.A_log = nn.Parameter(torch.empty(self.num_v_heads).uniform_(config.linear_a_log_min, config.linear_a_log_max).log())
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        width = config.hidden_size
        self.q_proj = nn.Linear(width, self.key_dim, bias=False)
        self.k_proj = nn.Linear(width, self.key_dim, bias=False)
        self.v_proj = nn.Linear(width, self.value_dim, bias=False)
        self.a_proj = nn.Linear(width, self.num_v_heads, bias=False)
        self.b_proj = nn.Linear(width, self.num_v_heads, bias=False)
        self.g_proj = nn.Linear(width, self.value_dim, bias=False)
        self.o_proj = nn.Linear(self.value_dim, width, bias=False)
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, self.conv_kernel_size, groups=self.conv_dim,
                                padding=self.conv_kernel_size - 1, bias=False)
        self.o_norm = OlmoHybridRMSNormGated(self.head_v_dim, 1e-5)

    @property
    def norm(self):
        return self.o_norm

    @property
    def out_proj(self):
        return self.o_proj

    def _project(self, x):
        qkv = torch.cat((self.q_proj(x), self.k_proj(x), self.v_proj(x)), dim=-1)
        gate = self.g_proj(x).unflatten(-1, (self.num_v_heads, self.head_v_dim))
        return qkv, gate, self.b_proj(x), self.a_proj(x)


class OlmoHybridLinearAttentionDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.mlp = OlmoHybridMLP(config)
        self.input_layernorm = OlmoHybridRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = OlmoHybridRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.linear_attn = OlmoHybridGatedDeltaNet(config, layer_idx)

    def forward(self, hidden_states, attention_mask=None, cache=None, **kwargs):
        hidden_states = hidden_states + self.linear_attn(self.input_layernorm(hidden_states), attention_mask=attention_mask, cache=cache)
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class OlmoHybridPreTrainedModel(olmo.Olmo2PreTrainedModel):
    config_class = OlmoHybridConfig
    _can_record_outputs = {"hidden_states": [OlmoHybridAttentionDecoderLayer, OlmoHybridLinearAttentionDecoderLayer],
                           "attentions": OlmoHybridAttention}


class OlmoHybridModel(OlmoHybridPreTrainedModel):
    forward = GraniteMoeHybridModel.forward
    output_class = BaseModelOutputWithPast

    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList((OlmoHybridLinearAttentionDecoderLayer if kind == "linear_attention" else OlmoHybridAttentionDecoderLayer)(config, i)
                                    for i, kind in enumerate(config.layer_types))
        self.norm = OlmoHybridRMSNorm(config.hidden_size, config.rms_norm_eps)
        # Released OLMo Hybrid checkpoints declare ``rope_parameters`` with a
        # null ``rope_theta`` and no RoPE at all; Transformers leaves
        # ``rotary_emb`` unset for them.
        self.rotary_emb = (
            OlmoHybridRotaryEmbedding(config)
            if getattr(config, "rope_parameters", None) is not None
            and config.rope_parameters.get("rope_theta") is not None
            else None
        )
        self.gradient_checkpointing = False
        self.post_init()


class OlmoHybridForCausalLM(OlmoHybridPreTrainedModel, GenerationMixin):
    forward = olmo.Olmo2ForCausalLM.forward
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = OlmoHybridModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()
