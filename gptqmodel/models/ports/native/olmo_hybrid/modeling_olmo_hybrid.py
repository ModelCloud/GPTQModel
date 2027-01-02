# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""OLMo decoder alternating gated delta recurrence and post-normalized attention."""
from torch import nn

from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.olmo_hybrid import OlmoGatedDeltaNet
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import BaseModelOutputWithPast, GenerationMixin, GradientCheckpointingLayer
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


class OlmoHybridAttn(olmo.Olmo2Attn):
    norm_class = OlmoHybridRMSNorm


class OlmoHybridAttnDecoderLayer(olmo.Olmo2DecoderLayer):
    attn_class = OlmoHybridAttn
    norm_class = OlmoHybridRMSNorm
    mlp_class = OlmoHybridMLP


class OlmoHybridGatedDeltaNet(OlmoGatedDeltaNet, GatedDeltaNet):
    gated_norm_class = OlmoHybridRMSNormGated


class OlmoHybridLinearAttnDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.mlp = OlmoHybridMLP(config)
        self.input_layernorm = OlmoHybridRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attn_layernorm = OlmoHybridRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.linear_attn = OlmoHybridGatedDeltaNet(config, layer_idx)

    def forward(self, hidden_states, attention_mask=None, cache=None, **kwargs):
        hidden_states = hidden_states + self.linear_attn(self.input_layernorm(hidden_states), attention_mask=attention_mask, cache=cache)
        return hidden_states + self.mlp(self.post_attn_layernorm(hidden_states))


class OlmoHybridModelBase(olmo.Olmo2ModelBase):
    config_class = OlmoHybridConfig
    _can_record_outputs = {"hidden_states": [OlmoHybridAttnDecoderLayer, OlmoHybridLinearAttnDecoderLayer],
                           "attentions": OlmoHybridAttn}


class OlmoHybridModel(OlmoHybridModelBase):
    forward = GraniteMoeHybridModel.forward
    output_class = BaseModelOutputWithPast
    # Both attention and linear-attention layers track cached tokens; the
    # shared Granite hybrid forward reads this flag from ``self``.
    has_cache_layers = True
    # The shared forward scales embeddings; OLMo Hybrid has no multiplier field.
    embedding_multiplier = 1.0

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList((OlmoHybridLinearAttnDecoderLayer if kind == "linear_attention" else OlmoHybridAttnDecoderLayer)(config, i)
                                    for i, kind in enumerate(config.layer_types))
        self.norm = OlmoHybridRMSNorm(config.hidden_size, config.rms_norm_eps)
        # Released OLMo Hybrid checkpoints declare ``rope_parameters`` with a
        # null ``rope_theta`` and no RoPE at all; Transformers leaves
        # ``rotary_emb`` unset for them.
        self.rotary_emb = (
            OlmoHybridRotaryEmbedding(config)
            if config.rope_parameters is not None
            and config.rope_parameters.get("rope_theta") is not None
            else None
        )
        self.gradient_checkpointing = False
        self.post_init()


class OlmoHybridForCausalLM(OlmoHybridModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    forward = olmo.Olmo2ForCausalLM.forward
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = OlmoHybridModel(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()
