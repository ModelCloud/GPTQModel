# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from torch import nn

from ..native.roberta.modeling_roberta import RobertaEncoder, RobertaLayer


class PreNormLayer(RobertaLayer):
    """Checkpoint-specific names for attention and FFN normalization, applied before each residual branch."""

    def __init__(self, config, index):
        super().__init__(config, index)
        self.attention_norm = {
            "megatron-bert": "ln",
            "roberta-prelayernorm": "LayerNorm",
            "xlm-roberta-xl": "self_attn_layer_norm",
        }[config.model_type]
        attentions = (self.attention, self.crossattention) if config.add_cross_attention else (self.attention,)
        self.attention_norms = {}
        for name, attention in zip(("self", "cross"), attentions):
            self.attention_norms[name] = attention.output.LayerNorm
            setattr(attention, self.attention_norm, attention.output.LayerNorm)
            attention.output.LayerNorm = nn.Identity()
        self.ff_norm = {
            "megatron-bert": "ln",
            "roberta-prelayernorm": "intermediate.LayerNorm",
            "xlm-roberta-xl": "LayerNorm",
        }[config.model_type]
        self.set_submodule(self.ff_norm, self.output.LayerNorm)
        self.output.LayerNorm = nn.Identity()

    def _attend(self, attention, norm, hidden, mask, cache, **kwargs):
        normalized = norm(hidden)
        attended, _ = attention.self(normalized, attention_mask=mask, cache=cache, **kwargs)
        return attention.output(attended, hidden)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        cache=None,
        **kwargs,
    ):
        hidden_states = self._attend(
            self.attention, self.attention_norms["self"], hidden_states, attention_mask, cache, **kwargs
        )
        if encoder_hidden_states is not None:
            hidden_states = self._attend(
                self.crossattention,
                self.attention_norms["cross"],
                hidden_states,
                encoder_attention_mask,
                cache,
                encoder_hidden_states=encoder_hidden_states,
                **kwargs,
            )
        intermediate = self.intermediate(self.get_submodule(self.ff_norm)(hidden_states))
        return self.output(intermediate, hidden_states)


class PreNormEncoder(nn.Module):
    forward = RobertaEncoder.forward

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.gradient_checkpointing = False
        self.layer = nn.ModuleList(PreNormLayer(config, i) for i in range(config.layers_hidden))
