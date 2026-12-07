# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Autoregressive trajectory prediction with a GPT-2 backbone."""

from dataclasses import dataclass

import torch
from torch import nn
from transformers.utils import ModelOutput

from ..auto import NativePreTrainedModel
from ..gpt2.modeling_gpt2 import GPT2Model, GPT2PreTrainedModel
from .configuration_decision_transformer import DecisionTransformerConfig


@dataclass
class DecisionTransformerOutput(ModelOutput):
    state_preds: torch.Tensor | None = None
    action_preds: torch.Tensor | None = None
    return_preds: torch.Tensor | None = None
    hidden_states: tuple | None = None
    attentions: tuple | None = None
    last_hidden_state: torch.Tensor | None = None


class DecisionTransformerGPT2PreTrainedModel(GPT2PreTrainedModel):
    config_class = DecisionTransformerConfig


class DecisionTransformerGPT2Model(GPT2Model, DecisionTransformerGPT2PreTrainedModel):
    config_class = DecisionTransformerConfig


class DecisionTransformerPreTrainedModel(NativePreTrainedModel):
    config_class = DecisionTransformerConfig
    base_model_prefix = "decision_transformer"
    supports_gradient_checkpointing = True
    _supports_sdpa = True


class DecisionTransformerModel(DecisionTransformerPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.hidden_size = width = config.hidden_size
        self.encoder = DecisionTransformerGPT2Model(config)
        self.embed_timestep = nn.Embedding(config.max_ep_len, width)
        self.embed_return = nn.Linear(1, width)
        self.embed_state = nn.Linear(config.state_dim, width)
        self.embed_action = nn.Linear(config.act_dim, width)
        self.embed_ln = nn.LayerNorm(width)
        self.predict_state = nn.Linear(width, config.state_dim)
        self.predict_action = nn.Sequential(nn.Linear(width, config.act_dim))
        if config.action_tanh:
            self.predict_action.append(nn.Tanh())
        self.predict_return = nn.Linear(width, 1)
        self.post_init()

    def forward(self, states=None, actions=None, rewards=None, returns_to_go=None, timesteps=None,
                attention_mask=None, output_hidden_states=None, output_attentions=None, return_dict=None, **kwargs):
        time = self.embed_timestep(timesteps)
        tokens = torch.stack((self.embed_return(returns_to_go) + time, self.embed_state(states) + time,
                              self.embed_action(actions) + time), dim=2)
        embeddings = self.embed_ln(tokens.flatten(1, 2))
        if attention_mask is None:
            attention_mask = torch.ones_like(timesteps)
        mask = attention_mask.repeat_interleave(3, dim=1)
        encoded = self.encoder(inputs_embeds=embeddings, attention_mask=mask, position_ids=torch.zeros_like(mask, dtype=torch.long),
                               output_hidden_states=output_hidden_states, output_attentions=output_attentions, return_dict=True)
        trajectory = encoded.last_hidden_state.unflatten(1, (states.size(1), 3))
        state = self.predict_state(trajectory[:, :, 2])
        action = self.predict_action(trajectory[:, :, 1])
        returns = self.predict_return(trajectory[:, :, 2])
        if not (self.config.return_dict if return_dict is None else return_dict):
            return state, action, returns
        return DecisionTransformerOutput(state, action, returns, encoded.hidden_states, encoded.attentions, encoded.last_hidden_state)


__all__ = ["DecisionTransformerGPT2Model", "DecisionTransformerGPT2PreTrainedModel", "DecisionTransformerModel",
           "DecisionTransformerPreTrainedModel"]
