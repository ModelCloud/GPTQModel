# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import torch
from torch import nn

from gptqmodel_torch.activations import ACT2FN

from ..native.roberta.modeling_roberta import RobertaLayer
from .prenorm import PreNormEncoder


class Adapter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense1 = nn.Linear(config.hidden_size, config.hidden_size // config.adapter_reduction_factor)
        self.dense2 = nn.Linear(self.dense1.out_features, config.hidden_size)
        self.activation = ACT2FN[config.hidden_act]

    def forward(self, hidden):
        return self.dense2(self.activation(self.dense1(hidden)))


class AdapterLayer(RobertaLayer):
    def __init__(self, config, index):
        super().__init__(config, index)
        self.config = config
        self.output.adapter_modules = nn.ModuleDict({name: Adapter(config) for name in config.languages})
        if config.adapter_layer_norm:
            self.output.adapter_layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def _attention(self, attention, hidden, mask, cache, **kwargs):
        out = attention.output
        normalized = out.LayerNorm(hidden) if self.config.pre_norm else hidden
        attended, _ = attention.self(normalized, attention_mask=mask, cache=cache, **kwargs)
        residual = hidden + out.dropout(out.dense(attended))
        return residual if self.config.pre_norm else out.LayerNorm(residual)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        cache=None,
        lang_ids=None,
        **kwargs,
    ):
        config = self.config
        hidden = self._attention(self.attention, hidden_states, attention_mask, cache, **kwargs)
        if encoder_hidden_states is not None:
            hidden = self._attention(
                self.crossattention,
                hidden,
                encoder_attention_mask,
                cache,
                encoder_hidden_states=encoder_hidden_states,
                **kwargs,
            )
        out = self.output
        ffn_input = out.LayerNorm(hidden) if config.pre_norm else hidden
        residual = hidden + out.dropout(out.dense(self.intermediate(ffn_input)))
        if config.adapter_layer_norm:
            adapter_input = out.adapter_layer_norm(residual)
        elif config.adapter_reuse_layer_norm:
            adapter_input = out.LayerNorm(residual)
        else:
            adapter_input = residual
        if lang_ids is None:
            if config.default_language is None:
                raise ValueError("X-MOD requires lang_ids or a configured default_language")
            adapted = out.adapter_modules[config.default_language](adapter_input)
        else:
            adapted = torch.empty_like(adapter_input)
            for language in lang_ids.unique().tolist():
                selected = lang_ids == language
                adapted[selected] = out.adapter_modules[config.languages[language]](adapter_input[selected])
        residual = adapter_input if config.ln_before_adapter else residual
        hidden = residual + out.dropout(adapted)
        return hidden if config.pre_norm else out.LayerNorm(hidden)


class AdapterEncoder(nn.Module):
    forward = PreNormEncoder.forward

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.gradient_checkpointing = False
        self.layer = nn.ModuleList(AdapterLayer(config, i) for i in range(config.num_hidden_layers))
