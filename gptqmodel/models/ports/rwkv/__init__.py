# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""RWKV-4 time mixing and channel mixing from the published WKV recurrence."""

from dataclasses import dataclass

import torch
from torch import nn

from gptqmodel_torch.cache_traits import MODEL_CACHE
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.rwkv_blocks import ChannelMix as ChannelMix
from gptqmodel_torch.rwkv_blocks import RwkvBlock
from gptqmodel_torch.rwkv_blocks import TimeMix as TimeMix
from gptqmodel_torch.rwkv_blocks import shifted as shifted
from gptqmodel_torch.text_traits import StateLayout, TextTraits

from ..configuration import ModelingConfig
from ..native.auto import NativeModelBase
from ..runtime import GenerationMixin, ModelOutput


class RwkvConfig(ModelingConfig):
    model_type = "rwkv"
    vocab_size: int = 50277
    hidden_size: int = 4096
    context_length: int = 1024
    num_hidden_layers: int = 32
    attention_hidden_size: int | None = None
    intermediate_size: int | None = None
    layer_norm_epsilon: float = 1e-5
    bos_token_id: int | None = 0
    eos_token_id: int | None = 0
    rescale_every: int = 6
    use_cache: bool = True
    tie_word_embeddings: bool = False

    def __post_init__(self, **kwargs):
        self.attention_hidden_size = self.attention_hidden_size or self.hidden_size
        self.intermediate_size = self.intermediate_size or 4 * self.hidden_size
        super().__post_init__(**kwargs)


@dataclass
class RwkvOutput(ModelOutput):
    last_hidden_state: torch.Tensor | None = None
    state: list | None = None
    hidden_states: tuple | None = None
    attentions: tuple | None = None


@dataclass
class RwkvCausalLMOutput(ModelOutput):
    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    state: list | None = None
    hidden_states: tuple | None = None
    attentions: tuple | None = None


class RwkvModel(NativeModelBase):
    config_class = RwkvConfig
    base_model_prefix = "rwkv"
    no_split_modules = ["RwkvBlock"]

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = nn.Embedding(config.vocab, config.hidden_size)
        self.blocks = nn.ModuleList(RwkvBlock(config, i) for i in range(config.layers_hidden))
        self.ln_out = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings

    def forward(self, input_ids=None, inputs_embeds=None, state=None, use_cache=None, output_hidden_states=None,
                output_attentions=None, return_dict=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds.")
        x = self.embeddings(input_ids) if inputs_embeds is None else inputs_embeds
        use_cache = self.config.use_cache if use_cache is None else use_cache
        states, hiddens, attentions = [], [], []
        for index, block in enumerate(self.blocks):
            prior = [s[..., index] for s in state] if state is not None else None
            x, next_state, attn = block(x, state=prior)
            if output_hidden_states:
                hiddens.append(x)
            if use_cache:
                states.append(next_state)
            if output_attentions:
                attentions.append(attn)
        x = self.ln_out(x)
        if output_hidden_states:
            hiddens.append(x)
        state = [torch.stack(parts, dim=-1) for parts in zip(*states)] if states else None
        output = RwkvOutput(x, state, tuple(hiddens) or None, tuple(attentions) or None)
        return output if return_dict is not False else output.to_tuple()


class RwkvForCausalLM(NativeModelBase, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, logits_to_keep=True)
    cache_traits = MODEL_CACHE
    text_traits = TextTraits(state=StateLayout.TENSOR_LIST, state_slots=5)
    config_class = RwkvConfig
    base_model_prefix = "rwkv"
    no_split_modules = ["RwkvBlock"]
    _tied_weights_keys = {"head.weight": "rwkv.embeddings.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.rwkv = RwkvModel(config)
        self.head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()

    def get_output_embeddings(self):
        return self.head

    def get_input_embeddings(self):
        return self.rwkv.embeddings

    def _update_model_kwargs_for_generation(self, outputs, model_kwargs, **kwargs):
        model_kwargs = super()._update_model_kwargs_for_generation(outputs, model_kwargs, **kwargs)
        if outputs.state is not None:
            model_kwargs["state"] = outputs.state
        return model_kwargs

    def prepare_inputs_for_generation(self, input_ids, state=None, **kwargs):
        model_inputs = super().prepare_inputs_for_generation(input_ids, **kwargs)
        if state is not None:
            model_inputs["input_ids"] = input_ids[:, -1:]
            model_inputs["state"] = state
        return model_inputs

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None, state=None, labels=None,
                use_cache=None, logits_to_keep=0, return_dict=None, **kwargs):
        out = self.rwkv(input_ids, inputs_embeds=inputs_embeds, state=state, use_cache=use_cache, **kwargs)
        indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.head(out.last_hidden_state[:, indices])
        loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab, **kwargs) if labels is not None else None
        output = RwkvCausalLMOutput(loss, logits, out.state, out.hidden_states, out.attentions)
        return output if return_dict is not False else output.to_tuple()
