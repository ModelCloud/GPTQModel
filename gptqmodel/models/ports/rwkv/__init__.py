# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""RWKV-4 time mixing and channel mixing from the published WKV recurrence."""

from dataclasses import dataclass

import torch
from torch import nn
from transformers import GenerationMixin, PreTrainedConfig
from transformers.utils import ModelOutput

from ..native.auto import NativePreTrainedModel


class RwkvConfig(PreTrainedConfig):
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


def shifted(x, last):
    first = torch.zeros_like(x[:, :1]) if last is None else last[:, None].to(x.dtype)
    return torch.cat((first, x[:, :-1]), dim=1)


class TimeMix(nn.Module):
    def __init__(self, config):
        super().__init__()
        d, a = config.hidden_size, config.attention_hidden_size
        self.time_decay = nn.Parameter(torch.zeros(a))
        self.time_first = nn.Parameter(torch.zeros(a))
        for name in ("key", "value", "receptance"):
            setattr(self, "time_mix_" + name, nn.Parameter(torch.full((1, 1, d), 0.5)))
            setattr(self, name, nn.Linear(d, a, bias=False))
        self.output = nn.Linear(a, d, bias=False)

    def forward(self, x, state):
        prior = shifted(x, state[1] if state is not None else None)
        k = self.key(torch.lerp(prior, x, self.time_mix_key)).float()
        v = self.value(torch.lerp(prior, x, self.time_mix_value)).float()
        gate = self.receptance(torch.lerp(prior, x, self.time_mix_receptance)).sigmoid()
        if state is None:
            numerator = torch.zeros_like(k[:, 0])
            denominator = torch.zeros_like(numerator)
            log_scale = torch.full_like(numerator, -1e30)
        else:
            numerator, denominator, log_scale = state[2:]
        decay = -self.time_decay.float().exp()
        values = []
        for key, value in zip(k.unbind(1), v.unbind(1)):
            biased = key + self.time_first.float()
            scale = torch.maximum(log_scale, biased)
            a, b = (log_scale - scale).exp(), (biased - scale).exp()
            values.append((numerator * a + value * b) / (denominator * a + b))
            previous = log_scale + decay
            log_scale = torch.maximum(previous, key)
            a, b = (previous - log_scale).exp(), (key - log_scale).exp()
            numerator, denominator = numerator * a + value * b, denominator * a + b
        x = self.output(torch.stack(values, dim=1).to(gate.dtype) * gate)
        return x, (numerator, denominator, log_scale)


class ChannelMix(nn.Module):
    def __init__(self, config):
        super().__init__()
        d, f = config.hidden_size, config.intermediate_size
        self.time_mix_key = nn.Parameter(torch.full((1, 1, d), 0.5))
        self.time_mix_receptance = nn.Parameter(torch.full((1, 1, d), 0.5))
        self.key = nn.Linear(d, f, bias=False)
        self.value = nn.Linear(f, d, bias=False)
        self.receptance = nn.Linear(d, d, bias=False)

    def forward(self, x, last):
        previous = shifted(x, last)
        k = self.key(torch.lerp(previous, x, self.time_mix_key)).relu().square()
        gate = self.receptance(torch.lerp(previous, x, self.time_mix_receptance)).sigmoid()
        return self.value(k) * gate


class RwkvBlock(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        if index == 0:
            self.pre_ln = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.ln1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.ln2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.attention = TimeMix(config)
        self.feed_forward = ChannelMix(config)
        self.rescale_every = config.rescale_every
        self.index = index

    def forward(self, hidden_states, state=None, **kwargs):
        if hasattr(self, "pre_ln"):
            hidden_states = self.pre_ln(hidden_states)
        scale = 1.0
        if not self.training and self.rescale_every > 0:
            scale = 2.0 ** -(self.index // self.rescale_every)
        a = self.ln1(hidden_states)
        mixed, recurrent = self.attention(a, state)
        x = hidden_states + mixed * scale
        f = self.ln2(x)
        x = x + self.feed_forward(f, state[0] if state is not None else None) * scale
        if not self.training and self.rescale_every > 0 and (self.index + 1) % self.rescale_every == 0:
            x = x * 0.5
        return x, (f[:, -1], a[:, -1], *recurrent), mixed * scale


class RwkvModel(NativePreTrainedModel):
    config_class = RwkvConfig
    base_model_prefix = "rwkv"
    _no_split_modules = ["RwkvBlock"]

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.blocks = nn.ModuleList(RwkvBlock(config, i) for i in range(config.num_hidden_layers))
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


class RwkvForCausalLM(NativePreTrainedModel, GenerationMixin):
    config_class = RwkvConfig
    base_model_prefix = "rwkv"
    _no_split_modules = ["RwkvBlock"]
    _tied_weights_keys = {"head.weight": "rwkv.embeddings.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.rwkv = RwkvModel(config)
        self.head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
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
        loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size) if labels is not None else None
        output = RwkvCausalLMOutput(loss, logits, out.state, out.hidden_states, out.attentions)
        return output if return_dict is not False else output.to_tuple()
