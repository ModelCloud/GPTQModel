# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Falcon Mamba selective state-space decoder."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch._higher_order_ops.associative_scan import associative_scan
from torch.nn import functional as F
from transformers import initialization as init
from transformers.cache_utils import Cache, DynamicCache
from transformers.generation import GenerationMixin
from transformers.utils import ModelOutput, can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import OutputRecorder, capture_outputs

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.nn import rms_norm

from ...runtime import GradientCheckpointingLayer, slice_logits_to_keep
from ..auto import NativePreTrainedModel
from ..llama.modeling_llama import LlamaRMSNorm
from .configuration_falcon_mamba import FalconMambaConfig


@dataclass
class FalconMambaOutput(ModelOutput):
    last_hidden_state: torch.Tensor | None = None
    cache: Cache | None = None
    hidden_states: tuple | None = None


@dataclass
class FalconMambaCausalLMOutput(ModelOutput):
    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    cache: Cache | None = None
    hidden_states: tuple | None = None


class FalconMambaRMSNorm(LlamaRMSNorm):
    pass


class FalconMambaWeightlessRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.register_buffer("weight", torch.ones(hidden_size), persistent=False)
        self.eps = eps

    def forward(self, x):
        return rms_norm(x, self.eps)


def apply_mask_to_padding_states(hidden_states, attention_mask):
    if attention_mask is None:
        return hidden_states
    active_mask = attention_mask[:, -hidden_states.size(1):]
    return hidden_states * active_mask[:, :, None].to(hidden_states.dtype)


def causal_conv1d_forward(conv1d, hidden_states, cache=None, layer_idx=0, activation="silu", **kwargs):
    length = hidden_states.shape[-1]
    width = conv1d.kernel_size[0]
    previous = cache.get_conv_state(layer_idx) if cache is not None else None
    if previous is not None and length == 1:
        source = cache.update_conv_state(hidden_states, layer_idx, conv_kernel_size=width)
        signal = F.conv1d(source, conv1d.weight, conv1d.bias, groups=conv1d.groups)[..., -1:]
    elif previous is not None:
        # The cache only needs the tail, but every new token needs its convolution window.
        history = previous[..., previous.size(-1) - (width - 1):]
        source = torch.cat((history, hidden_states), dim=-1)
        cache.update_conv_state(hidden_states, layer_idx, conv_kernel_size=width)
        signal = F.conv1d(source, conv1d.weight, conv1d.bias, groups=conv1d.groups)
    else:
        if cache is not None:
            cache.update_conv_state(hidden_states, layer_idx, conv_kernel_size=width)
        signal = conv1d(hidden_states)[..., :length]
    signal = ACT2FN[activation](signal) if activation is not None else signal
    return signal[..., -length:]


def _mamba_steps(signal, delta, spectrum, b):
    transitions = (delta[..., None] * spectrum[:, None, :]).exp()
    injection = delta[..., None] * b.float()[:, None, :, :] * signal.float()[..., None]
    return transitions, injection


def _compose_mamba_steps(left, right):
    left_transition, left_injection = left
    right_transition, right_injection = right
    return right_transition * left_transition, right_transition * left_injection + right_injection


def _parallel_mamba_scan(signal, delta, spectrum, b, c, state):
    # Window the prefix scan to bound the temporary state history for long prompts.
    output = []
    block_size = 256
    for start in range(0, signal.size(-1), block_size):
        span = slice(start, start + block_size)
        transition, injection = _mamba_steps(signal[:, :, span], delta[:, :, span], spectrum, b[:, span])
        if state is not None:
            first = injection[:, :, 0] + transition[:, :, 0] * state
            injection = torch.cat((first.unsqueeze(2), injection[:, :, 1:]), dim=2)
        states = associative_scan(_compose_mamba_steps, (transition, injection), dim=2, combine_mode="generic")[1]
        output.append((states * c[:, None, span, :].float()).sum(-1))
        # The carried state must not retain the entire prefix workspace.
        state = states[:, :, -1].clone()
        del states, transition, injection
    return torch.cat(output, dim=2), state


def mamba_scan_forward(module, signal, dt, b, c, gate, cache=None):
    delta = F.softplus(dt.float() + module.dt_proj.bias.float()[None, :, None])
    spectrum = -module.A_log.float().exp()
    state = cache.get_recurrent_state(module.layer_idx) if cache is not None else None
    if (
        module.use_associative_scan
        and not torch.is_grad_enabled()
        and signal.device.type == "cuda"
        and torch.version.hip is None
        and signal.size(-1) >= 64
    ):
        scanned, state = _parallel_mamba_scan(signal, delta, spectrum, b, c, state)
    else:
        transitions, injection = _mamba_steps(signal, delta, spectrum, b)
        if state is None:
            state = torch.zeros_like(injection[:, :, 0])
        outputs = []
        for i in range(signal.size(-1)):
            state = transitions[:, :, i] * state + injection[:, :, i]
            outputs.append((state @ c[:, i, :, None].to(state.dtype)).squeeze(-1))
        scanned = torch.stack(outputs, dim=-1)
    if cache is not None:
        cache.update_recurrent_state(state, module.layer_idx)
    scanned = scanned + module.D.float()[None, :, None] * signal
    return scanned * F.silu(gate)


class FalconMambaMixer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.ssm_state_size = config.state_size
        self.intermediate_size = w = config.intermediate_size
        self.time_step_rank = r = config.time_step_rank
        self.activation = config.hidden_act
        self.use_mambapy = config.use_mambapy
        self.use_associative_scan = config.use_associative_scan
        self.A_log = nn.Parameter(torch.arange(1, config.state_size + 1, dtype=torch.float32).log().repeat(w, 1))
        self.D = nn.Parameter(torch.ones(w))
        self.conv1d = nn.Conv1d(
            w, w, config.conv_kernel, groups=w, padding=config.conv_kernel - 1, bias=config.use_conv_bias
        )
        self.act = ACT2FN[self.activation]
        self.in_proj = nn.Linear(config.hidden_size, w * 2, bias=config.use_bias)
        self.x_proj = nn.Linear(w, r + config.state_size * 2, bias=False)
        self.dt_proj = nn.Linear(r, w)
        self.out_proj = nn.Linear(w, config.hidden_size, bias=config.use_bias)
        self.dt_layernorm = FalconMambaWeightlessRMSNorm(w, config.mixer_rms_eps)
        self.b_layernorm = FalconMambaWeightlessRMSNorm(config.state_size, config.mixer_rms_eps)
        self.c_layernorm = FalconMambaWeightlessRMSNorm(config.state_size, config.mixer_rms_eps)

    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        x = apply_mask_to_padding_states(hidden_states, attention_mask)
        signal, gate = self.in_proj(x).transpose(1, 2).chunk(2, 1)
        signal = causal_conv1d_forward(self.conv1d, signal, cache, self.layer_idx, self.activation)
        x = apply_mask_to_padding_states(signal.transpose(1, 2), attention_mask)
        dt, b, c = self.x_proj(x).split((self.time_step_rank, self.ssm_state_size, self.ssm_state_size), -1)
        dt = F.linear(self.dt_layernorm(dt), self.dt_proj.weight).transpose(1, 2)
        y = mamba_scan_forward(self, x.transpose(1, 2), dt, self.b_layernorm(b), self.c_layernorm(c), gate, cache)
        return self.out_proj(y.transpose(1, 2).to(hidden_states.dtype))


class FalconMambaBlock(GradientCheckpointingLayer):
    def __init__(self, config, index):
        super().__init__()
        self.residual_in_fp32 = config.residual_in_fp32
        self.norm = FalconMambaRMSNorm(config.hidden_size, config.layer_norm_epsilon)
        self.mixer = FalconMambaMixer(config, index)

    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        x = self.norm(hidden_states.to(self.norm.weight.dtype))
        residual = hidden_states.float() if self.residual_in_fp32 else hidden_states
        return residual + self.mixer(x, cache=cache, attention_mask=attention_mask)


class FalconMambaPreTrainedModel(NativePreTrainedModel):
    config_class = FalconMambaConfig
    base_model_prefix = "backbone"
    supports_gradient_checkpointing = True
    _no_split_modules = ["FalconMambaBlock"]
    _keep_in_fp32_modules_strict = ["A_log"]
    _can_record_outputs = {
        "hidden_states": [
            OutputRecorder(FalconMambaBlock, capture_initial_hidden_state=False),
            OutputRecorder(FalconMambaRMSNorm, layer_name="final_layernorm", capture_initial_hidden_state=False),
        ]
    }

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, FalconMambaMixer):
            nn.init.ones_(module.D)
            with torch.no_grad():
                init.copy_(module.A_log,torch.arange(1, module.ssm_state_size + 1, device=module.A_log.device).float().log())
                dt = (
                    torch.empty_like(module.dt_proj.bias)
                    .uniform_(math.log(self.config.time_step_min), math.log(self.config.time_step_max))
                    .exp_()
                    .clamp_min_(self.config.time_step_floor)
                )
                init.copy_(module.dt_proj.bias,dt + (-dt).expm1().neg().log())
                scale = self.config.time_step_scale * self.config.time_step_rank**-0.5
                if self.config.time_step_init_scheme == "constant":
                    nn.init.constant_(module.dt_proj.weight, scale)
                else:
                    nn.init.uniform_(module.dt_proj.weight, -scale, scale)
        if isinstance(module, FalconMambaWeightlessRMSNorm):
            nn.init.ones_(module.weight)


class FalconMambaModel(FalconMambaPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.embeddings = nn.Embedding(config.vocab, config.hidden_size)
        self.layers = nn.ModuleList(FalconMambaBlock(config, i) for i in range(config.layers_hidden))
        self.final_layernorm = FalconMambaRMSNorm(config.hidden_size, config.layer_norm_epsilon)
        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings

    def set_input_embeddings(self, value):
        self.embeddings = value

    @deprecate_kwarg("past_key_values", version="5.30", new_name="cache")
    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, inputs_embeds=None, cache=None, use_cache=None, attention_mask=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Provide exactly one of input_ids and inputs_embeds.")
        hidden = self.embeddings(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        for layer in self.layers:
            hidden = layer(hidden, cache=cache, attention_mask=attention_mask)
        return FalconMambaOutput(last_hidden_state=self.final_layernorm(hidden.to(self.final_layernorm.weight.dtype)), cache=cache)


class FalconMambaForCausalLM(FalconMambaPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "backbone.embeddings.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.backbone = FalconMambaModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.backbone.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.backbone.set_input_embeddings(value)

    def prepare_inputs_for_generation(
        self, input_ids, *, cache=None, attention_mask=None, use_cache=None, is_first_iteration=False, **kwargs
    ):
        inputs = super().prepare_inputs_for_generation(
            input_ids,
            cache=cache,
            attention_mask=attention_mask,
            use_cache=use_cache,
            is_first_iteration=is_first_iteration,
            **kwargs,
        )
        if use_cache and not is_first_iteration:
            inputs["attention_mask"] = None
        return inputs

    @deprecate_kwarg("past_key_values", version="5.30", new_name="cache")
    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        inputs_embeds=None,
        cache=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        **kwargs,
    ):
        result = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(result.last_hidden_state, logits_to_keep)).float()
        loss = (
            None
            if labels is None
            else self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab, **kwargs)
        )
        return FalconMambaCausalLMOutput(
            loss=loss, logits=logits, cache=result.cache, hidden_states=result.hidden_states
        )


__all__ = ["FalconMambaForCausalLM", "FalconMambaModel", "FalconMambaPreTrainedModel"]
