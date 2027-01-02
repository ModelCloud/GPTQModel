# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Selective state-space decoders using the local convolution and scan primitives."""

import math

import torch
from torch import nn

from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.init_state import is_initialized
from gptqmodel_torch.ssd_config import Zamba2MixerConfig
from gptqmodel_torch.text_traits import PAGED_TEXT, TextTraits

from ..native.falcon_mamba.configuration_falcon_mamba import FalconMambaConfig
from ..native.falcon_mamba.modeling_falcon_mamba import (
    FalconMambaBlock,
    FalconMambaForCausalLM,
    FalconMambaModel,
    FalconMambaModelBase,
    FalconMambaRMSNorm,
    apply_mask_to_padding_states,
    causal_conv1d_forward,
    mamba_scan_forward,
)
from ..native.zamba2.modeling_zamba2 import Zamba2MambaMixer
from ..runtime import GenerationMixin, GradientCheckpointingLayer, OutputRecorder, capture_outputs
from ..runtime import initialization as init


class MambaConfig(FalconMambaConfig):
    model_type = "mamba"


class Mamba2Config(MambaConfig):
    model_type = "mamba2"
    vocab_size: int = 32768
    hidden_size: int = 4096
    num_hidden_layers: int = 64
    state_size: int = 128
    num_heads: int = 128
    head_dim: int = 64
    n_groups: int = 8
    chunk_size: int = 256
    pad_token_id: int | None = 1
    eos_token_id: int | list[int] | None = 2
    tie_word_embeddings: bool = False
    time_step_limit: tuple = (0.0, float("inf"))


class MambaMixer(nn.Module):
    _init_target_attrs = ("dt_proj.bias",)

    def __init__(self, config, index):
        super().__init__()
        self.layer_idx = index
        self.ssm_state_size = config.state_size
        self.intermediate_size = width = config.intermediate_size
        self.time_step_rank = rank = config.time_step_rank
        self.use_mambapy = config.use_mambapy
        self.use_associative_scan = config.use_associative_scan
        self.activation = config.hidden_act
        self.in_proj = nn.Linear(config.hidden_size, 2 * width, bias=config.use_bias)
        self.out_proj = nn.Linear(width, config.hidden_size, bias=config.use_bias)
        self.conv1d = nn.Conv1d(width, width, config.conv_kernel, groups=width,
                                padding=config.conv_kernel - 1, bias=config.use_conv_bias)
        self.x_proj = nn.Linear(width, rank + 2 * config.state_size, bias=False)
        self.dt_proj = nn.Linear(rank, width)
        self.D = nn.Parameter(torch.ones(width))
        spectrum = torch.arange(1, config.state_size + 1, dtype=torch.float32).log()
        self.A_log = nn.Parameter(spectrum.expand(width, -1).clone())

    def forward(self, hidden_states, cache=None, attention_mask=None):
        inputs = apply_mask_to_padding_states(hidden_states, attention_mask)
        signal, gate = self.in_proj(inputs).transpose(1, 2).chunk(2, dim=1)
        signal = causal_conv1d_forward(self.conv1d, signal, cache, self.layer_idx, activation=self.activation)
        signal = apply_mask_to_padding_states(signal.transpose(1, 2), attention_mask)
        dt, b, c = self.x_proj(signal).split((self.time_step_rank, self.ssm_state_size, self.ssm_state_size), dim=-1)
        dt = nn.functional.linear(dt, self.dt_proj.weight).transpose(1, 2)
        result = mamba_scan_forward(self, signal.transpose(1, 2), dt, b, c, gate, cache)
        return self.out_proj(result.transpose(1, 2).to(hidden_states.dtype))


class Mamba2Mixer(Zamba2MambaMixer):
    def __init__(self, config, index):
        mixer = Zamba2MixerConfig(
            heads=config.heads, groups=config.n_groups, state_size=config.state_size,
            conv_kernel=config.conv_kernel, chunk_size=config.chunk_size,
            conv_bias=config.use_conv_bias, projection_bias=config.use_bias,
        )
        self._init_mixer(index, mixer, hidden_size=config.hidden_size, inner=config.expand * config.hidden_size,
                         head_dim=config.head_dim, time_step_min=config.time_step_min, activation="silu")
        self.time_step_limit = tuple(config.time_step_limit)
        self.activation = config.hidden_act
        self.norm.variance_epsilon = config.layer_norm_epsilon
        if not config.use_conv_bias:
            self.conv1d.register_parameter("bias", None)


class MambaBlock(GradientCheckpointingLayer):
    forward = FalconMambaBlock.forward

    def __init__(self, config, index, mixer):
        super().__init__()
        self.residual_in_fp32 = config.residual_in_fp32
        self.norm = FalconMambaRMSNorm(config.hidden_size, config.layer_norm_epsilon)
        self.mixer = mixer(config, index)


class MambaModel(FalconMambaModelBase):
    forward = FalconMambaModel.forward
    get_input_embeddings = FalconMambaModel.get_input_embeddings
    set_input_embeddings = FalconMambaModel.set_input_embeddings
    config_class = MambaConfig
    strict_fp32_patterns = ["A_log"]
    mixer = MambaMixer
    no_split_modules = ["MambaBlock"]
    _can_record_outputs = {"hidden_states": [
        OutputRecorder(MambaBlock, capture_initial_hidden_state=False),
        OutputRecorder(FalconMambaRMSNorm, layer_name="final_layernorm", capture_initial_hidden_state=False),
    ]}

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = nn.Embedding(config.vocab, config.hidden_size)
        self.layers = nn.ModuleList(MambaBlock(config, index, self.mixer) for index in range(config.layers_hidden))
        self.final_layernorm = FalconMambaRMSNorm(config.hidden_size, config.layer_norm_epsilon)
        self.gradient_checkpointing = False
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, (MambaMixer, Mamba2Mixer)):
            bias = module.dt_proj.bias if isinstance(module, MambaMixer) else module.dt_bias
            if not is_initialized(bias):
                dt = torch.empty_like(bias).uniform_(math.log(self.config.time_step_min), math.log(self.config.time_step_max))
                dt = dt.exp().clamp_min(self.config.time_step_floor)
                init.copy_(bias, dt + (-dt).expm1().neg().log())


class Mamba2Model(MambaModel):
    config_class = Mamba2Config
    mixer = Mamba2Mixer


class MambaForCausalLM(FalconMambaModelBase, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, logits_to_keep=True)
    text_traits = TextTraits(query_only_mask=True)
    forward = FalconMambaForCausalLM.forward
    get_input_embeddings = FalconMambaForCausalLM.get_input_embeddings
    set_input_embeddings = FalconMambaForCausalLM.set_input_embeddings
    _tied_weights_keys = FalconMambaForCausalLM._tied_weights_keys
    _can_record_outputs = MambaModel._can_record_outputs
    config_class = MambaConfig
    strict_fp32_patterns = ["A_log"]
    backbone_class = MambaModel
    no_split_modules = ["MambaBlock"]

    def __init__(self, config):
        super().__init__(config)
        self.backbone = self.backbone_class(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()

    def prepare_inputs_for_generation(self, input_ids, *, cache=None, attention_mask=None, use_cache=None,
                                      is_first_iteration=False, **kwargs):
        inputs = super().prepare_inputs_for_generation(input_ids, cache=cache, attention_mask=attention_mask,
                                                       use_cache=use_cache, is_first_iteration=is_first_iteration, **kwargs)
        if use_cache and not is_first_iteration:
            inputs["attention_mask"] = None
        return inputs


class Mamba2ForCausalLM(MambaForCausalLM):
    forward_traits = ForwardTraits(attention_mask=True, logits_to_keep=True)
    text_traits = PAGED_TEXT
    config_class = Mamba2Config
    backbone_class = Mamba2Model
