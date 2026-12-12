# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Nemotron-H decoder alternating independent attention, state-space and feed-forward blocks."""

import math

import torch
from torch import nn
from transformers import initialization as init
from transformers.integrations.moe import use_experts_implementation
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import MoeModelOutputWithPast
from transformers.utils.output_capturing import OutputRecorder

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.ssd_config import Zamba2MixerConfig

from ..deepseek_v3 import modeling_deepseek_v3 as deepseek
from ..granitemoehybrid.modeling_granitemoehybrid import GraniteMoeHybridModel
from ..jamba.modeling_jamba import JambaAttention
from ..zamba2.modeling_zamba2 import Zamba2MambaMixer, Zamba2RMSNormGated
from .configuration_nemotron_h import NemotronHConfig


class NemotronHRMSNorm(deepseek.DeepseekV3RMSNorm):
    pass


class NemotronHRMSNormGated(Zamba2RMSNormGated):
    pass


class NemotronHMamba2Mixer(Zamba2MambaMixer):
    def __init__(self, config, layer_idx):
        width = config.mamba_num_heads * config.mamba_head_dim
        mixer = Zamba2MixerConfig(
            heads=config.mamba_num_heads, groups=config.n_groups, state_size=config.ssm_state_size,
            conv_kernel=config.conv_kernel, chunk_size=config.chunk_size,
            conv_bias=config.use_conv_bias, projection_bias=config.mamba_proj_bias,
        )
        self._init_mixer(layer_idx, mixer, hidden_size=config.hidden_size, inner=width,
                         head_dim=config.mamba_head_dim, time_step_min=config.time_step_limit[0], activation=config.mamba_hidden_act)
        self.config = config
        self.norm = NemotronHRMSNormGated(width, width // config.n_groups, config.layer_norm_epsilon)
        self.time_step_limit = tuple(config.time_step_limit)

    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        if cache is None:
            cache = kwargs.pop("cache_params", None)
        return super().forward(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)


class NemotronHAttention(JambaAttention):
    def __init__(self, config, layer_idx):
        nn.Module.__init__(self)
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim or config.hidden_size // config.attention_heads
        self.scaling = self.head_dim**-0.5
        self.num_key_value_groups = config.attention_heads // config.key_value_heads
        self.is_causal = True
        q = config.attention_heads * self.head_dim
        kv = config.key_value_heads * self.head_dim
        self.q = nn.Linear(config.hidden_size, q, bias=config.use_bias)
        self.k = nn.Linear(config.hidden_size, kv, bias=config.use_bias)
        self.v = nn.Linear(config.hidden_size, kv, bias=config.use_bias)
        self.out = nn.Linear(q, config.hidden_size, bias=config.use_bias)


class NemotronHMLP(nn.Module):
    def __init__(self, config, intermediate_size=None, is_expert=False):
        super().__init__()
        width = (config.moe_latent_size or config.hidden_size) if is_expert else config.hidden_size
        inner = config.intermediate_size if intermediate_size is None else intermediate_size
        self.up = nn.Linear(width, inner, bias=config.mlp_bias)
        self.down = nn.Linear(inner, width, bias=config.mlp_bias)
        self.act_fn = ACT2FN[config.mlp_hidden_act]

    def forward(self, x):
        return self.down(self.act_fn(self.up(x)))


@use_experts_implementation(has_gate=False)
class NemotronHExperts(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_experts = config.n_routed_experts
        self.hidden_dim = config.moe_latent_size or config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.up = nn.Parameter(torch.empty(self.num_experts, self.intermediate_dim, self.hidden_dim))
        self.down = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))
        self.act_fn = ACT2FN[config.mlp_hidden_act]

    @property
    def up_proj(self):
        """Transformers experts-interface ABI: its grouped path reads ``up_proj``."""
        return self.up

    @property
    def down_proj(self):
        """Transformers experts-interface ABI: its grouped path reads ``down_proj``."""
        return self.down

    def forward(self, hidden_states, top_k_index, top_k_weights):
        y = torch.zeros_like(hidden_states)
        for i in range(self.num_experts):
            slot, row = torch.where(top_k_index.T == i)
            up = nn.functional.linear(hidden_states[row], self.up[i])
            down = nn.functional.linear(self.act_fn(up), self.down[i])
            y.index_add_(0, row, (down * top_k_weights[row, slot, None]).to(y.dtype))
        return y


class NemotronHTopkRouter(deepseek.DeepseekV3TopkRouter):
    pass


class NemotronHMoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.experts = NemotronHExperts(config)
        self.router = NemotronHTopkRouter(config)
        self.shared_experts = NemotronHMLP(config, config.moe_shared_expert_intermediate_size)
        self.fc1_latent_proj = self.fc2_latent_proj = nn.Identity()
        if config.moe_latent_size is not None:
            self.fc1_latent_proj = nn.Linear(config.hidden_size, config.moe_latent_size, bias=config.mlp_bias)
            self.fc2_latent_proj = nn.Linear(config.moe_latent_size, config.hidden_size, bias=config.mlp_bias)

    def forward(self, hidden_states):
        _, weights, ids = self.router(hidden_states)
        x = self.fc1_latent_proj(hidden_states.flatten(0, 1))
        routed = self.fc2_latent_proj(self.experts(x, ids, weights)).reshape_as(hidden_states)
        return self.shared_experts(hidden_states) + routed


class NemotronHBlock(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.block_type = config.layers_block_type[layer_idx]
        self.residual_in_fp32 = config.residual_in_fp32
        self.norm = NemotronHRMSNorm(config.hidden_size, config.layer_norm_epsilon)
        if self.block_type == "linear_attention":
            self.mixer = NemotronHMamba2Mixer(config, layer_idx)
        elif self.block_type == "full_attention":
            self.mixer = NemotronHAttention(config, layer_idx)
        else:
            self.mixer = NemotronHMoE(config) if self.block_type == "moe" else NemotronHMLP(config)

    def forward(self, hidden_states, attention_mask=None, cache=None, **kwargs):
        x = self.norm(hidden_states.to(self.norm.weight.dtype))
        residual = hidden_states.float() if self.residual_in_fp32 else hidden_states
        if self.block_type == "full_attention":
            update, _ = self.mixer(x, attention_mask=attention_mask, cache=cache, **kwargs)
        elif self.block_type == "linear_attention":
            update = self.mixer(x, attention_mask=attention_mask, cache=cache)
        else:
            update = self.mixer(x)
        return residual + update


class NemotronHPreTrainedModel(deepseek.DeepseekV3PreTrainedModel):
    _keep_in_fp32_modules_strict = ["e_score_correction_bias", "router.weight"]
    _keys_to_ignore_on_load_unexpected = [r"^mtp\."]

    config_class = NemotronHConfig
    _no_split_modules = ["NemotronHBlock"]
    _can_record_outputs = {
        "hidden_states": NemotronHBlock,
        "attentions": NemotronHAttention,
        "router_logits": OutputRecorder(NemotronHTopkRouter, index=0),
    }

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, NemotronHMamba2Mixer):
            # Only re-initialise params that were NOT loaded from a checkpoint.
            # `_is_hf_initialized` is set by `from_pretrained` on each loaded
            # parameter; without this guard a post-load safety pass of
            # `_init_weights` would overwrite checkpoint values of
            # A_log / D / dt_bias with fresh random draws.
            if not getattr(module.A_log, "_is_hf_initialized", False):
                A = torch.arange(1, self.config.mamba_num_heads + 1)
                init.copy_(module.A_log, torch.log(A))
            if not getattr(module.D, "_is_hf_initialized", False):
                init.ones_(module.D)
            if not getattr(module.dt_bias, "_is_hf_initialized", False):
                dt = torch.exp(
                    torch.rand(self.config.mamba_num_heads)
                    * (math.log(self.config.time_step_max) - math.log(self.config.time_step_min))
                    + math.log(self.config.time_step_min)
                ).clamp(min=self.config.time_step_floor)

                # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
                inv_dt = dt + torch.log(-torch.expm1(-dt))
                with torch.no_grad():
                    init.copy_(module.dt_bias, inv_dt)
        elif isinstance(module, NemotronHExperts):
            init.normal_(module.up, mean=0.0, std=self.config.initializer_range)
            init.normal_(module.down, mean=0.0, std=self.config.initializer_range)

        if isinstance(module, nn.Linear):
            if module.bias is not None:
                if not getattr(module.bias, "_is_hf_initialized", False):
                    init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            init.normal_(module.weight, std=self.config.initializer_range)

        if self.config.rescale_prenorm_residual:
            # Reinitialize selected weights subject to the OpenAI GPT-2 Paper Scheme:
            #   > A modified initialization which accounts for the accumulation on the residual path with model depth.
            # Scale the weights of residual layers at initialization by a factor of 1/√N where N is the number of
            # residual layers.
            for name, parameter in module.named_parameters():
                if name == "out_proj.weight":
                    if getattr(parameter, "_is_hf_initialized", False):
                        continue
                    init.kaiming_uniform_(parameter, a=math.sqrt(5))
                    with torch.no_grad():
                        parameter_new = parameter / math.sqrt(self.config.layers_hidden)
                        init.copy_(parameter, parameter_new)


class NemotronHModel(NemotronHPreTrainedModel):
    _input_embed_layer = "embeddings"
    output_class = MoeModelOutputWithPast
    forward = GraniteMoeHybridModel.forward
    embedding_multiplier = 1.0
    rotary_emb = None

    def __init__(self, config):
        super().__init__(config)
        self.has_cache_layers = any(kind in ("full_attention", "linear_attention") for kind in config.layer_types)
        self.embeddings = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(NemotronHBlock(config, i) for i in range(config.layers_hidden))
        self.final_layernorm = NemotronHRMSNorm(config.hidden_size, config.layer_norm_epsilon)
        self.gradient_checkpointing = False
        self.post_init()

    @property
    def norm(self):
        return self.final_layernorm


class NemotronHForCausalLM(NemotronHPreTrainedModel, deepseek.DeepseekV3ForCausalLM):
    decoder_class = NemotronHModel
    _tied_weights_keys = {"lm_head.weight": "model.embeddings.weight"}
