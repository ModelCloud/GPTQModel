# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Amazon Ergo decoder with normalized experts and gated FP32 residuals."""
from dataclasses import replace

import torch
from torch import nn
from transformers.cache_utils import DynamicCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import MoeCausalLMOutputWithPast, MoeModelOutputWithPast
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from transformers.utils.generic import can_return_tuple, merge_with_config_defaults
from transformers.utils.output_capturing import OutputRecorder, capture_outputs

from ..layer_rotary import LayerRotaryEmbedding
from ..native.gptj.modeling_gptj import rotate_every_two
from ..native.llama.modeling_llama import eager_attention_forward
from .checkpoint import weight_mapping
from .configuration_ergo import ErgoConfig


def projection_dtype(projection):
    # Packed projections expose floating-point scales in place of a dense weight.
    weight = getattr(projection, "weight", None)
    return weight.dtype if weight is not None else projection.scales.dtype


class ErgoRMSNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width, dtype=torch.float32))
        self.eps = eps

    def forward(self, x):
        values = x.float()
        return (values * torch.rsqrt(values.square().mean(-1, keepdim=True) + self.eps) * self.weight).to(x.dtype)


class ErgoResidualGate(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width, dtype=torch.float32))

    def forward(self, update, residual):
        mix = self.weight.sigmoid()
        return mix * update + (1 - mix.square()).sqrt() * residual


class ErgoAttention(nn.Module):
    def __init__(self, c, layer_idx):
        super().__init__()
        self.config = c
        self.layer_idx = layer_idx
        self.head_dim = c.hidden_size // c.num_attention_heads
        self.num_key_value_groups = c.num_attention_heads // c.num_key_value_heads
        self.kv_width = c.num_key_value_heads * self.head_dim
        self.qkv_proj = nn.Linear(c.hidden_size, c.hidden_size + 2 * self.kv_width, bias=False)
        self.o_proj = nn.Linear(c.hidden_size, c.hidden_size, bias=False)
        self.q_norm = ErgoRMSNorm(self.head_dim, c.rms_norm_eps)
        self.k_norm = ErgoRMSNorm(self.head_dim, c.rms_norm_eps)
        self.sliding_window = c.sliding_window if c.layer_types[layer_idx] == "sliding_attention" else None
        self.is_causal = True

    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        packed = self.qkv_proj(hidden_states.to(projection_dtype(self.qkv_proj)))
        q, k, v = packed.split([self.config.hidden_size, self.kv_width, self.kv_width], -1)
        shape = (*packed.shape[:-1], -1, self.head_dim)
        q = self.q_norm(q.reshape(shape)).transpose(1, 2).to(packed.dtype)
        k = self.k_norm(k.reshape(shape)).transpose(1, 2).to(packed.dtype)
        v = v.reshape(shape).transpose(1, 2)
        if position_embeddings is not None:
            cos, sin = (component[..., : self.head_dim // 2].repeat_interleave(2, dim=-1)[:, None]
                        for component in position_embeddings)
            q = (q * cos + rotate_every_two(q) * sin).to(packed.dtype)
            k = (k * cos + rotate_every_two(k) * sin).to(packed.dtype)
        elif self.config.global_attention_scale is not None:
            factor = self.config.global_attention_scale**0.5
            q, k = q * factor, k * factor
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        out, weights = attention(self, q, k, v, attention_mask, scaling=self.head_dim**-0.5,
                                 sliding_window=self.sliding_window, **kwargs)
        return self.o_proj(out.reshape_as(hidden_states)), weights


class ErgoMLP(nn.Module):
    def __init__(self, c, intermediate):
        super().__init__()
        self.up_proj = nn.Linear(c.hidden_size, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, c.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(self.up_proj(x.to(projection_dtype(self.up_proj))).relu().square())


class ErgoSharedExpert(ErgoMLP):
    def __init__(self, c):
        super().__init__(c, c.shared_intermediate_size)
        self.norm = ErgoRMSNorm(c.hidden_size, c.rms_norm_eps)

    def forward(self, x):
        return self.norm(super().forward(x))


class ErgoExpertNorm(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c.num_experts, c.hidden_size, dtype=torch.float32))
        self.eps = c.rms_norm_eps

    def forward(self, x, expert_id):
        v = x.float()
        return (v * torch.rsqrt(v.square().mean(-1, keepdim=True) + self.eps) * self.weight[expert_id]).to(x.dtype)


class ErgoExperts(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.packed = c.expert_format == "mxfp4"
        for name, inputs, outputs in (("up_proj", c.hidden_size, c.moe_intermediate_size),
                                      ("down_proj", c.moe_intermediate_size, c.hidden_size)):
            if self.packed:
                if inputs % 32:
                    raise ValueError("MXFP4 expert input width must be divisible by 32")
                self.register_buffer(name, torch.zeros(c.num_experts, outputs, inputs // 2, dtype=torch.uint8))
                self.register_buffer(name + "_scale", torch.zeros(c.num_experts, outputs, inputs // 32, dtype=torch.uint8))
            else:
                self.register_parameter(name, nn.Parameter(torch.empty(c.num_experts, inputs, outputs)))
        self.post_expert_norm = ErgoExpertNorm(c)

    def _matrix(self, name, expert, dtype):
        weight = getattr(self, name)[expert]
        if not self.packed:
            return weight
        # OCP MXFP4 uses pairs of E2M1 values (low nibble first) and one
        # exponent-only scale for each group of 32 input channels.
        codes = torch.stack((weight & 15, weight >> 4), dim=-1).reshape(weight.size(0), -1, 32)
        magnitudes = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=weight.device)
        values = magnitudes[(codes & 7).long()]
        values = torch.where(codes < 8, values, -values)
        scales = getattr(self, name + "_scale")[expert].int()
        restored = torch.ldexp(values, scales.unsqueeze(-1) - 127)
        return restored.masked_fill(scales.unsqueeze(-1) == 255, float("nan")).flatten(1).T.to(dtype)

    def forward(self, x, selected, weights):
        result = torch.zeros_like(x, dtype=torch.float32)
        for i in selected.unique().tolist():
            rows, slots = torch.where(selected == i)
            up = self._matrix("up_proj", i, x.dtype)
            inner = (x[rows].to(up.dtype) @ up).relu().square()
            down = self._matrix("down_proj", i, inner.dtype)
            feature = self.post_expert_norm(inner @ down, i)
            result.index_add_(0, rows, feature * weights[rows, slots, None])
        return result.to(x.dtype)


class ErgoFP32Linear(nn.Linear):
    def forward(self, x):
        weight = self.weight.to(x.dtype)
        x2d = x.reshape(-1, x.shape[-1])
        if x.is_cuda and x.dtype in (torch.float16, torch.bfloat16):
            product = torch.mm(x2d, weight.T, out_dtype=torch.float32)
        else:
            product = torch.mm(x2d.float(), weight.T.float())
        return product.reshape(*x.shape[:-1], self.out_features)


class ErgoTopkRouter(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.linear = ErgoFP32Linear(c.hidden_size, c.num_experts, bias=False, dtype=torch.float32)
        self.register_buffer("e_score_correction_bias", torch.zeros(c.num_experts, dtype=torch.float32))
        self.k = c.num_experts_per_tok
        self.scale = c.moe_routed_scaling_factor

    def forward(self, x):
        logits = self.linear(x.reshape(-1, x.shape[-1]))
        scores = logits.sigmoid()
        selected = (scores + self.e_score_correction_bias).topk(self.k, dim=-1).indices
        chosen = scores.gather(-1, selected)
        weights = self.scale * chosen / chosen.sum(-1, keepdim=True)
        return logits, weights, selected


class ErgoMoE(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate = ErgoTopkRouter(c)
        self.experts = ErgoExperts(c)
        self.shared_experts = ErgoSharedExpert(c)

    def forward(self, x):
        x = x.to(projection_dtype(self.shared_experts.up_proj))
        _, weights, selected = self.gate(x)
        routed = self.experts(x.reshape(-1, x.shape[-1]), selected, weights)
        return routed.reshape_as(x) + self.shared_experts(x)


class ErgoDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, i):
        super().__init__()
        self.self_attn = ErgoAttention(config, i)
        self.mlp = (ErgoMLP(config, config.first_dense_intermediate_size)
                    if config.mlp_layer_types[i] == "dense" else ErgoMoE(config))
        width, eps = config.hidden_size, config.rms_norm_eps
        self.input_layernorm = ErgoRMSNorm(width, eps)
        self.post_attention_layernorm = ErgoRMSNorm(width, eps)
        self.pre_feedforward_layernorm = ErgoRMSNorm(width, eps)
        self.post_feedforward_layernorm = ErgoRMSNorm(width, eps)
        self.attention_residual_gate = ErgoResidualGate(width)
        self.feedforward_residual_gate = ErgoResidualGate(width)

    def forward(self, x, **kwargs):
        attended, _ = self.self_attn(self.input_layernorm(x), **kwargs)
        state = self.attention_residual_gate(self.post_attention_layernorm(attended.float()), x)
        feature = self.mlp(self.pre_feedforward_layernorm(state))
        return self.feedforward_residual_gate(self.post_feedforward_layernorm(feature.float()), state)


class ErgoPreTrainedModel(PreTrainedModel):
    config_class = ErgoConfig
    base_model_prefix = "model"
    _supports_sdpa = True
    _supports_attention_backend = True
    _no_split_modules = ["ErgoDecoderLayer"]
    _keep_in_fp32_modules_strict = [
        "post_expert_norm", "pre_feedforward_layernorm", "norm", "embed_tokens", "input_layernorm",
        "mlp.gate.linear.weight", "post_feedforward_layernorm", "q_norm", "attention_residual_gate",
        "k_norm", "e_score_correction_bias", "feedforward_residual_gate", "post_attention_layernorm",
    ]
    _can_record_outputs = {"hidden_states": ErgoDecoderLayer, "attentions": OutputRecorder(ErgoAttention, index=1),
                           "router_logits": OutputRecorder(ErgoTopkRouter, index=0)}

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, LayerRotaryEmbedding):
            module.reset_frequencies()
        if isinstance(module, ErgoExperts) and not module.packed:
            nn.init.normal_(module.up_proj, std=self.config.initializer_range)
            nn.init.normal_(module.down_proj, std=self.config.initializer_range)


class ErgoModel(ErgoPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id, dtype=torch.float32)
        self.layers = nn.ModuleList(ErgoDecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = LayerRotaryEmbedding(config)
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None,
                inputs_embeds=None, use_cache=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds")
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            past = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(x.shape[1], device=x.device) + past).unsqueeze(0)
        kinds = set(self.config.layer_types)
        rotations = {k: self.rotary_emb(x, position_ids, k) if self.config.rope_parameters.get(k) else None for k in kinds}
        masks = attention_mask
        if not isinstance(masks, dict):
            makers = {"full_attention": create_causal_mask, "sliding_attention": create_sliding_window_causal_mask}
            masks = {kind: makers[kind](config=self.config, inputs_embeds=x, attention_mask=attention_mask,
                                        cache=cache, position_ids=position_ids) for kind in kinds}
        for kind, layer in zip(self.config.layer_types, self.layers, strict=True):
            x = layer(x, attention_mask=masks[kind], position_embeddings=rotations[kind], cache=cache, **kwargs)
        return MoeModelOutputWithPast(last_hidden_state=self.norm(x), cache=cache)


class ErgoOutputProjection(ErgoFP32Linear):
    def forward(self, x):
        return super().forward(x.to(self.weight.dtype))


class ErgoForCausalLM(ErgoPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def save_pretrained(self, *args, save_original_format=False, **kwargs):
        return super().save_pretrained(*args, save_original_format=save_original_format, **kwargs)

    @staticmethod
    def _load_pretrained_model(model, state_dict, checkpoint_files, load_config, expected_keys=None):
        conversions = [*weight_mapping(model.config), *(load_config.weight_mapping or ())]
        return PreTrainedModel._load_pretrained_model(
            model, state_dict, checkpoint_files, replace(load_config, weight_mapping=conversions), expected_keys,
        )

    def __init__(self, config):
        super().__init__(config)
        self.model = ErgoModel(config)
        self.lm_head = ErgoOutputProjection(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                labels=None, use_cache=None, logits_to_keep=0, **kwargs):
        features = self.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                              cache=cache, inputs_embeds=inputs_embeds, use_cache=use_cache, **kwargs)
        select = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(features.last_hidden_state[:, select])
        loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs) if labels is not None else None
        return MoeCausalLMOutputWithPast(loss=loss, logits=logits, cache=features.cache,
                                         hidden_states=features.hidden_states, attentions=features.attentions,
                                         router_logits=features.router_logits)
