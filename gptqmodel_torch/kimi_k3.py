# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3 text generation with latent experts and block attention residuals."""

import torch
from torch import nn

from .dimensions import StandaloneConfigBoundary
from .deepseek import _RoutedMLP
from .hybrid_config import kimi_linear_config
from .kda import KimiDeltaAttention, _KDADecoder, _KDALayer
from .kimi_k3_checkpoint import native_k3_quantization, normalize_k3_index
from .kimi_k3_media import K3MediaPrefill, K3Projector, MoonViTV2, continue_k3_media_mask, expand_k3_media, validate_moonvit_v2
from .kimi_linear import _KimiLatentAttention
from .llama import _MLP, _RMSNorm, packed_linear
from .llama_layers import gate_up_product
from .mixtral import apply_experts
from .model_config import _positive_float, _positive_int
from .mx import E8M0Linear
from .nn import rms_norm, rms_norm_with_float32_gain


class _K3Norm(_RMSNorm):
    def forward(self, x):
        return rms_norm_with_float32_gain(x, self.weight, self.eps)


class _K3MLP(_MLP):
    def __init__(self, config, group, *, linear=None):
        super().__init__(config, group, linear=linear)
        self.beta = config["activation_situ_beta"]
        self.up_beta = config["activation_situ_linear_beta"]

    def activation(self, gate):
        gate = gate.float()
        return self.beta * (gate / self.beta).tanh() * gate.sigmoid()

    def _gate_up_product(self, x, activation, *, post_activation_limit=None):
        gate = activation(self.gate_proj(x))
        up = self.up_proj(x).float()
        if self.up_beta is not None:
            up = self.up_beta * (up / self.up_beta).tanh()
        return gate_up_product(gate, up, post_activation_limit=post_activation_limit).to(x.dtype)


class _K3Expert(_K3MLP):
    def __init__(self, config, group):
        linear = E8M0Linear if config["native_mxfp4"] else None
        super().__init__(dict(config, hidden_size=config["routed_expert_hidden_size"]), group, linear=linear)


class _K3RoutedMLP(_RoutedMLP):
    expert_class = _K3Expert
    shared_expert_class = _K3MLP
    stable_routing = True

    def __init__(self, config, group):
        super().__init__(config, group)
        width, latent = config["hidden_size"], config["routed_expert_hidden_size"]
        self.routed_expert_down_proj = packed_linear(config, width, latent, group, False)
        self.routed_expert_up_proj = packed_linear(config, latent, width, group, False)
        self.routed_expert_norm = _K3Norm(latent, config["rms_norm_eps"]) if config["latent_moe_use_norm"] else nn.Identity()

    def forward(self, hidden):
        weights, experts = self.route(self.router_logits(hidden.flatten(0, 1)))
        x = self.routed_expert_down_proj(hidden).flatten(0, 1)
        routed = apply_experts(x, self.experts, experts, weights, reduction="by_slot", accumulation_dtype=weights.dtype)
        routed = self.routed_expert_up_proj(self.routed_expert_norm(routed.to(x.dtype)))
        routed = routed.reshape_as(hidden)
        return routed if self.shared_experts is None else routed + self.shared_experts(hidden)


class _K3MLA(_KimiLatentAttention):
    norm_class = _K3Norm

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.g_proj = packed_linear(config, config["hidden_size"], heads * self.value_width, group, False)

    def project_context(self, x, context):
        return self.o_proj(context.flatten(2) * self.g_proj(x).sigmoid())


class _K3DeltaAttention(KimiDeltaAttention):
    def __init__(self, config, index, group):
        super().__init__(config, index, group)
        self.A_log = nn.Parameter(self.A_log.detach().reshape(self.heads))


class _K3Layer(_KDALayer):
    attention_class = _K3MLA
    delta_class = _K3DeltaAttention
    dense_mlp_class = _K3MLP
    routed_mlp_class = _K3RoutedMLP
    norm_class = _K3Norm

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.index = index
        for path in ("self_attention", "mlp"):
            _add_residual_attention(self, path + "_res", config)


def _add_residual_attention(module, prefix, config):
    width = config["hidden_size"]
    module.add_module(prefix + "_norm", _K3Norm(width, config["rms_norm_eps"]))
    module.add_module(prefix + "_proj", nn.Linear(width, 1, bias=False))


def _attend_residuals(prefix, blocks, norm, projection):
    states = torch.stack((*blocks, prefix), dim=-2).float()
    direction = norm.weight.float() * projection.weight[0].float()
    weights = (rms_norm(states, norm.eps) * direction).sum(-1).softmax(-1)
    return (weights[..., None, :] @ states).squeeze(-2).to(prefix.dtype)


class _K3Text(_KDADecoder):
    family = "kimi_linear"
    layer_class = _K3Layer
    norm_class = _K3Norm

    def __init__(self, config, native):
        settings = dict(config)
        self.block_size = _positive_int(settings.pop("attn_res_block_size"), "attn_res_block_size")
        linear = config["linear_attn_config"]
        self.dense_projections = native
        settings.update(
            hidden_act="silu",  # Use the base shape validation with K3's explicit SiTU modules.
            native_mxfp4=native, kimi_release_layout=True,
            kda_use_full_proj=linear.get("use_full_rank_gate", False), kda_use_full_forget_proj=False,
            kda_gate_lower_bound=linear.get("gate_lower_bound"), kda_safe_gate=True,
            norm_topk_prob=config.get("moe_renormalize", True) and config["experts_per_token"] > 1,
        )
        super().__init__(kimi_linear_config(settings))
        _add_residual_attention(self.model, "output_attn_res", settings)
        self.eval()

    def layer_context(self, x, rotations):
        return []

    def run_layer(self, layer, x, blocks, mask, recurrent_mask, cache):
        attention = _attend_residuals(x, blocks, layer.self_attention_res_norm, layer.self_attention_res_proj) if blocks else x
        if layer.index % self.block_size == 0:
            blocks.append(x)
            x = None
        attention = layer.self_attn(layer.input_layernorm(attention), None, recurrent_mask if layer.linear else mask, cache)
        prefix = attention if x is None else x + attention
        mlp = _attend_residuals(prefix, blocks, layer.mlp_res_norm, layer.mlp_res_proj)
        return prefix + layer.mlp(layer.post_attention_layernorm(mlp))

    def finish_layers(self, x, blocks):
        return _attend_residuals(x, blocks, self.model.output_attn_res_norm, self.model.output_attn_res_proj)


class StandaloneKimiK3(nn.Module, metaclass=StandaloneConfigBoundary):
    family = "kimi_k3"
    tied_embedding_key = "language_model.model.embed_tokens.weight"
    tied_head_key = "language_model.lm_head.weight"
    auxiliary_tensor_prefixes = ("vision_tower.", "mm_projector.")

    def __init__(self, config, *, media=False):
        super().__init__()
        if config.get("architectures") != ["KimiK3ForConditionalGeneration"]:
            raise ValueError("Standalone Kimi K3 requires a KimiK3ForConditionalGeneration checkpoint")
        text = dict(config["text_config"])
        if text.get("model_type") != "kimi_linear" or text.get("hidden_act") != "situ" or not text.get("mla_use_output_gate"):
            raise ValueError("Kimi K3 requires SiTU and gated NoPE MLA")
        self.has_native_packed_weights = native_k3_quantization(config)
        if not self.has_native_packed_weights:
            text["quantization_config"] = config.get("quantization_config")
        self.config = config
        self.tied_weights = text["tie_word_embeddings"] = config.get("tie_word_embeddings", False)
        text["activation_situ_beta"] = _positive_float(text.get("activation_situ_beta") or 1.0, "activation_situ_beta")
        text.setdefault("activation_situ_linear_beta", None)
        if text["activation_situ_linear_beta"] is not None:
            _positive_float(text["activation_situ_linear_beta"], "activation_situ_linear_beta")
        self.language_model = _K3Text(text, self.has_native_packed_weights)
        self.keep_in_fp32 = {"language_model." + name if "." in name else name for name in self.language_model.keep_in_fp32}
        self.media = media
        if media:
            vision = config["vision_config"]
            validate_moonvit_v2(vision, text["hidden_size"])
            self.image_token_id = config["media_placeholder_token_id"]
            self.pad_token_id = config.get("pad_token_id", text.get("pad_token_id"))
            if type(self.image_token_id) is not int or not 0 <= self.image_token_id < text["vocab"]:
                raise ValueError("MoonViT-V2 requires a valid media placeholder token ID")
            if type(self.pad_token_id) is not int or not 0 <= self.pad_token_id < text["vocab"]:
                raise ValueError("MoonViT-V2 requires a valid padding token ID")
            self.vision_tower = MoonViTV2(vision)
            self.mm_projector = K3Projector(vision, text["hidden_size"])
            self.auxiliary_tensor_prefixes = ()
        self.eval()

    @classmethod
    def from_packed_index(cls, config, index):
        media = "mm_projector.post_norm.weight" in index.refs
        return cls(config, media=media)

    from_dense_index = from_packed_index

    @property
    def calibration_decoder(self):
        return self.language_model

    @property
    def device(self):
        return self.language_model.device

    @property
    def dtype(self):
        return self.language_model.dtype

    @property
    def processor_options(self):
        return frozenset({"pixel_values", "grid_thws"}) if self.media else frozenset()

    def normalize_checkpoint_index(self, index):
        config = self.language_model.config
        return normalize_k3_index(index, self.has_native_packed_weights, config["linear_attn_config"]["attention_heads"],
                                  config["routed_expert_hidden_size"], config["moe_intermediate_size"])

    def prepare_media_inputs(self, input_ids, attention_mask, *, pixel_values=None, grid_thws=None):
        if pixel_values is None and grid_thws is None:
            return None, attention_mask
        if not self.media or pixel_values is None or grid_thws is None:
            raise ValueError("Kimi K3 media require a MoonViT-V2 checkpoint and prepared pixels with grid_thws")
        if input_ids is None or input_ids.ndim != 2 or not input_ids.numel():
            raise ValueError("Kimi K3 prepared media require batched nonempty prompt token IDs")
        features, sizes = self.vision_tower(pixel_values, grid_thws)
        embeddings = self.language_model.embed(input_ids)
        return expand_k3_media(
            input_ids, embeddings, attention_mask, self.mm_projector(features), sizes, self.image_token_id, self.pad_token_id,
        )

    def forward(self, input_ids=None, position_ids=None, attention_mask=None, cache=None, use_cache=False, *,
                inputs_embeds=None, pixel_values=None, grid_thws=None):
        prompt_mask = None
        cached_media = getattr(cache, "media_attention_mask", None)
        if cached_media is not None:
            query = input_ids if inputs_embeds is None else inputs_embeds
            attention_mask, prompt_mask = continue_k3_media_mask(cache, attention_mask, query.size(1))
        elif pixel_values is not None or grid_thws is not None:
            if inputs_embeds is not None:
                raise ValueError("Kimi K3 prepared media require the original prompt token IDs")
            prompt_mask = torch.ones_like(input_ids) if attention_mask is None else attention_mask
            inputs_embeds, attention_mask = self.prepare_media_inputs(
                input_ids, prompt_mask, pixel_values=pixel_values, grid_thws=grid_thws,
            )
            input_ids = None
        result = self.language_model(input_ids, position_ids, attention_mask, cache, use_cache, inputs_embeds=inputs_embeds)
        if prompt_mask is not None and result.cache is not None:
            result.cache.media_prompt_mask = prompt_mask.clone()
            result.cache.media_attention_mask = attention_mask.clone()
        return result

    def continuous_dispatch(self, **kwargs):
        dispatcher = self.language_model.continuous_dispatch(**kwargs)
        if self.media:
            dispatcher.conditional = K3MediaPrefill(self)
        return dispatcher

    def continuous_batcher(self, **kwargs):
        from .dispatch import ContinuousBatcher

        return ContinuousBatcher(self.continuous_dispatch(**kwargs))
