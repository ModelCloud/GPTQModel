# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Dots3 Note language decoder, audio encoder and vision encoder."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache
from transformers.generation import GenerationMixin
from transformers.integrations.moe import use_experts_implementation
from transformers.masking_utils import (
    create_causal_mask,
    create_compression_mask,
    create_sliding_window_causal_mask,
)
from transformers.modeling_outputs import (
    BaseModelOutputWithPooling,
    MoeModelOutputWithPast,
    MultimodalMoeBaseModelOutputWithPast,
    MultimodalMoeCausalLMOutputWithPast,
)
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, slice_logits_to_keep
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import can_return_tuple, merge_with_config_defaults
from transformers.utils.output_capturing import OutputRecorder, capture_outputs

from gptqmodel_torch.activations import ACT2FN

from ..deepseek_v3 import modeling_deepseek_v3 as mla
from ..deepseek_v4.modeling_deepseek_v4 import DeepseekV4RotaryEmbedding
from ..deepseek_v32 import modeling_deepseek_v32 as indexed
from ..mistral import modeling_mistral as mistral
from .configuration_dots3_note import (
    Dots3NoteAudioConfig,
    Dots3NoteConfig,
    Dots3NoteTextConfig,
    Dots3NoteVisionConfig,
)


class Dots3NoteRMSNorm(mistral.MistralRMSNorm):
    pass


class Dots3NoteTextRotaryEmbedding(DeepseekV4RotaryEmbedding):
    def __init__(self, config, device=None):
        # ``DeepseekV4RotaryEmbedding`` iterates ``rope_parameters`` keys, but this
        # port keys RoPE parameters by layer type and released configs can carry a
        # type no layer uses (for example ``sliding_attention`` on an
        # ``indexed_attention``-only checkpoint). Iterate the declared layer types
        # instead, and skip types without RoPE parameters.
        nn.Module.__init__(self)
        self.config = config
        self.rope_type = {}
        self.attention_scaling = {}
        self.max_seq_len_cached = self.original_max_seq_len = config.max_position_embeddings
        for layer_type in sorted(set(config.layer_types or ())):
            params = (config.rope_parameters or {}).get(layer_type)
            if params is None:
                continue
            self.rope_type[layer_type] = params["rope_type"]
            init = ROPE_INIT_FUNCTIONS.get(params["rope_type"], self.compute_default_rope_parameters)
            freq, scale = init(config, device=device, layer_type=layer_type)
            self.register_buffer(layer_type + "_inv_freq", freq, persistent=False)
            self.register_buffer(layer_type + "_original_inv_freq", freq.clone(), persistent=False)
            self.attention_scaling[layer_type] = scale

    @staticmethod
    def compute_default_rope_parameters(config, device=None, seq_len=None, layer_type=None):
        width = config.per_layer_config[layer_type].qk_rope_head_dim
        freq = 1.0 / (
            config.rope_parameters[layer_type]["rope_theta"]
            ** (torch.arange(0, width, 2, device=device).float() / width)
        )
        return freq, 1.0

    def forward(self, x, position_ids, layer_type):
        freq = self.get_buffer(layer_type + "_inv_freq")
        phase = position_ids.float().unsqueeze(-1) * freq
        phase = torch.cat((phase, phase), -1)
        scale = self.attention_scaling[layer_type]
        return (phase.cos() * scale).to(x.dtype), (phase.sin() * scale).to(x.dtype)


class Dots3NoteTextIndexer(indexed.DeepseekV32Indexer):
    rotate = staticmethod(mla.apply_rotary_pos_emb_interleave)


class Dots3NoteTextAttention(mla.DeepseekV3Attention):
    norm_class = Dots3NoteRMSNorm
    indexed_mask = indexed.DeepseekV32Attention.indexed_mask

    def __init__(self, config, layer_idx):
        self.layer_type = config.layer_types[layer_idx]
        per_layer = config.per_layer_config[self.layer_type]
        super().__init__(per_layer, layer_idx)
        self.config = config
        self.q_a_layernorm = self.norm_class(self.q_lora_rank, config.rms_norm_eps)
        self.kv_a_layernorm = self.norm_class(self.kv_lora_rank, config.rms_norm_eps)
        self.k_rope_only_layernorm = self.norm_class(self.qk_rope_head_dim, config.rms_norm_eps)
        self.g_proj = nn.Linear(config.hidden_size, self.num_heads, bias=False)
        self.has_indexer = self.layer_type == "indexed_attention"
        if self.has_indexer:
            self.indexer = Dots3NoteTextIndexer(per_layer, layer_idx)

    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        b, s, _ = hidden_states.shape
        rotary = position_embeddings[self.layer_type] if isinstance(position_embeddings, dict) else position_embeddings
        latent = self.q_a_layernorm(self.q_a_proj(hidden_states)) * (self.config.hidden_size / self.q_lora_rank) ** 0.5
        q = self.q_b_proj(latent)
        q0, qr = (
            q.reshape(b, s, self.num_heads, -1)
            .transpose(1, 2)
            .split([self.qk_nope_head_dim, self.qk_rope_head_dim], -1)
        )
        kv, kr = self.kv_a_proj_with_mqa(hidden_states).split([self.kv_lora_rank, self.qk_rope_head_dim], -1)
        qr, kr = self.rotate_queries_keys(qr, self.k_rope_only_layernorm(kr.unsqueeze(1)), rotary)
        kv = self.kv_a_layernorm(kv).unsqueeze(1) * (self.config.hidden_size / self.kv_lora_rank) ** 0.5
        if cache is not None:
            kv, kr = cache.update(kv, kr, self.layer_idx)
        query = torch.cat((q0, qr), -1)
        key, value = self.expand_kv(kv, kr)
        mask = attention_mask[self.layer_type] if isinstance(attention_mask, dict) else attention_mask
        if self.has_indexer:
            mask = self.indexed_mask(hidden_states, latent, rotary, mask, cache)
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, mla.eager_attention_forward)
        y, w = attend(
            self,
            query,
            key,
            value,
            mask,
            scaling=self.scaling,
            dropout=self.config.attention_dropout if self.training else 0.0,
            **kwargs,
        )
        y = y * self.g_proj(hidden_states).sigmoid().unsqueeze(-1)
        return self.out(y.reshape(b, s, -1)), w


class Dots3NoteTextMLP(mla.DeepseekV3MLP):
    pass


@use_experts_implementation
class Dots3NoteExperts(mla.DeepseekV3Experts):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.config = config
        self.num_experts = config.local_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim))
        # Match the parent storage: the published tensor name is ``down_proj``
        # and the canonical view is the inherited ``down`` property. Storing it
        # as ``down`` here made ``down``/``down_proj`` resolve to each other.
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))
        self.act_fn = ACT2FN[config.hidden_act]


class Dots3NoteTextTopkRouter(mla.DeepseekV3TopkRouter):
    def __init__(self, config):
        super().__init__(config)
        self.num_group = config.n_group
        self.topk_group = config.topk_group
        self.top_k = config.experts_per_token


class Dots3NoteTextMoE(mla.DeepseekV3MoE):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.experts = Dots3NoteExperts(config)
        self.router = Dots3NoteTextTopkRouter(config)
        self.shared_experts = Dots3NoteTextMLP(
            config, config.shared_experts_intermediate_size * config.n_shared_experts
        )


class Dots3NoteTextDecoderLayer(mla.DeepseekV3DecoderLayer):
    attention_class = Dots3NoteTextAttention
    norm_class = Dots3NoteRMSNorm
    mlp_class = Dots3NoteTextMLP
    moe_class = Dots3NoteTextMoE


class Dots3NotePreTrainedModel(mla.DeepseekV3PreTrainedModel):
    _keep_in_fp32_modules_strict = ["e_score_correction_bias", "router.weight"]

    _supports_flash_attn = False
    _supports_flex_attn = False

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Dots3NoteTextRotaryEmbedding):
            for kind, rope_type in module.rope_type.items():
                fn = ROPE_INIT_FUNCTIONS.get(rope_type, module.compute_default_rope_parameters)
                freq, _ = fn(module.config, layer_type=kind)
                getattr(module, kind + "_inv_freq").copy_(freq)
                getattr(module, kind + "_original_inv_freq").copy_(freq)

    config_class = Dots3NoteConfig
    _no_split_modules = ["Dots3NoteTextDecoderLayer", "Dots3NoteAudioLayer", "Dots3NoteVisionBlock"]
    _can_record_outputs = {
        "hidden_states": Dots3NoteTextDecoderLayer,
        "attentions": Dots3NoteTextAttention,
        "router_logits": OutputRecorder(Dots3NoteTextTopkRouter, index=0),
    }


class Dots3NoteTextModel(Dots3NotePreTrainedModel, mla.DeepseekV3Model):
    input_modalities = "text"
    layer_class = Dots3NoteTextDecoderLayer
    norm_class = Dots3NoteRMSNorm
    rotary_class = Dots3NoteTextRotaryEmbedding
    config_class = Dots3NoteTextConfig

    @merge_with_config_defaults
    @capture_outputs
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        x = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            start = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(x.shape[1], device=x.device) + start).unsqueeze(0)
        masks = {}
        rotary = {}
        for kind in set(self.config.layer_types):
            rotary[kind] = self.rotary_emb(x, position_ids, kind)
            if isinstance(attention_mask, dict):
                masks[kind] = attention_mask[kind]
            elif kind == "indexed_attention":
                masks[kind] = create_compression_mask(self.config, x, attention_mask, cache)
            else:
                make = create_sliding_window_causal_mask if kind == "sliding_attention" else create_causal_mask
                masks[kind] = make(self.config, x, attention_mask, cache, position_ids)
        for layer in self.layers:
            x = layer(
                x,
                attention_mask=masks,
                position_ids=position_ids,
                position_embeddings=rotary,
                cache=cache,
                use_cache=use_cache,
                **kwargs,
            )
        return MoeModelOutputWithPast(last_hidden_state=self.norm(x), cache=cache)


class Dots3NoteForCausalLM(Dots3NotePreTrainedModel, mla.DeepseekV3ForCausalLM):
    config_class = Dots3NoteTextConfig
    decoder_class = Dots3NoteTextModel


class Dots3NoteAudioConvStem(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        channels = config.downsample_hidden_size
        self.convs = nn.ModuleList(nn.Conv2d(1 if i == 0 else channels, channels, 3, 2, 1) for i in range(3))
        self.conv_out = nn.Linear(config.conv_output_size, config.hidden_size, bias=False)

    def forward(self, input_features, audio_sample_lengths):
        x = input_features.unsqueeze(1)
        for conv in self.convs:
            x = F.gelu(conv(x))
        x = self.conv_out(x.permute(0, 3, 1, 2).flatten(2))
        lengths = (audio_sample_lengths + self.config.samples_per_token - 1) // self.config.samples_per_token
        live = torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]
        return x, live


class Dots3NoteAudioRotaryEmbedding(mistral.MistralRotaryEmbedding):
    @staticmethod
    def compute_default_rope_parameters(config, **kwargs):
        width = int(config.head_dim * config.rope_parameters["partial_rotary_factor"])
        return 1.0 / (
            config.rope_parameters["rope_theta"]
            ** (torch.arange(0, width, 2, device=kwargs.get("device")).float() / width)
        ), 1.0


class Dots3NoteAudioAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.head_dim = config.head_dim
        self.num_key_value_groups = 1
        self.is_causal = False
        self.q = nn.Linear(config.hidden_size, config.hidden_size, bias=config.attention_bias)
        self.k = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.v = nn.Linear(config.hidden_size, config.hidden_size, bias=config.attention_bias)
        self.out = nn.Linear(config.hidden_size, config.hidden_size, bias=config.attention_bias)

    def forward(self, hidden_states, position_embeddings, attention_mask=None, **kwargs):
        b, s, _ = hidden_states.shape
        q, k, v = (
            proj(hidden_states).reshape(b, s, -1, self.head_dim).transpose(1, 2)
            for proj in (self.q, self.k, self.v)
        )
        width = position_embeddings[0].size(-1)
        qr, kr = mla.apply_rotary_pos_emb(q[..., :width], k[..., :width], *position_embeddings)
        q = torch.cat((qr, q[..., width:]), -1)
        k = torch.cat((kr, k[..., width:]), -1)
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, mla.eager_attention_forward)
        y, w = attend(
            self,
            q,
            k,
            v,
            attention_mask,
            scaling=self.head_dim**-0.5,
            dropout=self.config.attention_dropout if self.training else 0.0,
            **kwargs,
        )
        return self.out(y.reshape(b, s, -1)), w


class Dots3NoteAudioMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_up_proj = nn.Linear(config.hidden_size, 2 * config.intermediate_size)
        self.down = nn.Linear(config.intermediate_size, config.hidden_size)
        self.activation_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_states):
        gate, up = self.gate_up_proj(hidden_states).chunk(2, -1)
        return self.down(self.activation_fn(gate) * up)


class Dots3NoteAudioLayer(mistral.MistralDecoderLayer):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.self_attn = Dots3NoteAudioAttention(config)
        self.input_layernorm = Dots3NoteRMSNorm(config.hidden_size, 1e-6)
        self.mlp = Dots3NoteAudioMLP(config)
        self.post_attention_layernorm = Dots3NoteRMSNorm(config.hidden_size, 1e-6)
        self.resid_attn_dropout = nn.Dropout(config.dropout)
        self.resid_mlp_dropout = nn.Dropout(config.dropout)

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, **kwargs):
        attn, _ = self.self_attn(self.input_layernorm(hidden_states), position_embeddings, attention_mask, **kwargs)
        hidden_states = hidden_states + self.resid_attn_dropout(attn)
        return hidden_states + self.resid_mlp_dropout(self.mlp(self.post_attention_layernorm(hidden_states)))


class Dots3NoteAudioAdapter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.norm = nn.LayerNorm(config.adapter_input_size)
        self.fc1 = nn.Linear(config.adapter_input_size, config.adapter_out_dim)
        self.activation = ACT2FN["gelu"]
        self.fc2 = nn.Linear(config.adapter_out_dim, config.adapter_out_dim)

    def forward(self, x):
        return self.fc2(self.activation(self.fc1(self.norm(x))))


class Dots3NoteAudioPreTrainedModel(Dots3NotePreTrainedModel):
    input_modalities = "text"
    _supports_flash_attn = True
    _supports_flex_attn = True
    config_class = Dots3NoteAudioConfig
    _can_record_outputs = {"hidden_states": Dots3NoteAudioLayer, "attentions": Dots3NoteAudioAttention}


class Dots3NoteAudioModel(Dots3NoteAudioPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.conv_stem = Dots3NoteAudioConvStem(config)
        self.rotary_emb = Dots3NoteAudioRotaryEmbedding(config)
        self.layers = nn.ModuleList(Dots3NoteAudioLayer(config) for _ in range(config.layers_hidden))
        self.layer_norm = Dots3NoteRMSNorm(config.hidden_size, 1e-6)
        self.adapter = Dots3NoteAudioAdapter(config)
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_features, chunk_sample_lengths, **kwargs):
        x, live = self.conv_stem(input_features, chunk_sample_lengths)
        positions = torch.arange(x.shape[1], device=x.device)[None]
        rotary = self.rotary_emb(x, positions)
        mask = x.new_zeros((x.shape[0], 1, 1, x.shape[1])).masked_fill(
            ~live[:, None, None, :], torch.finfo(x.dtype).min
        )
        for layer in self.layers:
            x = layer(x, attention_mask=mask, position_embeddings=rotary, **kwargs)
        x = self.layer_norm(x)
        return BaseModelOutputWithPooling(last_hidden_state=x, pooler_output=self.adapter(x[live]))


class Dots3NoteVisionPatchEmbed(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.proj = nn.Conv2d(config.channels, config.hidden_size, config.patch_size, config.patch_size)
        self.norm = Dots3NoteRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, pixel_values):
        image = pixel_values.reshape(-1, self.proj.in_channels, *self.proj.kernel_size)
        return self.norm(self.proj(image.to(self.proj.weight.dtype)).flatten(1))


class Dots3NoteVisionRotaryEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.rope_type = "axial"
        freq, self.attention_scaling = self.compute_axial_rope_parameters(config)
        self.register_buffer("inv_freq", freq, persistent=False)
        self.register_buffer("original_inv_freq", freq.clone(), persistent=False)

    @staticmethod
    def compute_axial_rope_parameters(config, **kwargs):
        width = config.hidden_size // config.attention_heads // 2
        freq = 1.0 / (config.rope_parameters["rope_theta"] ** (torch.arange(0, width, 2).float() / width))
        return freq, 1.0

    def forward(self, x, position_ids):
        phase = (position_ids.float().unsqueeze(-1) * self.inv_freq).flatten(1)
        phase = torch.cat((phase, phase), -1)
        return phase.cos().to(x.dtype), phase.sin().to(x.dtype)


class Dots3NoteVisionAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.num_heads = config.attention_heads
        self.head_dim = config.hidden_size // self.num_heads
        self.fused_qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=config.attention_bias)
        self.proj = nn.Linear(config.hidden_size, config.hidden_size, bias=config.attention_bias)
        self.q_norm = Dots3NoteRMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = Dots3NoteRMSNorm(self.head_dim, config.rms_norm_eps)
        self.num_key_value_groups = 1
        self.is_causal = False

    def forward(self, hidden_states, cu_seqlens, position_embeddings, **kwargs):
        q, k, v = self.fused_qkv(hidden_states).reshape(-1, 3, self.num_heads, self.head_dim).unbind(1)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = mla.apply_rotary_pos_emb(q, k, *position_embeddings, unsqueeze_dim=1)
        streams = torch.arange(cu_seqlens.numel() - 1, device=q.device).repeat_interleave(cu_seqlens.diff())
        same = streams[:, None] == streams
        mask = q.new_zeros((1, 1, len(q), len(q))).masked_fill(~same, torch.finfo(q.dtype).min)
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, mla.eager_attention_forward)
        y, _ = attend(
            self,
            *(t.transpose(0, 1)[None] for t in (q, k, v)),
            mask,
            scaling=self.head_dim**-0.5,
            dropout=self.config.attention_dropout if self.training else 0.0,
            **kwargs,
        )
        return self.proj(y.reshape_as(hidden_states))


class Dots3NoteVisionMLP(mla.DeepseekV3MLP):
    pass


class Dots3NoteVisionTopKRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(config.local_experts, config.hidden_size))
        self.top_k = config.experts_per_token
        self.router_scaling_factor = config.router_scaling_factor

    def forward(self, hidden_states, e_score_correction_bias):
        logits = F.linear(hidden_states.float(), self.weight.float())
        scores = logits.sigmoid()
        indices = (scores + e_score_correction_bias).topk(self.top_k, dim=-1).indices
        weights = scores.gather(-1, indices)
        return logits, weights / (weights.sum(-1, keepdim=True) + 1e-20) * self.router_scaling_factor, indices


class Dots3NoteVisionMoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.experts = Dots3NoteExperts(config)
        self.router = Dots3NoteVisionTopKRouter(config)
        self.register_buffer("e_score_correction_bias", torch.zeros(config.local_experts))

    def forward(self, hidden_states):
        _, weights, indices = self.router(hidden_states, self.e_score_correction_bias)
        return self.experts(hidden_states, indices, weights)


class Dots3NoteVisionBlock(nn.Module):
    def __init__(self, config, idx):
        super().__init__()
        self.input_layernorm = Dots3NoteRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = Dots3NoteVisionAttention(config)
        self.post_attention_layernorm = Dots3NoteRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = (
            Dots3NoteVisionMoE(config.per_layer_config[idx])
            if config.mlp_layer_types[idx] == "sparse"
            else Dots3NoteVisionMLP(config)
        )

    def forward(self, hidden_states, cu_seqlens, position_embeddings, **kwargs):
        x = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states), cu_seqlens, position_embeddings, **kwargs
        )
        return x + self.mlp(self.post_attention_layernorm(x))


class Dots3NoteVisionMerger(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_q = nn.LayerNorm(config.adapter_in_dim, eps=1e-6)
        width = config.adapter_in_dim * config.adapter_merge_size**2
        self.mlp = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, config.adapter_out_dim))

    def forward(self, x):
        return self.mlp(self.ln_q(x).reshape(-1, self.mlp[0].in_features))


class Dots3NoteVisionPreTrainedModel(Dots3NotePreTrainedModel):
    input_modalities = ("image", "video")
    _supports_flash_attn = True
    config_class = Dots3NoteVisionConfig
    _can_record_outputs = None


class Dots3NoteVisionModel(Dots3NoteVisionPreTrainedModel):
    _can_record_outputs = {"hidden_states": Dots3NoteVisionBlock}

    def __init__(self, config):
        super().__init__(config)
        self.patch_embed = Dots3NoteVisionPatchEmbed(config)
        self.rotary_emb = Dots3NoteVisionRotaryEmbedding(config)
        self.blocks = nn.ModuleList(Dots3NoteVisionBlock(config, i) for i in range(config.layers_hidden))
        self.merger = Dots3NoteVisionMerger(config)
        self.norm = Dots3NoteRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, pixel_values, grid_thw, **kwargs):
        x = self.patch_embed(pixel_values)
        merge = self.config.spatial_merge_size
        positions = []
        for time, height, width in grid_thw.tolist():
            coords = torch.cartesian_prod(torch.arange(height, device=x.device), torch.arange(width, device=x.device))
            coords = (
                coords.reshape(height // merge, merge, width // merge, merge, 2).permute(0, 2, 1, 3, 4).reshape(-1, 2)
            )
            positions.append(coords.repeat(time, 1))
        rotary = self.rotary_emb(x, torch.cat(positions))
        lengths = (grid_thw[:, 1] * grid_thw[:, 2]).repeat_interleave(grid_thw[:, 0])
        cu = F.pad(lengths.cumsum(0), (1, 0))
        for layer in self.blocks:
            x = layer(x, cu, rotary, **kwargs)
        x = self.norm(x)
        return BaseModelOutputWithPooling(last_hidden_state=x, pooler_output=self.merger(x))


class Dots3NoteModel(Dots3NotePreTrainedModel):
    input_modalities = ("image", "video", "audio", "text")

    def __init__(self, config):
        super().__init__(config)
        self.language_model = Dots3NoteTextModel(config.text_config)
        self.vision_tower = Dots3NoteVisionModel(config.vision_config)
        self.audio_tower = Dots3NoteAudioModel(config.audio_config)
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, embeddings):
        self.language_model.set_input_embeddings(embeddings)

    def get_image_features(self, pixel_values, image_grid_thw, **kwargs):
        output = self.vision_tower(
            pixel_values, image_grid_thw, return_dict=True, **{k: v for k, v in kwargs.items() if k != "return_dict"}
        )
        lengths = image_grid_thw.prod(-1) // (self.config.vision_config.spatial_merge_size**2)
        output.pooler_output = output.pooler_output.split(lengths.tolist())
        return output

    def get_video_features(self, pixel_values_videos, video_grid_thw, **kwargs):
        return self.get_image_features(pixel_values_videos, video_grid_thw, **kwargs)

    def get_audio_features(self, input_features, chunk_sample_lengths, **kwargs):
        return self.audio_tower(input_features, chunk_sample_lengths, **kwargs)

    def get_placeholder_mask(self, input_ids, inputs_embeds, features, token_id):
        if input_ids is None:
            target = self.get_input_embeddings().weight[token_id]
            selected = (inputs_embeds == target).all(dim=-1)
        else:
            selected = input_ids == token_id
        if selected.sum() != features.numel() // inputs_embeds.size(-1):
            raise ValueError("Placeholder count must match the number of modality features.")
        return selected.unsqueeze(-1).expand_as(inputs_embeds)

    @can_return_tuple
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        pixel_values=None,
        image_grid_thw=None,
        pixel_values_videos=None,
        video_grid_thw=None,
        input_features=None,
        chunk_sample_lengths=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        x = self.get_input_embeddings()(input_ids) if inputs_embeds is None else inputs_embeds
        encoded = dict(mm_encoder_outputs or {})
        for kind, token_id, raw, layout, encode in (
            ("image", self.config.image_token_id, pixel_values, image_grid_thw, self.get_image_features),
            ("video", self.config.video_token_id, pixel_values_videos, video_grid_thw, self.get_video_features),
            ("audio", self.config.audio_token_id, input_features, chunk_sample_lengths, self.get_audio_features),
        ):
            if kind not in encoded and raw is not None:
                encoded[kind] = encode(raw, layout, return_dict=True)
            if encoded.get(kind) is not None:
                features = encoded[kind].pooler_output
                if isinstance(features, (tuple, list)):
                    features = torch.cat(features)
                selected = self.get_placeholder_mask(input_ids, x, features, token_id)
                x = x.masked_scatter(selected, features.to(x))
        out = self.language_model(
            inputs_embeds=x, attention_mask=attention_mask, position_ids=position_ids, cache=cache, **kwargs
        )
        return MultimodalMoeBaseModelOutputWithPast(
            **out, image_outputs=encoded.get("image"), video_outputs=encoded.get("video")
        )


class Dots3NoteForConditionalGeneration(Dots3NotePreTrainedModel, GenerationMixin):
    input_modalities = ("image", "video", "audio", "text")
    _tied_weights_keys = {"lm_head.weight": "model.language_model.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = Dots3NoteModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab, bias=False)
        self.post_init()

    def get_audio_features(self, input_features, chunk_sample_lengths, **kwargs):
        return self.model.get_audio_features(input_features, chunk_sample_lengths, **kwargs)

    @can_return_tuple
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids=None,
        input_features=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        chunk_sample_lengths=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        out = self.model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            input_features=input_features,
            chunk_sample_lengths=chunk_sample_lengths,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(out.last_hidden_state, logits_to_keep))
        loss = (
            None
            if labels is None
            else self.loss_function(
                logits=logits, labels=labels, vocab_size=self.config.text_config.vocab, **kwargs
            )
        )
        return MultimodalMoeCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=out.cache,
            hidden_states=out.hidden_states,
            attentions=out.attentions,
            router_logits=out.router_logits,
            image_outputs=out.image_outputs,
        )
