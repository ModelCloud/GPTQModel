# SPDX-License-Identifier: Apache-2.0
"""HY4's indexed latent attention, independent residual streams and multimodal encoder."""

import itertools
from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import FEATURE, SDPA
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..model_entry import TypedModelBase
from ..native.auto.checkpoint import canonical_checkpoint_load_config
from ..native.deepseek_v3.modeling_deepseek_v3 import apply_rotary_pos_emb_interleave, yarn_apply_mscale
from ..native.deepseek_v32.modeling_deepseek_v32 import (
    DeepseekV32Attn,
    DeepseekV32Experts,
    DeepseekV32Indexer,
    DeepseekV32MLP,
    DeepseekV32ModelBase,
    DeepseekV32MoE,
    DeepseekV32RMSNorm,
    DeepseekV32RotaryEmbedding,
    DeepseekV32TopkRouter,
)
from ..native.hunyuan_vl.modeling_hunyuan_vl import HunYuanVLVisionBlock, HunYuanVLVisionPatchEmbed
from ..runtime import (
    BaseModelOutputWithPooling,
    DynamicCache,
    GenerationMixin,
    MoeCausalLMOutputWithPast,
    MoeModelOutputWithPast,
    MultimodalMoeBaseModelOutputWithPast,
    can_return_tuple,
    create_causal_mask,
    load_checkpoint_weights,
    merge_with_config_defaults,
    use_experts_implementation,
)
from .checkpoint import checkpoint_mapping
from .configuration import HYV4VLConfig, HYV4VLTextConfig, HYV4VLVisionConfig


class _HyperConnection(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.streams = config.hc_mult
        self.eps = config.hc_eps
        self.norm_eps = config.rms_norm_eps
        self.magnitude = config.hc_magnitude
        self.fn = nn.Parameter(torch.zeros(2 * self.streams, self.streams * config.hidden_size))
        self.base = nn.Parameter(torch.zeros(2 * self.streams))
        self.scale = nn.Parameter(torch.full((2,), 0.01))

    def forward(self, streams):
        device_type = streams.device.type if isinstance(streams.device.type, str) else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            flat = streams.flatten(-2).float()
            inverse_rms = torch.rsqrt(flat.square().mean(-1, keepdim=True) + self.norm_eps)
            mix = F.linear(flat, self.fn.float()) * inverse_rms
            pre_b, post_b = self.base.split(self.streams, dim=-1)
            pre_scale, post_scale = self.scale.unbind(0)
            pre_logits, post_logits = mix.split(self.streams, dim=-1)
            pre = torch.sigmoid(pre_logits * pre_scale + pre_b) + self.eps
            post = self.magnitude * torch.sigmoid(post_logits * post_scale + post_b) + self.eps
            x = torch.sum(pre.unsqueeze(-1) * streams, dim=2)
        return post, x.to(streams.dtype)


class _HyperHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hc_fn = nn.Parameter(torch.zeros(config.hc_mult, config.hc_mult * config.hidden_size))
        self.hc_base = nn.Parameter(torch.zeros(config.hc_mult))
        self.hc_scale = nn.Parameter(torch.full((1,), 0.01))
        self.eps = config.hc_eps
        self.norm_eps = config.rms_norm_eps

    def forward(self, streams):
        device_type = streams.device.type if isinstance(streams.device.type, str) else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            flat = streams.flatten(-2).float()
            inverse_rms = torch.rsqrt(flat.square().mean(-1, keepdim=True) + self.norm_eps)
            mixes = F.linear(flat, self.hc_fn.float()) * inverse_rms
            pre = torch.sigmoid(mixes * self.hc_scale.float() + self.hc_base.float()) + self.eps
            out = (pre.unsqueeze(-1) * streams).sum(dim=2)
        return out.to(streams.dtype)


class _RotaryEmbedding(DeepseekV32RotaryEmbedding):
    def __init__(self, config):
        super().__init__(config)
        self.sections = config.rope_parameters["mrope_section"]

    @staticmethod
    def compute_default_rope_parameters(config, **kwargs):
        dim = config.qk_rope_head_dim
        exponent = -torch.arange(0, dim, 2, dtype=torch.float32) / dim
        return config.rope_parameters["rope_theta"] ** exponent, 1.0

    def forward(self, x, positions):
        positions = positions.expand(3, -1, -1)
        phases = positions[..., None] * self.inv_freq.float()
        angles = phases[0].clone()
        for axis in (1, 2):
            component = slice(axis, self.sections[axis] * 3, 3)
            angles[..., component] = phases[axis, ..., component]
        angles = torch.cat([angles, angles], -1)
        return angles.cos().to(x.dtype), angles.sin().to(x.dtype)


class _Indexer(DeepseekV32Indexer):
    def forward(self, hidden_states, q_resid, embedding, allowed, bias, cache=None):
        b, t, _ = hidden_states.shape
        query = self.wq_b(q_resid).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        keys = self.k_norm(self.wk(hidden_states).to(self.k_norm.weight.dtype)).to(query.dtype).unsqueeze(1)
        q0, qr = query.split((self.head_dim - self.qk_rope_head_dim, self.qk_rope_head_dim), -1)
        k0, kr = keys.split((self.head_dim - self.qk_rope_head_dim, self.qk_rope_head_dim), -1)
        qr, kr = apply_rotary_pos_emb_interleave(qr, kr, *embedding)
        query = torch.cat([qr, q0], -1)
        keys = torch.cat([kr, k0], -1).squeeze(1)
        if cache is not None:
            # HY4 selects physical KV positions, including slots excluded by the causal mask.
            boundaries = torch.arange(allowed.shape[-1] + 1, device=keys.device).expand(b, -1)
            keys = cache.update_compressed_states(keys, self.layer_idx, boundaries, t)
        dot = (query.float() @ keys.float().transpose(-2, -1).unsqueeze(1)).relu()
        scores = (
            dot * self.weights_proj(hidden_states.to(self.weights_proj.weight.dtype)).transpose(1, 2).unsqueeze(-1)
        ).sum(1)
        if bias is not None:
            scores = scores + bias
        scores.masked_fill_(~allowed, -torch.inf)
        return scores.topk(min(self.index_topk, keys.shape[1]), -1).indices


class _IndexedAttn(nn.Module):
    # HY layers exchange selected token indices and share the DeepSeek MLA expansion.
    expand_kv = DeepseekV32Attn.expand_kv

    def __init__(self, config, idx):
        super().__init__()
        self.config = config
        self.layer_idx = idx
        self.attention_dropout = config.attention_dropout
        self.attn_heads = config.attn_heads
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_head_dim = config.qk_head_dim
        self.value_head_dim = config.v_head_dim
        self.is_causal = True
        self.scaling = yarn_apply_mscale(config.rope_parameters, self.qk_head_dim**-0.5)
        self.sinks = nn.Parameter(torch.full((self.attn_heads,), config.learnable_sink_init))
        self.q_a_proj = nn.Linear(config.hidden_size, config.q_lora_rank, bias=config.attention_bias)
        self.q_a_layernorm = DeepseekV32RMSNorm(config.q_lora_rank, config.projection_norm_eps)
        self.q_b_proj = nn.Linear(config.q_lora_rank, self.attn_heads * self.qk_head_dim, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(
            config.hidden_size, self.kv_lora_rank + self.qk_rope_head_dim, bias=config.attention_bias
        )
        self.kv_a_layernorm = DeepseekV32RMSNorm(self.kv_lora_rank, config.projection_norm_eps)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank, self.attn_heads * (self.qk_nope_head_dim + self.value_head_dim), bias=False
        )
        self.out = nn.Linear(self.attn_heads * self.value_head_dim, config.hidden_size, bias=config.attention_bias)
        self.gate = nn.Linear(config.hidden_size, self.attn_heads * self.value_head_dim, bias=False)
        self.skip_topk = config.indexer_types[idx] == "shared"
        self.indexer = None if self.skip_topk else _Indexer(config, idx)
        if self.indexer is not None:
            self.indexer.k_norm.eps = config.rms_norm_eps

    def forward(self, x, mask, embedding, positions, cache, indices):
        b, t, _ = x.shape
        q_latent = self.q_a_layernorm(self.q_a_proj(x))
        q = self.q_b_proj(q_latent).view(b, t, self.attn_heads, self.qk_head_dim).transpose(1, 2)
        q0, qr = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], -1)
        kv, kr = self.kv_a_proj_with_mqa(x).split([self.kv_lora_rank, self.qk_rope_head_dim], -1)
        qr, kr = apply_rotary_pos_emb_interleave(qr, kr.unsqueeze(1), *embedding)
        kv = self.kv_a_layernorm(kv).unsqueeze(1)
        if cache is not None:
            kv, kr = cache.update(kv, kr, self.layer_idx)
        keys, values = self.expand_kv(kv, kr)
        allowed = bias = None
        if mask is not None:
            if mask.dtype == torch.bool:
                allowed = mask[:, 0]
            else:
                allowed = mask[:, 0] > torch.finfo(mask.dtype).min
                bias = mask
        if self.indexer is not None:
            index_bias = bias[:, 0] if bias is not None else None
            indices = self.indexer(x, q_latent, embedding, allowed, index_bias, cache=cache)
        kv_length = keys.shape[-2]
        valid = (indices >= 0) & (indices < kv_length)
        selected = torch.zeros((b, t, kv_length), dtype=torch.int32, device=x.device).scatter_add_(
            -1, indices.clamp(0, kv_length - 1).long(), valid.int()
        ).ne(0)
        if allowed is not None:
            selected = selected & allowed
        scores = torch.cat([q0, qr], -1) @ keys.transpose(-2, -1) * self.scaling
        if bias is not None:
            scores = scores + bias
        scores = scores.masked_fill(~selected[:, None], torch.finfo(scores.dtype).min)
        bins = self.sinks.view(1, -1, 1, 1).expand(b, -1, t, 1)
        logits = torch.cat((scores, bins), -1)
        logits = logits - logits.amax(dim=-1, keepdim=True)
        probs = F.softmax(logits, dim=-1, dtype=logits.dtype)[..., :-1]
        probs = F.dropout(
            probs, p=self.attention_dropout if self.training else 0.0, training=self.training
        ).to(values.dtype)
        context = (probs @ values).transpose(1, 2).reshape(b, t, -1)
        return self.out(context * self.gate(x).sigmoid()), indices


@use_experts_implementation
class _RoutedExperts(DeepseekV32Experts):
    """Hy4 clips just the routed SwiGLU branch, before its activation."""

    def __init__(self, config):
        super().__init__(config)
        self.limit = config.swiglu_limit

    def _apply_gate(self, gate_up):
        gate, up = gate_up.chunk(2, dim=-1)
        return F.silu(gate.clamp(max=self.limit)) * up.clamp(-self.limit, self.limit)

    def _forward_routed(self, x, indices, weights):
        out = torch.zeros_like(x)
        for expert_index in indices.unique().tolist():
            tokens, slots = torch.where(indices == expert_index)
            selected = x.index_select(0, tokens)
            expert = self._modules.get(str(expert_index))
            if expert is None:
                product = self._apply_gate(F.linear(selected, self.gate_up_proj[expert_index]))
                values = F.linear(product, self.down[expert_index])
            else:
                gate, up = expert.gate(selected), expert.up(selected)
                product = F.silu(gate.clamp(max=self.limit)) * up.clamp(-self.limit, self.limit)
                values = expert.down(product)
            out.index_add_(0, tokens, (values * weights[tokens, slots, None]).to(out.dtype))
        return out

    forward = _forward_routed


class _MoE(DeepseekV32MoE):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.experts = _RoutedExperts(config)
        self.router = DeepseekV32TopkRouter(config)
        self.shared_experts = DeepseekV32MLP(
            config, intermediate_size=config.moe_intermediate_size * config.n_shared_experts
        )


class _DecoderLayer(nn.Module):
    def __init__(self, config, idx):
        super().__init__()
        self.self_attn = _IndexedAttn(config, idx)
        self.mlp = _MoE(config) if config.mlp_layer_types[idx] == "sparse" else DeepseekV32MLP(config)
        self.input_layernorm = DeepseekV32RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attn_layernorm = DeepseekV32RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attn_hc = _HyperConnection(config)
        self.ffn_hc = _HyperConnection(config)

    def forward(
        self,
        x,
        attention_mask=None,
        position_embeddings=None,
        position_ids=None,
        cache=None,
        prev_topk_indices=None,
        **kwargs,
    ):
        dtype = x.dtype
        residual = x
        weights, merged = self.attn_hc(x)
        delta, indices = self.self_attn(
            self.input_layernorm(merged), attention_mask, position_embeddings, position_ids, cache, prev_topk_indices
        )
        x = (weights.float().unsqueeze(-1) * delta.float().unsqueeze(-2) + residual.float()).to(dtype)
        residual = x
        weights, merged = self.ffn_hc(x)
        delta = self.mlp(self.post_attn_layernorm(merged))
        return (weights.float().unsqueeze(-1) * delta.float().unsqueeze(-2) + residual.float()).to(dtype), indices


class HYV4VLTextModel(DeepseekV32ModelBase):
    supports_experts = True

    rotary_embedding_class = _RotaryEmbedding
    strict_fp32_patterns = [
        "e_score_correction_bias",
        "router.weight",
        "k_norm",
        "weights_proj",
        "sinks",
        "fn",
        "scale",
        "base",
        "hc_fn",
        "hc_scale",
        "hc_base",
    ]
    attn_features = DeepseekV32ModelBase.attn_features - {FEATURE.ATTN_SDPA}
    _can_record_outputs = {}
    no_split_modules = ["_DecoderLayer"]
    _keys_to_ignore_on_load_unexpected = []
    config_class = HYV4VLTextConfig

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(_DecoderLayer(config, i) for i in range(config.layers_hidden))
        self.norm = DeepseekV32RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = self.rotary_embedding_class(config)
        self.hc_head = _HyperHead(config)
        self.post_init()

    @merge_with_config_defaults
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
        x = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        past = cache.get_seq_length() if cache is not None else 0
        if position_ids is None:
            position_ids = torch.arange(past, past + x.shape[1], device=x.device)[None, :].expand(x.shape[0], -1)
        mask = create_causal_mask(
            config=self.config,
            inputs_embeds=x,
            attention_mask=attention_mask,
            cache=cache,
            position_ids=position_ids[0] if position_ids.ndim == 3 else position_ids,
            allow_is_causal_skip=False,
        )
        embedding = self.rotary_emb(x, position_ids)
        streams = x.unsqueeze(-2).expand(*x.shape[:-1], self.config.hc_mult, x.shape[-1])
        indices = None
        for layer in self.layers:
            streams, indices = layer(
                streams,
                attention_mask=mask,
                position_embeddings=embedding,
                position_ids=position_ids,
                cache=cache,
                prev_topk_indices=indices,
            )
        return MoeModelOutputWithPast(last_hidden_state=self.norm(self.hc_head(streams)), cache=cache)


class _PatchEmbedding(HunYuanVLVisionPatchEmbed):
    def embed_frame(self, pixels, height, width):
        projection = self.patch_embedding
        patches = pixels.unflatten(-1, (projection.in_channels, *projection.kernel_size))
        tokens = projection(patches.to(projection.weight)).flatten(1).unsqueeze(0)
        return tokens + self.interpolate_pos_encoding(tokens, height, width)

    def interpolate_pos_encoding(self, embeddings, height, width):
        # The released encoder samples the learned position grid with a 0.1-patch resize offset.
        edge = self.config.patch_grid.patches_per_edge
        table = self.position_embedding.weight[1:].reshape(edge, edge, -1).permute(2, 0, 1)[None]
        table = F.interpolate(
            table.float(),
            scale_factor=((height + 0.1) / edge, (width + 0.1) / edge),
            mode=self.config.interpolate_mode,
            align_corners=False,
            recompute_scale_factor=False,
        )
        return table.flatten(2).transpose(1, 2).to(embeddings.dtype)


class _PatchMerger(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.before_rms = DeepseekV32RMSNorm(config.hidden_size, config.rms_norm_eps)
        merge = config.patch_grid.merge_edge
        self.proj_conv = nn.Conv2d(config.hidden_size, config.hidden_size * merge**2, merge, merge)
        self.proj_out = nn.Conv2d(config.hidden_size * merge**2, config.out_hidden_size, 1)
        self.image_newline = nn.Parameter(torch.zeros(config.out_hidden_size))

    def forward(self, x, h, w):
        x = self.before_rms(x).transpose(1, 2).reshape(x.shape[0], -1, h, w)
        x = self.proj_out(F.gelu(self.proj_conv(x))).permute(0, 2, 3, 1)
        newline = self.image_newline.expand(x.shape[0], x.shape[1], 1, -1)
        return torch.cat([x, newline], 2).flatten(1, 2)


class HYV4VLVisionModel(TypedModelBase):
    supports_experts = True

    config_class = HYV4VLVisionConfig
    attn_features = SDPA

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = _PatchEmbedding(config)
        self.layers = nn.ModuleList(HunYuanVLVisionBlock(config) for _ in range(config.layers_hidden))
        self.patch_merger = _PatchMerger(config)
        self.post_init()

    def forward(self, pixel_values, grid_thw, **kwargs):
        patches = pixel_values.reshape(-1, self.embeddings.patch_embedding.in_channels * self.config.patch_grid.patch_edge**2)
        frames = [(h, w) for t, h, w in grid_thw.tolist() for _ in range(t)]
        lengths = [h * w for h, w in frames]
        inputs = patches.split(lengths)
        merged, encoded = [], []
        for frame, (h, w) in zip(inputs, frames, strict=True):
            x = self.embeddings.embed_frame(frame, h, w)
            boundaries = torch.tensor([0, h * w], device=x.device, dtype=torch.int32)
            for layer in self.layers:
                x = layer(x, cu_seqlens=boundaries, max_seqlen=h * w, attention_mask=None, **kwargs)
            merged.append(self.patch_merger(x, h, w))
            encoded.append(x)
        return BaseModelOutputWithPooling(last_hidden_state=torch.cat(encoded, 1), pooler_output=torch.cat(merged, 1))


class HYV4VLModel(TypedModelBase):
    image_inputs = EncoderInputTraits("pixel_values", ("image_grid_thw",))
    video_inputs = EncoderInputTraits("pixel_values_videos", ("video_grid_thw",))

    supports_experts = True

    config_class = HYV4VLConfig
    input_modalities = ("text", "image", "video")

    def __init__(self, config):
        super().__init__(config)
        self.language_model = HYV4VLTextModel(config.text_config)
        self.vision_tower = HYV4VLVisionModel(config.vision_config)
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.token_embedding

    def get_image_features(self, pixel_values, image_grid_thw, **kwargs):
        encoded = self.vision_tower(pixel_values, image_grid_thw, **kwargs)
        merge = self.config.vision_config.patch_grid.merge_edge
        counts = [(t * (h // merge) * (w // merge + 1)) for t, h, w in image_grid_thw.tolist()]
        encoded.pooler_output = encoded.pooler_output.squeeze(0).split(counts)
        return encoded

    def get_video_features(self, pixel_values_videos, video_grid_thw, **kwargs):
        return self.get_image_features(pixel_values_videos, video_grid_thw, **kwargs)

    def get_rope_index(
        self, input_ids, mm_token_type_ids, image_grid_thw=None, video_grid_thw=None, attention_mask=None, **kwargs
    ):
        valid = attention_mask.bool() if attention_mask is not None else torch.ones_like(input_ids, dtype=torch.bool)
        frame_grids = {
            tag: iter((h, w) for t, h, w in (grid.tolist() if grid is not None else []) for _ in range(t))
            for tag, grid in ((1, image_grid_thw), (2, video_grid_thw))
        }
        b, t = input_ids.shape
        positions = input_ids.new_ones(3, b, t)
        deltas = input_ids.new_zeros(b, 1)
        merge = self.config.vision_config.patch_grid.merge_edge
        for batch in range(b):
            chunks = []
            offset = 0
            for tag, group in itertools.groupby(mm_token_type_ids[batch, valid[batch]].tolist()):
                count = sum(1 for _ in group)
                if tag == 0:
                    linear = torch.arange(count, device=input_ids.device) + offset
                    chunks.append(linear.expand(3, -1))
                    offset += count
                    continue
                while count:
                    h, w = next(frame_grids[tag])
                    y, x = torch.meshgrid(
                        torch.arange(h // merge, device=input_ids.device),
                        torch.arange(w // merge + 1, device=input_ids.device),
                        indexing="ij",
                    )
                    if x.numel() > count:
                        raise ValueError("Media token run does not match its patch grid")
                    chunks.append(torch.stack([torch.zeros_like(x), y, x]).flatten(1) + offset)
                    offset += max(h // merge, w // merge + 1)
                    count -= x.numel()
            if chunks:
                positions[:, batch, valid[batch]] = torch.cat(chunks, dim=-1)
            deltas[batch] = offset - t
        return positions, deltas

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        mm_token_type_ids=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        x = self.get_input_embeddings()(input_ids) if inputs_embeds is None else inputs_embeds
        media = dict(mm_encoder_outputs or {})
        for modality, pixels, grid, token in (
            ("image", pixel_values, image_grid_thw, self.config.image_token_id),
            ("video", pixel_values_videos, video_grid_thw, self.config.video_token_id),
        ):
            if modality not in media and pixels is not None:
                media[modality] = self.get_image_features(pixels, grid)
            if modality in media:
                features = torch.cat(media[modality].pooler_output)
                slots = (
                    input_ids.eq(token)
                    if input_ids is not None
                    else x.eq(self.get_input_embeddings().weight[token]).all(-1)
                )
                if slots.sum() != features.shape[0]:
                    raise ValueError("Media placeholder count must equal the number of encoded media tokens")
                x = x.masked_scatter(slots.unsqueeze(-1), features.to(x))
        if position_ids is None and mm_token_type_ids is not None and (cache is None or cache.get_seq_length() == 0):
            position_ids, deltas = self.get_rope_index(
                mm_token_type_ids if input_ids is None else input_ids,
                mm_token_type_ids,
                image_grid_thw,
                video_grid_thw,
                attention_mask,
            )
        else:
            deltas = None
        if cache is not None and position_ids is None and getattr(cache, "rope_deltas", None) is not None:
            position_ids = torch.arange(x.shape[1], device=x.device) + cache.get_seq_length() + cache.rope_deltas
        output = self.language_model(
            inputs_embeds=x,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            **kwargs,
        )
        if deltas is not None and output.cache is not None:
            output.cache.rope_deltas = deltas
        return MultimodalMoeBaseModelOutputWithPast(
            **output, image_outputs=media.get("image"), video_outputs=media.get("video")
        )


def language_head_output(model, outputs, labels, logits_to_keep, kwargs):
    indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
    hidden = outputs.last_hidden_state[:, indices]
    if isinstance(model.lm_head, nn.Linear):
        hidden = hidden.to(model.lm_head.weight.dtype)
    logits = model.lm_head(hidden)
    loss = (
        model.loss_function(logits=logits, labels=labels, vocab_size=logits.shape[-1], **kwargs)
        if labels is not None
        else None
    )
    return MoeCausalLMOutputWithPast(loss=loss, logits=logits, cache=outputs.cache)


class HYV4VLForConditionalGeneration(TypedModelBase, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, position_ids=True, logits_to_keep=True)
    supports_experts = True

    text_traits = PAGED_TEXT
    strict_fp32_patterns = [*HYV4VLTextModel.strict_fp32_patterns, "lm_head"]
    config_class = HYV4VLConfig
    input_modalities = ("text", "image", "video")

    def __init__(self, config):
        super().__init__(config)
        self.model = HYV4VLModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab, bias=False)
        self.post_init()

    def _load_checkpoint_weights(self, state_dict, checkpoint_files, load_config):
        rules = checkpoint_mapping() + list(load_config.weight_mapping or ())
        # Container renames produce released spellings; resolve the remaining
        # leaf aliases against the runtime tree after those rules run.
        load_config = canonical_checkpoint_load_config(
            self, state_dict, checkpoint_files, replace(load_config, weight_mapping=rules)
        )
        return load_checkpoint_weights(
            self, state_dict, checkpoint_files, load_config
        )

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        mm_token_type_ids=None,
        logits_to_keep=0,
        **kwargs,
    ):
        outputs = self.model(
            input_ids,
            attention_mask,
            position_ids,
            cache,
            inputs_embeds,
            use_cache,
            pixel_values,
            pixel_values_videos,
            image_grid_thw,
            video_grid_thw,
            mm_token_type_ids,
            **kwargs,
        )
        return language_head_output(self, outputs, labels, logits_to_keep, kwargs)

    def _prepare_position_ids_for_generation(self, inputs_tensor, model_kwargs):
        if model_kwargs.get("mm_token_type_ids") is not None:
            return self.model.get_rope_index(
                inputs_tensor,
                **{
                    key: model_kwargs.get(key)
                    for key in ("mm_token_type_ids", "image_grid_thw", "video_grid_thw", "attention_mask")
                },
            )[0]
        return super()._prepare_position_ids_for_generation(inputs_tensor, model_kwargs)

    def prepare_inputs_for_generation(self, *args, **kwargs):
        result = super().prepare_inputs_for_generation(*args, **kwargs)
        if result.get("cache") is not None and result["cache"].get_seq_length():
            result.pop("pixel_values", None)
            result.pop("pixel_values_videos", None)
        return result
