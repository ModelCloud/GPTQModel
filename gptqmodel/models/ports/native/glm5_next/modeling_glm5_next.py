# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GLM-5 Next multimodal decoder with pooled index selection and multiple residual streams."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers import initialization as init
from transformers.generation import GenerationMixin
from transformers.integrations.moe import use_experts_implementation
from transformers.masking_utils import create_compression_mask
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import can_return_tuple, merge_with_config_defaults
from transformers.utils.output_capturing import OutputRecorder, capture_outputs
from transformers.vision_utils import get_vision_attention_seqlens, get_vision_position_ids

from gptqmodel.utils.leapquant import LeapQuantGenerationMixin, make_leapquant_cache, validate_leapquant_inputs
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.router_loss import load_balancing_loss_func

from ...runtime import (
    ALL_ATTENTION_FUNCTIONS,
    BaseModelOutputWithPooling,
    GradientCheckpointingLayer,
    MoeModelOutputWithPast,
    MultimodalMoeBaseModelOutputWithPast,
    MultimodalMoeCausalLMOutputWithPast,
    slice_logits_to_keep,
)
from .. import _qwen2_vision as vision
from .._qwen2_multimodal import CompositeModel, ConditionalGeneration
from ..deepseek_v3 import modeling_deepseek_v3 as core
from ..deepseek_v32.modeling_deepseek_v32 import indexed_attention_mask
from ..llama.modeling_llama import LlamaRMSNorm, eager_attention_forward
from .configuration_glm5_next import Glm5NextConfig, Glm5NextTextConfig, Glm5NextVisionConfig


class Glm5NextTextRMSNorm(LlamaRMSNorm):
    pass


class Glm5NextRMSNorm(LlamaRMSNorm):
    pass


class Glm5NextVisionPatchEmbed(vision.PatchEmbedding):
    pass


class Glm5NextVisionRotaryEmbedding(vision.AxialRotaryEmbedding):
    pass


class Glm5NextTextTopkRouter(core.DeepseekV3TopkRouter):
    def __init__(self, config):
        super().__init__(config)
        self.top_k = config.experts_per_token
        self.num_group = config.n_group
        self.topk_group = config.topk_group


class Glm5NextPreTrainedModel(core.DeepseekV3PreTrainedModel):
    _keep_in_fp32_modules_strict = [
        "e_score_correction_bias",
        "gate.weight",
        "conv1d",
        "dt_bias",
        "A_log",
        "attn_hc.base",
        "attn_hc.scale",
        "ffn_hc.base",
        "ffn_hc.scale",
    ]
    _supports_flash_attn = False
    _supports_flex_attn = False
    _keys_to_ignore_on_load_unexpected = [r"layers\.45\.", r"layers\.\d+\.shared_head\."]
    config_class = Glm5NextConfig
    base_model_prefix = "model"

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Glm5NextTextHyperConnection):
            init.normal_(module.fn, std=self.config.get_text_config().initializer_range)
            init.zeros_(module.base)
            init.ones_(module.scale)
        elif isinstance(module, Glm5NextTextIndexer):
            init.ones_(module.index_kpool_compress_gate)
            init.zeros_(module.index_kpool_compress_ape)
        elif isinstance(module, Glm5NextTextForgetGate):
            dt = torch.empty_like(module.dt_bias).uniform_(-6.907755, -2.302585).exp()
            init.copy_(module.dt_bias, dt + torch.log(-torch.expm1(-dt)))
            init.zeros_(module.A_log)


class Glm5NextVisionBlock(GradientCheckpointingLayer):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.input_layernorm = Glm5NextRMSNorm(width, config.rms_norm_eps)
        self.post_attention_layernorm = Glm5NextRMSNorm(width, config.rms_norm_eps)
        self.self_attn = Glm5NextVisionAttention(config, width)
        self.mlp = Glm5NextVisionMLP(config)

    def forward(self, x, **kwargs):
        x = x + self.self_attn(self.input_layernorm(x), **kwargs)
        return x + self.mlp(self.post_attention_layernorm(x))


class Glm5NextVisionAttention(vision.VisionAttention):
    def __init__(self, config, width):
        super().__init__(config, width)
        self.q_norm = Glm5NextRMSNorm(width // self.num_heads, config.rms_norm_eps)
        self.k_norm = Glm5NextRMSNorm(width // self.num_heads, config.rms_norm_eps)

    def forward(self, hidden_states, cu_seqlens, position_embeddings, **kwargs):
        q, k, v = self.fused_qkv(hidden_states).reshape(-1, 3, self.num_heads, self.q_norm.weight.numel()).unbind(1)
        q, k = vision.apply_rotary_pos_emb_vision(self.q_norm(q), self.k_norm(k), *position_embeddings)
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        lengths = cu_seqlens.diff().tolist()
        heads = (x.transpose(0, 1).unsqueeze(0).split(lengths, dim=2) for x in (q, k, v))
        result = [attention(self, *group, None, scaling=self.scaling, is_causal=False)[0] for group in zip(*heads)]
        return self.proj(torch.cat(result, dim=1).reshape_as(hidden_states))


class Glm5NextVisionMLP(vision.VisionMLP):
    def __init__(self, config):
        super().__init__(config, config.hidden_size, True)
        self.limit = config.swiglu_limit

    def forward(self, x):
        gate = self.act_fn(self.gate(x)).clamp(max=self.limit)
        value = self.up(x).clamp(-self.limit, self.limit)
        return self.down(gate * value)


class Glm5NextVisionPatchMerger(nn.Module):
    def __init__(self, config, intermediate_size=None):
        super().__init__()
        width = config.out_hidden_size
        if intermediate_size is None:
            intermediate_size = config.projection_intermediate_size
        self.proj = nn.Linear(width, width, bias=False)
        self.post_projection_norm = nn.LayerNorm(width)
        self.gate = nn.Linear(width, intermediate_size, bias=False)
        self.up = nn.Linear(width, intermediate_size, bias=False)
        self.down = nn.Linear(intermediate_size, width, bias=False)
        self.act1 = nn.GELU()
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        x = self.act1(self.post_projection_norm(self.proj(x)))
        return self.down(self.act_fn(self.gate(x)) * self.up(x))


class Glm5NextVisionModel(Glm5NextPreTrainedModel):
    block_class = Glm5NextVisionBlock
    merger_class = Glm5NextVisionPatchMerger
    config_class = Glm5NextVisionConfig
    _can_record_outputs = {"hidden_states": Glm5NextVisionBlock, "attentions": Glm5NextVisionAttention}

    def __init__(self, config):
        super().__init__(config)
        width, merge = config.hidden_size, config.spatial_merge_size
        self.patch_embed = Glm5NextVisionPatchEmbed(config, width, bias=True)
        self.rotary_emb = Glm5NextVisionRotaryEmbedding(config)
        self.blocks = nn.ModuleList(self.block_class(config) for _ in range(config.layers_hidden))
        self.merger = self.merger_class(config)
        self.downsample = nn.Conv2d(width, config.out_hidden_size, merge, stride=merge)
        self.final_layernorm = Glm5NextRMSNorm(width, config.rms_norm_eps)
        self.spatial_merge_size = merge
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, hidden_states, grid_thw, **kwargs):
        x = self.patch_embed(hidden_states)
        pos = get_vision_position_ids(grid_thw, self.spatial_merge_size, kwargs=kwargs)
        rope = self.rotary_emb(x, pos)
        cu, maximum = get_vision_attention_seqlens(grid_thw, self.config, kwargs=kwargs)
        for block in self.blocks:
            x = block(x, cu_seqlens=cu, position_embeddings=rope, max_seqlen=maximum)
        x = self.final_layernorm(x)
        merge = self.spatial_merge_size
        x = self.downsample(x.reshape(-1, merge, merge, x.size(-1)).permute(0, 3, 1, 2)).flatten(1)
        return BaseModelOutputWithPooling(last_hidden_state=x, pooler_output=self.merger(x))


class Glm5NextTextHyperConnection(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        n = config.hc_mult
        self.fn = nn.Parameter(torch.empty(n * (n + 2), n * config.hidden_size))
        self.base = nn.Parameter(torch.zeros(n * (n + 2)))
        self.scale = nn.Parameter(torch.ones(3))

    def forward(self, streams):
        n, eps = self.config.hc_mult, self.config.hc_eps
        x = streams.flatten(-2).float()
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.config.rms_norm_eps)
        a, b, c = F.linear(x, self.fn.float()).split([n, n, n * n], -1)
        pre = (a * self.scale[0] + self.base[:n]).sigmoid() + eps
        post = (b * self.scale[1] + self.base[n : n * 2]).sigmoid() * 2
        mix = (c * self.scale[2] + self.base[n * 2 :]).unflatten(-1, (n, n)).softmax(-1) + eps
        mix = mix / (mix.sum(-2, keepdim=True) + eps)
        for _ in range(self.config.hc_sinkhorn_iters - 1):
            mix = mix / (mix.sum(-1, keepdim=True) + eps)
            mix = mix / (mix.sum(-2, keepdim=True) + eps)
        return post, mix, (streams * pre.unsqueeze(-1)).sum(-2).to(streams.dtype)


class Glm5NextTextForgetGate(nn.Module):
    def __init__(self, config):
        super().__init__()
        d, h = config.linear_head_dim, config.linear_num_heads
        self.dt_bias = nn.Parameter(torch.zeros(d * h))
        self.A_log = nn.Parameter(torch.zeros(h))
        self.f_a_proj = nn.Linear(config.hidden_size, d, bias=False)
        self.f_b_proj = nn.Linear(d, h * d, bias=False)
        self.head_dim = d
        self.bound = config.linear_lower_bound

    def forward(self, x):
        z = (self.f_b_proj(self.f_a_proj(x)).float() + self.dt_bias).unflatten(-1, (-1, self.head_dim))
        decay = self.A_log.float().exp()[:, None]
        if self.bound is not None:
            return self.bound * (decay * z).sigmoid()
        return -decay * F.softplus(z)


class Glm5NextTextRMSNormGated(LlamaRMSNorm):
    def forward(self, x, gate):
        return (super().forward(x.float()) * gate.float().sigmoid()).to(x.dtype)


def chunked_delta(query, key, value, log_decay, beta, initial=None, block_size=64):
    """Apply channel-wise delta updates in triangular blocks and carry the state between blocks."""
    q, k, v, g, beta = (x.transpose(1, 2).contiguous().float() for x in (query, key, value, log_decay, beta))

    def unit(x):
        return x / (x.square().sum(-1, keepdim=True) + 1e-6).sqrt()

    q, k = unit(q) * q.size(-1) ** -0.5, unit(k)
    state = (
        torch.zeros((*q.shape[:2], k.size(-1), v.size(-1)), device=q.device, dtype=q.dtype)
        if initial is None
        else initial
    )
    output = []
    for start in range(0, q.size(2), block_size):
        span = slice(start, start + block_size)
        qc, kc, vc, gc, bc = (
            q[:, :, span],
            k[:, :, span],
            v[:, :, span],
            g[:, :, span].cumsum(2),
            beta[:, :, span, None],
        )
        n = qc.size(2)
        causal = torch.ones(n, n, device=q.device, dtype=torch.bool).tril()
        rel = (gc.unsqueeze(3) - gc.unsqueeze(2)).masked_fill(~causal[:, :, None], 0).exp()
        cross = (qc.unsqueeze(3) * kc.unsqueeze(2) * rel).sum(-1).tril()
        weighted_k = kc * bc
        # Solve the unit lower-triangular system for the value correction at each token.
        inverse = -(weighted_k.unsqueeze(3) * kc.unsqueeze(2) * rel).sum(-1).tril(-1)
        for row in range(1, n):
            current = inverse[..., row, :row].clone()
            inverse[..., row, :row] = current + (current.unsqueeze(-1) * inverse[..., :row, :row].clone()).sum(-2)
        inverse = inverse + torch.eye(n, device=q.device)
        u = inverse @ (vc * bc)
        if start or initial is not None:
            w = inverse @ (weighted_k * gc.exp())
            u = u - w @ state
        result = (qc * gc.exp()) @ state + cross @ u
        final = gc[:, :, -1:, :]
        state = state * final.transpose(-1, -2).exp() + (kc * (final - gc).exp()).transpose(-1, -2) @ u
        output.append(result)
    return torch.cat(output, 2).transpose(1, 2).contiguous(), state


class Glm5NextTextLinearAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        width, d, h = config.hidden_size, config.linear_head_dim, config.linear_num_heads
        self.layer_idx, self.head_dim = layer_idx, d
        self.q = nn.Linear(width, h * d, bias=False)
        self.k = nn.Linear(width, h * d, bias=False)
        self.v = nn.Linear(width, h * d, bias=False)
        kernel = config.linear_conv_kernel_dim
        self.conv1d = nn.Conv1d(3 * h * d, 3 * h * d, kernel, padding=kernel - 1, groups=3 * h * d, bias=False)
        self.forget_gate = Glm5NextTextForgetGate(config)
        self.b_proj = nn.Linear(width, h, bias=False)
        self.g_a_proj = nn.Linear(width, d, bias=False)
        self.g_b_proj = nn.Linear(d, h * d, bias=False)
        self.o_norm = Glm5NextTextRMSNormGated(d, config.rms_norm_eps)
        self.out = nn.Linear(h * d, width, bias=False)

    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        if cache is None:
            cache = kwargs.pop("cache_params", None)
        packed_layer = None if cache is None else cache.layers[self.layer_idx]
        quantized = getattr(packed_layer, "state_quant", None) is not None
        if quantized:
            validate_leapquant_inputs(attention_mask, kwargs)
        history = cache is not None and cache.has_previous_state(self.layer_idx)
        x = hidden_states
        if attention_mask is not None:
            x = x * attention_mask[:, -x.size(1) :, None].to(x.dtype)
        d = self.head_dim
        raw = torch.cat((self.q(x), self.k(x), self.v(x)), dim=-1).transpose(1, 2)
        state = cache.get_recurrent_state(self.layer_idx) if history and not quantized else None
        if cache is not None:
            raw = cache.update_conv_state(raw, self.layer_idx, conv_kernel_size=self.conv1d.kernel_size[0])
        conv = F.silu(self.conv1d(raw.to(self.conv1d.weight.dtype))[..., : raw.size(-1)])[..., -x.size(1) :].transpose(
            1, 2
        )
        q, k, v = (part.to(x.dtype).unflatten(-1, (-1, d)) for part in conv.chunk(3, -1))
        beta = self.b_proj(x).sigmoid().float()
        decay = self.forget_gate(x)
        if quantized:
            packed = packed_layer.leapquant_state(x.size(0), q.size(2), d, d, gate_dim=d, device=x.device)
        if quantized and history:
            normal_q = q.float() / (q.float().square().sum(-1, keepdim=True) + 1e-6).sqrt() * d**-0.5
            normal_k = k.float() / (k.float().square().sum(-1, keepdim=True) + 1e-6).sqrt()
            outputs = packed.prefill(normal_q, normal_k, v, decay.exp(), beta)
        elif state is not None and x.size(1) == 1:
            q = q.float() / (q.float().square().sum(-1, keepdim=True) + 1e-6).sqrt() * d**-0.5
            k = k.float() / (k.float().square().sum(-1, keepdim=True) + 1e-6).sqrt()
            qt, kt, vt = q[:, 0], k[:, 0], v[:, 0]
            state = state * decay[:, 0].exp().unsqueeze(-1)
            delta = (vt - (kt.unsqueeze(-1) * state).sum(-2)) * beta[:, 0, :, None]
            state = state + kt.unsqueeze(-1) * delta.unsqueeze(-2)
            outputs = (qt.unsqueeze(-1) * state).sum(-2).unsqueeze(1)
        else:
            outputs, state = chunked_delta(q, k, v, decay, beta, state)
        if cache is not None and not (quantized and history):
            cache.update_recurrent_state(state, self.layer_idx)
        gate = self.g_b_proj(self.g_a_proj(x)).unflatten(-1, (-1, d))
        return self.out(self.o_norm(outputs.to(x.dtype), gate).flatten(-2))


class Glm5NextTextIndexer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config, self.layer_idx = config, layer_idx
        d, h = config.index_head_dim, config.index_n_heads
        self.index_kpool_compress_ape = nn.Parameter(torch.zeros(config.index_kpool, d))
        self.index_kpool_compress_gate = nn.Parameter(torch.empty(d, config.hidden_size))
        self.wq_b = nn.Linear(config.q_lora_rank, h * d, bias=False)
        self.wk = nn.Linear(config.hidden_size, d, bias=False)
        self.k_norm = nn.LayerNorm(d, eps=1e-6)
        self.weights_proj = nn.Linear(config.hidden_size, h, bias=False)

    def forward(self, hidden_states, q_resid, attention_mask, cache=None, **kwargs):
        cfg = self.config
        group = cfg.index_kpool
        x = hidden_states
        batch, length = x.shape[:2]
        k = self.k_norm(self.wk(x))
        gate = F.linear(x, self.index_kpool_compress_gate)
        raw = torch.cat((k, gate), dim=-1)
        # Packed masks reserve candidate slots between samples for group alignment.
        packed = attention_mask.ndim == 1
        capacity = attention_mask.size(-1) - 1 if packed else length
        attention_mask = torch.atleast_2d(attention_mask)
        counts = attention_mask[:, -(length + 1) :]
        start = counts[:, 0] % group
        # Cached decoding can complete the partial group left by the previous update.
        max_groups = (capacity + group - 1) // group + int(
            cache is not None and cache.get_compression_tail(self.layer_idx) is not None
        )
        slots = x.new_zeros(batch, max_groups * group + group, raw.size(-1))
        if cache is not None:
            old = cache.get_compression_tail(self.layer_idx)
            if old is not None:
                slots[:, :group] = old
        offset = (counts[:, 1:] - counts[:, :1] + start[:, None] - 1).long()
        increments = counts.diff(dim=1)
        live = increments > 0
        batch_idx = torch.arange(batch, device=x.device)
        bi, ti = torch.where(live)
        slots[bi, offset[bi, ti]] = raw[bi, ti]
        blocks = slots[:, : max_groups * group].unflatten(1, (-1, group))
        keys, gates = blocks.chunk(2, -1)
        pooled = ((gates + self.index_kpool_compress_ape).softmax(-2) * keys).sum(-2)
        groups_done = (counts[:, -1] // group - counts[:, 0] // group).long()
        tail = slots.unflatten(1, (-1, group))[batch_idx, groups_done]
        active_groups = (counts[:, -1] + group - 1) // group - counts[:, 0] // group
        pooled = pooled[:, : int(active_groups.max())]
        if cache is not None:
            pooled = cache.update_compressed_states(
                pooled, self.layer_idx, attention_mask, length, group, tail=tail, groups=blocks
            )
        q = self.wq_b(q_resid).unflatten(-1, (cfg.index_n_heads, cfg.index_head_dim))
        dot = torch.einsum("bqhd,bkd->bqhk", q.float(), pooled.float()).relu()
        scores = (dot * self.weights_proj(x).unsqueeze(-1)).sum(-2)
        group_ids = torch.arange(pooled.size(1), device=x.device)
        valid = (group_ids < counts[:, 1:, None] // group) & live[:, :, None]
        if packed:
            first_group = torch.where(increments > 1, counts[:, 1:] - 1, 0).cummax(dim=1).values // group
            valid = valid & (group_ids >= first_group[:, :, None])
        scores = scores.masked_fill(~valid, -torch.inf)
        n = cfg.index_topk // group
        vals, ids = scores.topk(min(n, scores.size(-1)), -1)
        ids = F.pad(ids.masked_fill(vals.isneginf(), -1), (0, max(0, n - ids.size(-1))), value=-1)
        ix = ids.unsqueeze(-1) * group + torch.arange(group, device=x.device)
        ix = ix.flatten(-2).clamp_min(-1)
        if cfg.index_kpool_always_select_tail:
            tail_ids = counts[:, 1:, None] // group * group + torch.arange(group - 1, device=x.device)
            ix = torch.cat(
                (ix, tail_ids.masked_fill((tail_ids >= counts[:, 1:, None]) | ~live[:, :, None], -1)), dim=-1
            )
        # Cumulative ranks include alignment gaps; convert them back to physical positions.
        ranks = ix.clamp_min(0).flatten(1)
        positions = torch.searchsorted(attention_mask, ranks, right=True, out_int32=True) - 1
        positions = positions + attention_mask[:, :1].clamp_max(0).int()
        return positions.reshape_as(ix).masked_fill(ix < 0, -1)


class Glm5NextTextAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx, self.config = layer_idx, config
        self.num_key_value_groups = 1
        self.is_causal = False
        d, h = config.qk_head_dim, config.attention_heads
        self.q_a_proj = nn.Linear(config.hidden_size, config.q_lora_rank, bias=config.attention_bias)
        self.q_a_layernorm = Glm5NextTextRMSNorm(config.q_lora_rank, config.rms_norm_eps)
        self.q_b_proj = nn.Linear(config.q_lora_rank, d * h, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(config.hidden_size, config.kv_lora_rank, bias=config.attention_bias)
        self.kv_a_layernorm = Glm5NextTextRMSNorm(config.kv_lora_rank, config.rms_norm_eps)
        self.kv_b_proj = nn.Linear(config.kv_lora_rank, h * (d + config.v_head_dim), bias=False)
        self.out = nn.Linear(config.v_head_dim * h, config.hidden_size, bias=config.attention_bias)
        self.skip_topk = config.indexer_types[layer_idx] == "shared"
        if not self.skip_topk:
            self.indexer = Glm5NextTextIndexer(config, layer_idx)

    def forward(self, hidden_states, attention_mask, cache=None, prev_topk_indices=None, **kwargs):
        if self.skip_topk and prev_topk_indices is None:
            raise ValueError("Shared DSA layers require top-k indices from a previous full indexer layer.")
        cfg = self.config
        latent = self.q_a_layernorm(self.q_a_proj(hidden_states))
        q = self.q_b_proj(latent).unflatten(-1, (cfg.attention_heads, cfg.qk_head_dim)).transpose(1, 2)
        kv = self.kv_a_layernorm(self.kv_a_proj_with_mqa(hidden_states)).unsqueeze(1)
        if cache is not None:
            kv, _ = cache.update(kv, kv[..., :0], self.layer_idx)
        k, v = (
            self.kv_b_proj(kv.squeeze(1))
            .unflatten(-1, (cfg.attention_heads, -1))
            .transpose(1, 2)
            .split([cfg.qk_head_dim, cfg.v_head_dim], -1)
        )
        indices = prev_topk_indices if self.skip_topk else self.indexer(
            hidden_states, latent, attention_mask, cache=cache,
        )
        mask = indexed_attention_mask(q, indices, k.shape[-2], cfg._attn_implementation)
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(cfg._attn_implementation, eager_attention_forward)
        out, weights = attend(
            self, q, k, v, mask, scaling=cfg.qk_head_dim**-0.5, dropout=cfg.attention_dropout if self.training else 0.0
        )
        return self.out(out.reshape(*hidden_states.shape[:2], -1)), weights, indices


class Glm5NextTextMLP(core.DeepseekV3MLP):
    def __init__(self, config, intermediate_size=None):
        super().__init__(config, intermediate_size)
        self.limit = config.swiglu_limit

    def forward(self, x):
        gate = self.act_fn(self.gate(x)).clamp(max=self.limit)
        return self.down(gate * self.up(x).clamp(-self.limit, self.limit))


@use_experts_implementation
class Glm5NextTextExperts(core.DeepseekV3Experts):
    def __init__(self, config):
        super().__init__(config)
        self.limit = config.swiglu_limit

    def forward(self, hidden_states, top_k_index, top_k_weights):
        output = torch.zeros_like(hidden_states)
        for expert in range(self.num_experts):
            slot, token = torch.where(top_k_index.T == expert)
            gate, value = F.linear(hidden_states[token], self.gate_up_proj[expert]).chunk(2, dim=-1)
            activated = self.act_fn(gate).clamp(max=self.limit) * value.clamp(-self.limit, self.limit)
            contribution = F.linear(activated, self.down[expert]) * top_k_weights[token, slot, None]
            output.index_add_(0, token, contribution.to(output.dtype))
        return output


class Glm5NextTextMoE(core.DeepseekV3MoE):
    router_class = Glm5NextTextTopkRouter
    experts_class = Glm5NextTextExperts
    mlp_class = Glm5NextTextMLP


class Glm5NextTextDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.is_linear = config.layer_types[layer_idx] == "linear_attention"
        self.self_attn = (Glm5NextTextLinearAttention if self.is_linear else Glm5NextTextAttention)(config, layer_idx)
        self.mlp = Glm5NextTextMLP(config) if config.mlp_layer_types[layer_idx] == "dense" else Glm5NextTextMoE(config)
        self.input_layernorm = Glm5NextTextRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = Glm5NextTextRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attn_hc = Glm5NextTextHyperConnection(config)
        self.ffn_hc = Glm5NextTextHyperConnection(config)

    def forward(self, hidden_states, attention_mask=None, cache=None, prev_topk_indices=None, **kwargs):
        def expand(x, residual, post, mix):
            residual_update = mix.transpose(-2, -1).to(residual.dtype) @ residual
            return x.unsqueeze(-2) * post.to(x.dtype).unsqueeze(-1) + residual_update

        post, mix, x = self.attn_hc(hidden_states)
        x = self.input_layernorm(x)
        if self.is_linear:
            x = self.self_attn(x, cache=cache, attention_mask=attention_mask)
        else:
            x, _, prev_topk_indices = self.self_attn(
                x, attention_mask, cache=cache, prev_topk_indices=prev_topk_indices
            )
        hidden_states = expand(x, hidden_states, post, mix)
        post, mix, x = self.ffn_hc(hidden_states)
        x = self.mlp(self.post_attention_layernorm(x))
        return expand(x, hidden_states, post, mix), prev_topk_indices


class Glm5NextTextHyperHead(nn.Module):
    def forward(self, hidden_streams):
        return hidden_streams.mean(-2)


class Glm5NextTextModel(Glm5NextPreTrainedModel):
    config_class = Glm5NextTextConfig
    _can_record_outputs = {
        "hidden_states": Glm5NextTextDecoderLayer,
        "attentions": Glm5NextTextAttention,
        "router_logits": OutputRecorder(core.DeepseekV3TopkRouter, index=0),
    }

    def __init__(self, config):
        super().__init__(config)
        self.supports_state_quant = "linear_attention" in config.layer_types
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(Glm5NextTextDecoderLayer(config, i) for i in range(config.layers_hidden))
        self.norm = Glm5NextTextRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.hc_head = Glm5NextTextHyperHead()
        self.post_init()

    @deprecate_kwarg("past_key_values", "5.40", new_name="cache")
    @merge_with_config_defaults
    @capture_outputs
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
            raise ValueError("Provide one input representation.")
        x = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        state_quant = getattr(self, "_gptqmodel_state_quant", None)
        if use_cache and cache is None:
            cache = make_leapquant_cache(self.config, state_quant)
        if state_quant is not None or getattr(cache, "state_quant", None) is not None:
            validate_leapquant_inputs(attention_mask, kwargs)
        mask = create_compression_mask(
            self.config, x, attention_mask, cache, group_size=self.config.index_kpool,
            cu_seq_lens_q=kwargs.get("cu_seq_lens_q"),
        )
        linear_mask = attention_mask
        if attention_mask is None or attention_mask.all() or x.size(1) == 1:
            linear_mask = None
        states = x.unsqueeze(-2).expand(-1, -1, self.config.hc_mult, -1)
        indices = None
        for layer in self.layers[: self.config.layers_hidden]:
            states, indices = layer(
                states,
                attention_mask=linear_mask if layer.is_linear else mask,
                cache=cache,
                prev_topk_indices=indices,
                **kwargs,
            )
        return MoeModelOutputWithPast(last_hidden_state=self.norm(self.hc_head(states)), cache=cache)


class Glm5NextModel(Glm5NextPreTrainedModel, CompositeModel):
    text_class = Glm5NextTextModel
    vision_class = Glm5NextVisionModel
    output_class = MultimodalMoeBaseModelOutputWithPast
    _can_record_outputs = None

    def compute_3d_position_ids(self, *args, **kwargs):
        return None


class Glm5NextForConditionalGeneration(LeapQuantGenerationMixin, Glm5NextPreTrainedModel, ConditionalGeneration):
    composite_class = Glm5NextModel
    output_class = MultimodalMoeCausalLMOutputWithPast
    _can_record_outputs = None
    _prepare_position_ids_for_generation = GenerationMixin._prepare_position_ids_for_generation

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
        output_router_logits=None,
        mm_token_type_ids=None,
        logits_to_keep=0,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        config = self.config.text_config
        if output_router_logits is None:
            output_router_logits = config.output_router_logits
        output = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            output_router_logits=output_router_logits,
            mm_token_type_ids=mm_token_type_ids,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(output.last_hidden_state, logits_to_keep))
        loss = (
            self.loss_function(logits=logits, labels=labels, vocab_size=config.vocab, **kwargs)
            if labels is not None
            else None
        )
        aux_loss = None
        if output_router_logits:
            aux_loss = load_balancing_loss_func(
                output.router_logits, config.n_routed_experts, config.experts_per_token, attention_mask
            )
            if loss is not None:
                loss = loss + config.router_aux_loss_coef * aux_loss
        return self.output_class(
            loss=loss,
            aux_loss=aux_loss,
            logits=logits,
            cache=output.cache,
            hidden_states=output.hidden_states,
            attentions=output.attentions,
            router_logits=output.router_logits,
            image_outputs=output.image_outputs,
            video_outputs=output.video_outputs,
        )


__all__ = [
    "Glm5NextPreTrainedModel",
    "Glm5NextTextModel",
    "Glm5NextVisionModel",
    "Glm5NextModel",
    "Glm5NextForConditionalGeneration",
]
