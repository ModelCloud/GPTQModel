# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Tencent Hy4 causal text decoder with independent residual streams."""

import torch
from torch import nn
from torch.nn import functional as F

from .attention import eager_gqa
from .checkpoint import CheckpointIndexView, rename_checkpoint_keys
from .deepseek import _RoutedMLP
from .deepseek_v32 import (
    StandaloneDeepseekV32,
    _fp32_indexed_router_keys,
    _IndexedAttention,
    _IndexedLayer,
    _Indexer,
    _indexer_schedule,
    _IndexSelection,
)
from .llama import _MLP, _positive_float, _positive_int, packed_linear
from .llama_layers import clamped_glu
from .mla import expand_mla_key_value


class _IdentityHyperConnection(nn.Module):
    """Reduce independent streams to one branch and distribute its update."""

    def __init__(self, config):
        super().__init__()
        count, width = config["hc_mult"], config["hidden_size"]
        self.streams = count
        self.fn = nn.Parameter(torch.zeros(2 * count, count * width))
        self.base = nn.Parameter(torch.zeros(2 * count))
        self.scale = nn.Parameter(torch.full((2,), 0.01))
        self.norm_eps = config["rms_norm_eps"]
        self.epsilon = config["hc_eps"]
        self.magnitude = config["hc_magnitude"]

    def forward(self, streams):
        device_type = streams.device.type if isinstance(streams.device.type, str) else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            flat = streams.flatten(-2).float()
            inverse_rms = torch.rsqrt(flat.square().mean(-1, keepdim=True) + self.norm_eps)
            mix = F.linear(flat, self.fn.float()) * inverse_rms
            pre_b, post_b = self.base.split(self.streams, dim=-1)
            pre_scale, post_scale = self.scale.unbind(0)
            pre_logits, post_logits = mix.split(self.streams, dim=-1)
            read = torch.sigmoid(pre_logits * pre_scale + pre_b) + self.epsilon
            write = self.magnitude * torch.sigmoid(post_logits * post_scale + post_b) + self.epsilon
            pooled = torch.sum(read.unsqueeze(-1) * streams, dim=2)
        return pooled.to(streams.dtype), write


class _HyV4HyperHead(nn.Module):
    """Collapse hyper-connection streams in FP32 before the final RMSNorm."""

    def __init__(self, config):
        super().__init__()
        self.streams = config["hc_mult"]
        self.hc_fn = nn.Parameter(torch.empty(self.streams, self.streams * config["hidden_size"]))
        self.hc_base = nn.Parameter(torch.zeros(self.streams))
        self.hc_scale = nn.Parameter(torch.ones(1))
        self.norm_eps = config["rms_norm_eps"]
        self.epsilon = config["hc_eps"]

    def forward(self, x):
        device_type = x.device.type if isinstance(x.device.type, str) else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            flat = x.flatten(-2).float()
            inverse_rms = torch.rsqrt(flat.square().mean(-1, keepdim=True) + self.norm_eps)
            mixes = F.linear(flat, self.hc_fn.float()) * inverse_rms
            read = torch.sigmoid(mixes * self.hc_scale.float() + self.hc_base.float()) + self.epsilon
            out = (read.unsqueeze(-1) * x).sum(dim=2)
        return out.to(x.dtype)


class _HyV4Indexer(_Indexer):
    input_interleaved = True
    stable_selection = True
    score_elements = 4 * 1024**2

    def __init__(self, config, group):
        super().__init__(config, group)
        self.k_norm.eps = config["rms_norm_eps"]

    def rotate(self, tensor, rotations):
        # HY stores the adjacent-pair index RoPE channels after the plain channels.
        prefix, rotary = tensor.split((self.head_dim - rotations[0].size(-1), rotations[0].size(-1)), dim=-1)
        return torch.cat((super().rotate(rotary, rotations), prefix), dim=-1)

    def key(self, hidden, rotations):
        keys = self.wk(hidden)
        return self.rotate(self.k_norm(keys.to(self.k_norm.weight.dtype)).to(keys.dtype).unsqueeze(1), rotations)

    def mask_scores(self, scores, mask, causal):
        if mask is not None and mask.ndim == 4:
            mask = mask[:, 0]
        if mask is None or mask.dtype == torch.bool:
            return super().mask_scores(scores, mask, causal)
        allowed = causal & (mask != torch.finfo(mask.dtype).min)
        return (scores + mask).masked_fill(~allowed, -torch.inf)


class _HyV4Attention(_IndexedAttention):
    indexer_class = _HyV4Indexer

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(
            config, index, heads, kv_heads, head_dim, group, full_indexer=config["indexer_types"][index] == "full",
        )
        self.sinks = nn.Parameter(torch.full((heads,), config["learnable_sink_init"]))
        self.gate = packed_linear(config, config["hidden_size"], heads * self.value_width, group, False)

    def _cache_and_select(self, x, query_residual, rotations, latent, kr, mask, cache, index_selection):
        latent, kr, _ = self._indexed_cache(x, query_residual, rotations, latent, kr, mask, cache, index_selection)
        return latent, kr, mask

    @staticmethod
    def _masked_selection(mask, valid):
        if mask is None:
            return valid
        if mask.dtype == torch.bool:
            return mask & valid
        return mask.masked_fill(~valid, -torch.inf)

    def _sink_context(self, query, latent, rotary, mask):
        key, value = expand_mla_key_value(
            self.kv_b_proj(latent), rotary, self.heads, self.key_width, self.value_width,
        )
        sink_dtype = query.dtype if mask.dtype == torch.bool else torch.promote_types(query.dtype, mask.dtype)
        context, _ = eager_gqa(
            query, key, value, mask, self.scale, 1, 0.0, False,
            sinks=self.sinks.to(sink_dtype), normalize_sink_weights=True,
        )
        return context

    def attend(self, query, latent, kr, mask, index_selection):
        indices = index_selection.indices
        batch, queries, selected = indices.shape
        capacity = kr.size(-2)
        if selected == capacity:
            allowed = self._selection_mask(query, indices, capacity)
            return self._sink_context(query, latent.squeeze(1), kr, self._masked_selection(mask, allowed))
        # Expand only the selected latent rows once attention becomes sparse.
        # Bound scratch memory by chunking queries, including during long prefill.
        if mask is not None:
            mask = mask[None, None] if mask.ndim == 2 else mask
            mask = mask.expand(batch, -1, queries, capacity)
        elements = batch * selected * self.heads * (2 * self.key_width + self.value_width + self.rope_width)
        stride = max(1, 32 * 1024**2 // elements)
        rows = torch.arange(batch, device=query.device)[:, None, None]
        output = []
        for start in range(0, queries, stride):
            stop = min(queries, start + stride)
            tokens = indices[:, start:stop].sort(dim=-1, stable=True).values.long()
            allowed = tokens < capacity
            tokens.clamp_max_(capacity - 1)
            query_chunk = query[:, :, start:stop].transpose(1, 2).reshape(-1, self.heads, 1, query.size(-1))
            cached_latent = latent[:, 0][rows, tokens].flatten(0, 1)
            cached_rope = kr[:, 0][rows, tokens].flatten(0, 1).unsqueeze(1)
            selected_mask = None
            if mask is not None:
                columns = tokens[:, None].expand(-1, mask.size(1), -1, -1)
                selected_mask = mask[:, :, start:stop].gather(-1, columns).transpose(1, 2).flatten(0, 1).unsqueeze(-2)
            active = self._masked_selection(selected_mask, allowed.reshape(-1, 1, 1, selected))
            context = self._sink_context(query_chunk, cached_latent, cached_rope, active)
            output.append(context.reshape(batch, stop - start, self.heads, self.value_width))
        return output[0] if len(output) == 1 else torch.cat(output, dim=1)

    def project_context(self, x, context):
        return self.out(context.flatten(2) * self.gate(x).sigmoid())


class _HyV4Expert(_MLP):
    def __init__(self, config, group):
        super().__init__(config, group)
        self.swiglu_limit = config["swiglu_limit"]

    def _gate_up_product(self, x, activation, *, post_activation_limit=None):
        return clamped_glu(self.gate(x), self.up(x), activation, self.swiglu_limit)


class _HyV4MoE(_RoutedMLP):
    expert_class = _HyV4Expert
    shared_expert_class = _MLP


class _HyV4Layer(_IndexedLayer):
    attention_class = _HyV4Attention
    routed_mlp_class = _HyV4MoE

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.attn_hc = _IdentityHyperConnection(config)
        self.ffn_hc = _IdentityHyperConnection(config)

    def forward(self, x, rotations, mask, cache, *, index_selection):
        dtype = x.dtype
        residual = x
        pooled, distribute = self.attn_hc(x)
        branch = self.self_attn(self.input_layernorm(pooled), rotations, mask, cache, index_selection=index_selection)
        x = (distribute.float().unsqueeze(-1) * branch.float().unsqueeze(-2) + residual.float()).to(dtype)
        residual = x
        pooled, distribute = self.ffn_hc(x)
        branch = self.mlp(self.post_attn_layernorm(pooled))
        return (distribute.float().unsqueeze(-1) * branch.float().unsqueeze(-2) + residual.float()).to(dtype)


def _checkpoint_name(name):
    if name.startswith("model.embed_tokens."):
        name = "model.token_embedding." + name.removeprefix("model.embed_tokens.")
    for released, local in (("hc_attn_layer", "attn_hc"), ("hc_mlp_layer", "ffn_hc")):
        for branch in (f"{released}.hc_pre", f"hc_pre.{released}"):
            name = name.replace(f".{branch}.hc_", f".{local}.")
    name = (
        name.replace(".hc_head.hc_pre.hc_head_", ".hc_head.hc_")
        .replace(".hc_head.hc_head_", ".hc_head.hc_")
        .replace(".linear_gate.", ".gate.")
    )
    if name.endswith(".learnable_sink_param"):
        return name.removesuffix(".learnable_sink_param") + ".sinks"
    return name


class StandaloneHYV4(StandaloneDeepseekV32):
    family = "hy_v4"
    layer_class = _HyV4Layer

    def __init__(self, config):
        settings = {
            "index_n_heads": 32, "index_topk_freq": 4, "n_group": 1, "topk_group": 1, "first_k_dense_replace": 1,
            "q_lora_rank": 2048, "qk_nope_head_dim": 192, "v_head_dim": 256, "rms_norm_eps": 1e-5,
            "swiglu_limit": 10.0, "hc_mult": 4, "hc_eps": 1e-6, "hc_magnitude": 2.0, "learnable_sink_init": 0.0,
            **config,
        }
        count = _positive_int(settings.get("layers_hidden"), "layers_hidden")
        settings["indexer_types"] = _indexer_schedule(settings, count, "HY-V4")
        for key in ("hc_eps", "hc_magnitude", "swiglu_limit", "rms_norm_eps"):
            _positive_float(settings[key], key)
        _positive_int(settings["hc_mult"], "hc_mult")
        layer_types = settings.pop("layer_types", None)
        if (
            settings.get("vision_config") is not None
            or settings.get("gating_type", "elementwise") != "elementwise"
            or any(settings.get(key, True) is not True for key in ("gated_mla", "learnable_sink", "enable_ihc", "use_mla", "use_dsa"))
            or (layer_types is not None and (
                len(layer_types) != count or any(kind not in ("indexed_attention", "deepseek_sparse_attention") for kind in layer_types)
            ))
        ):
            raise ValueError("HY-V4 requires text-only gated sparse MLA with independent hyperconnections")
        schedule = settings.get("mlp_layer_types")
        if schedule is not None and (len(schedule) != count or any(kind not in ("dense", "sparse") for kind in schedule)):
            raise ValueError("HY-V4 requires one dense or sparse FFN designation per layer")
        qk_width = settings["qk_nope_head_dim"] + settings.get("qk_rope_head_dim", 64)
        if settings.get("qk_head_dim", qk_width) != qk_width:
            raise ValueError("HY-V4 qk_head_dim disagrees with the plain and rotary channel widths")
        draft_layers = settings.get("nextn_predict_layers", 0)
        if type(draft_layers) is not int or draft_layers < 0:
            raise ValueError("HY-V4 num_nextn_predict_layers must be nonnegative")
        super().__init__(settings)
        self.model.hc_head = _HyV4HyperHead(settings)
        fp32 = {"lm_head.weight"} if settings.get("enable_lm_head_fp32", True) else set()
        fp32.update(_fp32_indexed_router_keys(self))
        fp32.update(
            name for name, _ in self.named_parameters()
            if any(part in ("attn_hc", "ffn_hc", "hc_head", "k_norm", "sinks") for part in name.split("."))
        )
        self.keep_in_fp32 = fp32
        self.draft_prefixes = tuple(f"model.mtp_layers.{index}." for index in range(draft_layers))

    def run_layers(self, x, input_ids, rotations, masks, cache):
        streams = x.unsqueeze(-2).expand(*x.shape[:-1], self.config["hc_mult"], x.size(-1))
        selected = _IndexSelection()
        for layer in self.model.layers:
            streams = layer(streams, rotations, masks[None], cache, index_selection=selected)
        return self.model.hc_head(streams)

    def project_logits(self, hidden):
        return self.lm_head(hidden.to(self.lm_head.weight.dtype))

    def normalize_checkpoint_index(self, index):
        if self.draft_prefixes:
            index = CheckpointIndexView({name: ref for name, ref in index.refs.items() if not name.startswith(self.draft_prefixes)})
        return super().normalize_checkpoint_index(rename_checkpoint_keys(index, _checkpoint_name, self.family))
